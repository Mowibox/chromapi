# SPDX-License-Identifier: Apache-2.0
"""Chromapi web app: drive Chromapi from a browser, watch its state, look after it.

chromapid owns the robot: this app relays the page's intentions and adds its own side (camera, Wi-Fi, updates,
report, power), which keeps working while chromapid is down.

Usage::

    chromapi run          # on the robot (service chromapi@<user>)
    chromapi run --sim    # on a PC, with the simulation
"""

import argparse
import functools
import io
import json
import logging
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np
from flask import Flask, Response, request, send_file, send_from_directory, session
from flask_socketio import SocketIO

from chromapi.chromapi import AUDIO_DIR, load_config, sdk_version
from chromapi.chromapid import LOCAL, Address
from chromapi.client import RemoteChromapi
from chromapi.hardware import fan as fan_service
from chromapi.media import led
from chromapi.teleop import POWER_COMMANDS, SERVO_SETUP
from chromapi.utils import update as sdk_update
from chromapi.utils.flash import shipped_version
from chromapi.utils.report import write_report
from chromapi.web.access import MIN_CODE_LENGTH, Access, tls_certificate, tls_context
from chromapi.web.wifi import Wifi, WifiError

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
TELEMETRY_PERIOD_S = 0.2  # [s]
RECONNECT_S = 2.0  # [s] chromapid down: tried again this often
NOTE_S = 5.0  # [s] a message of the web app's own, shown as the status
UPDATE_JOB = (["update", "--yes"], "Updating Chromapi: do not switch the robot off")
UPDATE_TIMEOUT_S = 15 * 60  # [s]
UPDATE_CHECK_S = 6 * 3600.0  # [s] latest signed release
UPDATE_CONFIRM_S = 20.0  # [s] chromapid answering this long after an update: it is kept
WIFI_REFRESH_S = 5.0  # [s] which network the robot is on, for the page
# [s] video unacknowledged this long: the page is gone (Wi-Fi changed), its stream ends
STREAM_DEAD_S = 15.0
# [s] Socket.IO pings: a page gone without closing frees the pilot role after ~20 s (defaults: 25 + 20)
SOCKET_PING_INTERVAL_S = 10
SOCKET_PING_TIMEOUT_S = 10
# Talkie-walkie
TALK_RATE = 16000  # [Hz]
TALK_IDLE_S = 0.5  # [s]
TALK_MAX_CHUNK = 2 * TALK_RATE

RECORDING_SUFFIXES = ("_photo.jpg", "_camera.avi")
OPEN_ENDPOINTS = {"index", "favicon", "static", "auth_state", "auth_setup", "auth_login"}
SESSION_LIFETIME_S = 365 * 24 * 3600  # [s]
CODE_CHECK_S = 1.0  # [s] a new access code closes the open connections within this
FAVICON = AUDIO_DIR.parent / "favicon.ico"
DAEMON_DOWN_STATUS = "Chromapi is starting, or stopped on an error: Wi-Fi, update, report and power still work"


class RobotLink:
    """The daemon seen from the web app: its calls for the page (:data:`chromapi.teleop.APP_CALLS`), None while down."""

    def __init__(self, address: Address) -> None:
        """Nothing opened yet: the first call connects (and again every RECONNECT_S while chromapid is down)."""
        self._robot = RemoteChromapi(address=address)
        self._lock = threading.Lock()
        self._next_try = 0.0  # [s]

    @property
    def up(self) -> bool:
        """The daemon answers."""
        return self._robot.is_connected

    def call(self, name: str, *args: Any, **kwargs: Any) -> Any:
        """``name`` of chromapid's web app side; None while chromapid is down."""
        if not self._robot.is_connected:
            with self._lock:
                if not self._robot.is_connected:
                    now = time.monotonic()
                    if now < self._next_try:
                        return None
                    self._next_try = now + RECONNECT_S
                    try:
                        self._robot.connect()
                    except RuntimeError:
                        return None
                    logger.info("chromapid answers")
        try:
            return self._robot._call("app." + name, *args, **kwargs)
        except RuntimeError:
            if self._robot.is_connected:
                raise
            logger.warning("chromapid stopped")
            return None


class Talkie:
    """The talkie-walkie: the page's voice on Chromapi's speaker, its microphone to the page, one way at a time."""

    def __init__(self, link: RobotLink, audio: Dict[str, Any], hardware: bool) -> None:
        """``audio``: the ``audio`` section of the configuration."""
        self.link, self.audio, self.hardware = link, audio, hardware
        self.volume = float(audio.get("volume", 0.25))
        self.speaker_hint = str(audio.get("speaker", "")) if hardware else ""
        self.note = ""  # what went wrong, for the page
        self._talk_out: Any = None  # PersistentAudioOutput
        self._talk_last = 0.0  # [s]
        self._talk_lock = threading.Lock()
        self._mic: Any = None  # MicStream
        self._listen_next: Optional[Callable[[bytes], None]] = None  # opens once the talk ends

    def talk(self, pcm: bytes) -> None:
        """Play a chunk of the page's microphone (``TALK_RATE`` mono int16) on Chromapi's speaker."""
        if not pcm or len(pcm) > TALK_MAX_CHUNK or len(pcm) % 2:
            return
        self.listen_stop()  # one way at a time
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) * (self.volume / 32768.0)
        with self._talk_lock:
            if self._talk_out is None:
                self._talk_out = self._open_speaker()
                if self._talk_out is None:
                    return
            self._talk_out.write(samples, TALK_RATE)
            self._talk_last = time.monotonic()

    def _open_speaker(self) -> Any:
        """A live output on Chromapi's speaker, at TALK_RATE if the device takes it."""
        from chromapi.media.audio import PersistentAudioOutput, find_output_device

        device = find_output_device(self.speaker_hint) if self.speaker_hint else None
        for rate in (TALK_RATE, None):  # None: the device's rate
            out = PersistentAudioOutput(samplerate=rate, device=device)
            if out.start():
                return out
        self.note = "Talkie-walkie: no speaker"
        return None

    @property
    def talking(self) -> bool:
        """The page's voice is playing on the robot."""
        return self._talk_out is not None

    def listen_start(self, send: Callable[[bytes], None]) -> bool:
        """Stream Chromapi's microphone (``TALK_RATE`` mono int16 chunks) to ``send``, after any talk."""
        if self._mic is not None:
            return False
        with self._talk_lock:
            if self.talking:
                self._listen_next = send
                return True
        from chromapi.media.audio import MicStream

        cfg = self.audio if self.hardware else {}
        mic = MicStream(send, samplerate=TALK_RATE, gain=float(cfg.get("mic_gain", 1.0)),
                        denoise=bool(cfg.get("mic_denoise", True)))
        if not mic.start():
            self.note = "Listening: no microphone"
            return False
        self._mic = mic
        self.link.call("ring_listening", True)
        return True

    def listen_stop(self) -> None:
        """Close Chromapi's microphone."""
        self._listen_next = None
        mic, self._mic = self._mic, None
        if mic is not None:
            mic.stop()
            self.link.call("ring_listening", False)

    def close_idle(self) -> None:
        """The page stopped talking: the speaker closes, and a listening asked meanwhile starts."""
        with self._talk_lock:
            if self._talk_out is not None and time.monotonic() - self._talk_last > TALK_IDLE_S:
                self._talk_out.stop()
                self._talk_out = None
            resume, self._listen_next = self._listen_next, None
        if resume is not None:
            self.listen_start(resume)



class Web:
    """The web app's own side: chromapid's link, Wi-Fi, SDK update, power, and what the page is shown."""

    def __init__(self, link: RobotLink, hardware: bool, talkie: Optional[Talkie] = None) -> None:
        """Nothing runs before :func:`main` starts its threads."""
        self.link, self.hardware = link, hardware
        self.talkie = talkie or Talkie(link, {}, hardware)
        self.wifi: Optional[Wifi] = None  # on the robot only (main)
        self.sdk_update: Optional[str] = None  # newer signed release tag (check_updates)
        self.update: Dict[str, Any] = {}  # the SDK update, shown as a maintenance job
        self._tool: Optional["subprocess.Popen[str]"] = None
        self.shutting_down = False
        self._note, self._note_until = "", 0.0

    def note(self, text: str) -> None:
        """Show ``text`` as the status for a few seconds."""
        self._note, self._note_until = text, time.monotonic() + NOTE_S

    def action(self, name: str) -> Optional[str]:
        """A page action: the SDK update and the power buttons here, the rest to chromapid. The power asked, if any."""
        if name == "update_sdk":
            self.start_update()
        elif name == "maintenance_cancel" and self.update.get("running"):
            pass  # mid-pip: half installed
        elif name in POWER_COMMANDS:
            self.power(name)
            return name
        else:
            self.link.call("request", name)  # None: its answer (queued), not a sign that chromapid is down
            if name and not self.link.up:
                self.note(DAEMON_DOWN_STATUS)
        return None

    def power(self, name: str) -> None:
        """The daemon lays Chromapi down, then powers off or restarts; daemon down, this app does it."""
        command = POWER_COMMANDS[name]
        self.link.call("request", name)
        if not self.link.up and self.hardware:
            if subprocess.run(["systemctl", "--no-ask-password", command], check=False).returncode:
                logger.error("Not allowed to %s the Pi: use its switch", command)

    def start_update(self) -> None:
        """``chromapi update --yes`` (Chromapi lying down, a signed release offered), then a restart into it."""
        if self.update.get("running"):
            return
        robot = self.link.call("telemetry") or {}
        if not self.hardware:
            self.note("Updates work on the real robot only")
        elif robot.get("awake"):
            self.note("Update: lay Chromapi down first")
        elif self.sdk_update is None:
            self.note("Chromapi is up to date")
        else:
            self.update = {"job": "update_sdk", "running": True, "ok": None, "cancelled": False, "log": ""}
            threading.Thread(target=self._update, name="chromapi-update", daemon=True).start()

    def _update(self) -> None:
        try:
            with subprocess.Popen([sys.executable, "-m", "chromapi", *UPDATE_JOB[0]], stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True) as tool:
                self._tool = tool
                try:
                    log = tool.communicate(timeout=UPDATE_TIMEOUT_S)[0]
                except subprocess.TimeoutExpired:
                    tool.kill()
                    log = tool.communicate()[0] + f"\ntimed out after {UPDATE_TIMEOUT_S:.0f} s"
            ok, log = tool.returncode == 0, log.strip()
        except OSError as exc:
            ok, log = False, str(exc)
        self._tool = None
        logger.info("SDK update %s:\n%s", "done" if ok else "failed", log)
        last = log.splitlines()[-1] if log else ""
        self.note(f"{'Done' if ok else 'Failed'}: {last}" if last else "Done" if ok else "Failed")
        self.update = {"job": "update_sdk", "running": False, "ok": ok, "cancelled": False,
                       "log": "\n".join(log.splitlines()[-40:])}
        if ok:
            self.sdk_update = None
            self.power("reboot")  # the new version starts; then Flash the firmware if it ships a newer one

    def telemetry(self, camera: Any) -> Dict[str, Any]:
        """The daemon's state (defaults while it is down), and the web app's own."""
        robot = self.link.call("telemetry")
        data: Dict[str, Any] = robot if robot is not None else {
            "link": "down", "simulation": not self.hardware, "awake": False, "script": False,
            "power_command": None, "gait": "trot", "mode": "turn", "torch": False, "ring": "#000000",
            "speed_scale": 1.0, "speed_max": 1.0, "height_mm": 0, "walking": False, "emote": False,
            "maintenance": {}, "status": DAEMON_DOWN_STATUS, "gamepad": None,
            "versions": {"sdk": sdk_version(), "firmware": None, "firmware_shipped": shipped_version(),
                         "firmware_update": False},
            "battery": {"percent": None, "level": None},
        }
        fan = fan_service.status() if self.hardware else None
        data.update(
            fan=fan[0] if fan is not None else None,
            fan_auto=fan is not None and fan[1],
            cpu_temp=fan_service.cpu_temp_c(),
            host=socket.gethostname(),
            wifi=self.wifi.state if self.wifi is not None else None,
            cam_rec=camera.recording_status() if camera is not None else None,
            viewers=camera.viewers if camera is not None else 0,
        )
        data["versions"]["sdk_update"] = self.sdk_update
        if self.update:
            data["maintenance"] = self.update
            if self.update.get("running"):
                data["status"] = UPDATE_JOB[1]
        if self.talkie.note:
            self.note(self.talkie.note)
            self.talkie.note = ""
        if self._note and time.monotonic() < self._note_until:
            data["status"] = self._note
        return data


def build_server(web: "Web", camera: Any, record_dir: Path, snapshot: Any, access: Access,
                 https: bool = False) -> "tuple[Flask, SocketIO]":
    """Flask app (page, camera, recordings, report) and its Socket.IO events, behind the access code.

    The robot's events go to chromapid (``web.link``); the camera, Wi-Fi, talkie-walkie and power stay here.
    """
    link = web.link
    app = Flask(__name__, static_folder=str(STATIC_DIR))
    app.secret_key = access.secret_key
    app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Strict", SESSION_COOKIE_SECURE=https,
                      PERMANENT_SESSION_LIFETIME=SESSION_LIFETIME_S)
    socketio = SocketIO(app, async_mode="threading", ping_interval=SOCKET_PING_INTERVAL_S,
                        ping_timeout=SOCKET_PING_TIMEOUT_S)
    clients: Dict[str, str] = {}
    clients_lock = threading.Lock()

    def pilot_only(handler: Callable[[Any], None]) -> Callable[[Any], None]:
        """Drop the commands of watching pages."""
        @functools.wraps(handler)
        def checked(data: Any = None) -> None:
            with clients_lock:
                pilot = next(iter(clients), None)
            if request.sid == pilot:  # type: ignore[attr-defined]
                handler(data)
        return checked

    def announce_roles() -> None:
        with clients_lock:
            sids = list(clients)
        for i, sid in enumerate(sids):
            socketio.emit("role", {"pilot": i == 0, "watchers": len(sids) - 1}, to=sid)

    def signed_in() -> bool:
        return access.configured and session.get("access") == access.generation

    def sign_in() -> None:
        session.permanent = True
        session["access"] = access.generation

    def posted(key: str = "code") -> str:
        return str((request.get_json(silent=True) or {}).get(key, ""))

    def refused(error: str, wait_s: float) -> Any:
        return {"error": error + (f": wait {wait_s:.0f} s" if wait_s else ""), "wait_s": wait_s}, 403

    def sign_out_on_new_code() -> None:
        """Close the connections opened with an older access code."""
        while True:
            socketio.sleep(CODE_CHECK_S)
            current = access.generation
            with clients_lock:
                stale = [sid for sid, generation in clients.items() if generation != current]
            for sid in stale:
                socketio.server.disconnect(sid, namespace="/")

    socketio.start_background_task(sign_out_on_new_code)

    @app.before_request
    def require_access() -> Any:
        """Everything but the page and its sign-in screen needs a session."""
        if request.endpoint not in OPEN_ENDPOINTS and not signed_in():
            return Response("sign in first", status=401)
        return None

    @app.route("/auth/state")
    def auth_state() -> Any:
        return {"configured": access.configured, "signed_in": signed_in(), "min_length": MIN_CODE_LENGTH}

    @app.route("/auth/setup", methods=["POST"])
    def auth_setup() -> Any:
        """The first visitor chooses the access code."""
        try:
            if not access.choose(posted()):
                return {"error": "an access code is already set: enter it"}, 409
        except ValueError as exc:
            return {"error": str(exc)}, 400
        sign_in()
        return {"ok": True}

    @app.route("/auth/login", methods=["POST"])
    def auth_login() -> Any:
        ok, wait_s = access.check(posted())
        if not ok:
            return refused("wrong code", wait_s)
        sign_in()
        return {"ok": True}

    @app.route("/auth/change", methods=["POST"])
    def auth_change() -> Any:
        """A new code, given the current one: every other browser must enter it."""
        ok, wait_s = access.check(posted("current"))
        if not ok:
            return refused("wrong current code", wait_s)
        try:
            access.set_code(posted())
        except ValueError as exc:
            return {"error": str(exc)}, 400
        sign_in()
        return {"ok": True}

    @app.route("/")
    def index() -> Any:
        return send_from_directory(STATIC_DIR, "index.html")

    @app.route("/favicon.ico")
    def favicon() -> Any:
        return send_file(FAVICON)

    @app.route("/photo")
    def photo() -> Any:
        path = None if camera is None else camera.photo(record_dir / f"{time.strftime('%Y%m%d-%H%M%S')}_photo.jpg")
        if path is None:
            return Response("no camera image", status=404)
        return send_file(path, as_attachment=True)

    @app.route("/video_feed")
    def video_feed() -> Any:
        if camera is None:
            return Response("camera disabled", status=404)
        # Without it, a page gone without closing counted as watching
        sock = request.environ.get("werkzeug.socket")
        if sock is not None and hasattr(socket, "TCP_USER_TIMEOUT"):
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_USER_TIMEOUT, int(STREAM_DEAD_S * 1000))
            except OSError:
                pass
        return Response(camera.mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.route("/recordings/<path:name>")
    def recording(name: str) -> Any:
        return send_from_directory(record_dir.resolve(), name)

    @app.route("/recordings/<name>", methods=["DELETE"])
    def delete_recording(name: str) -> Any:
        """A photo or video of the gallery, nothing else."""
        path = record_dir / name
        if path.parent != record_dir or not name.endswith(RECORDING_SUFFIXES) or not path.is_file():
            return Response("no such recording", status=404)
        path.unlink()
        return {"ok": True}

    @app.route("/gallery")
    def gallery() -> Any:
        """Photos and videos taken from the page, newest first."""
        files = [f for suffix in RECORDING_SUFFIXES
                 for f in sorted(record_dir.glob("*" + suffix), key=lambda f: f.name, reverse=True)]
        return {"files": [{"name": f.name, "kind": "photo" if f.suffix == ".jpg" else "video",
                           "size_mb": round(f.stat().st_size / 1e6, 1)} for f in files]}

    @app.route("/moods")
    def moods() -> Any:
        moods = link.call("moods")  # with the dataset's moves; chromapid down: the built-in moods
        return {"moods": moods if moods is not None else [{"name": m.name, "emoji": m.emoji} for m in led.MOODS]}

    @app.route("/servos")
    def servos() -> Any:
        return {"servos": [{"id": i, "joint": joint} for joint, i in SERVO_SETUP]}

    @app.route("/report")
    def report() -> Any:
        """No copy is kept on the robot."""
        name = f"chromapi_report_{time.strftime('%Y%m%d-%H%M%S')}.txt"
        live = "$ live state (web app)\n" + json.dumps(snapshot(), indent=2, default=str) + "\n"
        with tempfile.TemporaryDirectory() as directory:
            data = write_report(Path(directory) / name, use_bridge=False, extra=live).read_bytes()
        return send_file(io.BytesIO(data), mimetype="text/plain", as_attachment=True, download_name=name)

    @socketio.on("connect")
    def on_connect(auth: Any = None) -> Any:
        if not signed_in():
            return False
        with clients_lock:
            clients[request.sid] = session["access"]  # type: ignore[attr-defined]
        announce_roles()
        return None

    @socketio.on("disconnect")
    def on_disconnect(*_args: Any) -> None:
        with clients_lock:
            was_pilot = next(iter(clients), None) == request.sid  # type: ignore[attr-defined]
            clients.pop(request.sid, None)  # type: ignore[attr-defined]
        if was_pilot:
            link.call("release_axes")
            web.talkie.listen_stop()
            announce_roles()
        elif clients:
            announce_roles()

    @socketio.on("axes")
    @pilot_only
    def on_axes(data: Any) -> None:
        link.call("set_axes", data if isinstance(data, dict) else {})

    @socketio.on("action")
    @pilot_only
    def on_action(data: Any) -> None:
        power = web.action(str((data or {}).get("name", "")))
        if power:
            socketio.emit("goodbye", power)

    @socketio.on("set_speed")
    @pilot_only
    def on_speed(data: Any) -> None:
        link.call("set_speed", float((data or {}).get("value", 1.0)))

    @socketio.on("set_height")
    @pilot_only
    def on_height(data: Any) -> None:
        link.call("set_height", float((data or {}).get("mm", 0.0)))

    @socketio.on("talk")
    @pilot_only
    def on_talk(data: Any) -> None:
        if isinstance(data, (bytes, bytearray)):
            web.talkie.talk(bytes(data))

    @socketio.on("listen_start")
    @pilot_only
    def on_listen_start(data: Any = None) -> None:
        sid = request.sid  # type: ignore[attr-defined]
        web.talkie.listen_start(lambda pcm: socketio.emit("listen", pcm, to=sid))

    @socketio.on("listen_stop")
    @pilot_only
    def on_listen_stop(data: Any = None) -> None:
        web.talkie.listen_stop()

    @socketio.on("set_pad_tilt")
    @pilot_only
    def on_pad_tilt(data: Any) -> None:
        link.call("set_pad_tilt", bool((data or {}).get("on")))

    @socketio.on("set_torch")
    @pilot_only
    def on_torch(data: Any) -> None:
        link.call("set_torch", bool((data or {}).get("on")))

    @socketio.on("forget_settings")
    @pilot_only
    def on_forget_settings(data: Any) -> None:
        link.call("forget_settings", str((data if isinstance(data, dict) else {}).get("what", "")))
        if not link.up:
            web.note(DAEMON_DOWN_STATUS)

    @socketio.on("set_wheel")
    @pilot_only
    def on_set_wheel(data: Any) -> None:
        """``{"emotes": [...]}`` (existing emotes, in pages of 8), or ``{"emotes": null}`` for the default wheel."""
        emotes = (data if isinstance(data, dict) else {}).get("emotes")
        try:
            link.call("set_wheel", [str(e) for e in emotes] if isinstance(emotes, list) else None)
        except ValueError as exc:
            web.note(str(exc))

    @socketio.on("set_ring_color")
    @pilot_only
    def on_ring_color(data: Any) -> None:
        """``{"rgb": [r, g, b]}`` (0-255), ``{"rainbow": true}``, or ``{}`` for the default."""
        data = data if isinstance(data, dict) else {}
        rgb = data.get("rgb")
        link.call("set_ring_color", rgb=[int(c) for c in rgb] if isinstance(rgb, list) and len(rgb) == 3 else None,
                  rainbow=bool(data.get("rainbow")))

    @socketio.on("set_fan")
    @pilot_only
    def on_fan(data: Any) -> None:
        if web.hardware:
            data = data or {}
            fan_service.request(None if data.get("auto") else float(data.get("percent", 100.0)))

    def wifi_job(job: Callable[[Wifi], None]) -> None:
        """Run a Wi-Fi request off the socket's thread (scans and joins take seconds); its error goes to that page."""
        wifi, sid = web.wifi, request.sid  # type: ignore[attr-defined]
        if wifi is None:
            socketio.emit("wifi_error", "Wi-Fi settings work on the robot only", to=sid)
            return

        def run() -> None:
            try:
                job(wifi)
            except WifiError as exc:
                socketio.emit("wifi_error", str(exc), to=sid)

        threading.Thread(target=run, name="chromapi-wifi", daemon=True).start()

    @socketio.on("wifi_scan")
    @pilot_only
    def on_wifi_scan(data: Any = None) -> None:
        """``{"scan": false}``: only the hotspot's name and password (no scan, seconds faster)."""
        sid, scan = request.sid, (data or {}).get("scan", True)  # type: ignore[attr-defined]
        wifi_job(lambda wifi: socketio.emit("wifi_networks", {"networks": wifi.networks() if scan else None,
                                                              "hotspot": wifi.hotspot()}, to=sid))

    @socketio.on("wifi_connect")
    @pilot_only
    def on_wifi_connect(data: Any) -> None:
        data = data if isinstance(data, dict) else {}
        wifi_job(lambda wifi: wifi.connect(str(data.get("ssid", "")), str(data.get("password", "")),
                                           bool(data.get("wpa3_only"))))

    @socketio.on("wifi_forget")
    @pilot_only
    def on_wifi_forget(data: Any) -> None:
        ssid = str((data if isinstance(data, dict) else {}).get("ssid", ""))
        wifi_job(lambda wifi: wifi.forget(ssid))

    @socketio.on("wifi_hotspot")
    @pilot_only
    def on_wifi_hotspot(data: Any) -> None:
        on = bool((data or {}).get("on"))
        wifi_job(lambda wifi: wifi.set_hotspot(on))

    @socketio.on("camera_record")
    @pilot_only
    def on_camera_record(data: Any) -> None:
        if camera is None:
            return
        if (data or {}).get("on"):
            camera.start_recording(record_dir / f"{time.strftime('%Y%m%d-%H%M%S')}_camera.avi")
        else:
            camera.stop_recording()

    return app, socketio



def check_updates(web: Web) -> None:
    """Every UPDATE_CHECK_S, the latest signed release into ``web.sdk_update`` (quiet without the Internet)."""
    while not web.shutting_down:
        try:
            web.sdk_update = sdk_update.check()
        except (sdk_update.UpdateError, OSError, subprocess.TimeoutExpired) as exc:
            logger.warning("Update check: %s", exc)
        time.sleep(UPDATE_CHECK_S)


def watch_wifi(web: Web) -> None:
    """Every WIFI_REFRESH_S, the network the robot is on into ``web.wifi.state`` (nmcli stays off the page's calls)."""
    while not web.shutting_down and web.wifi is not None:
        web.wifi.refresh()
        time.sleep(WIFI_REFRESH_S)


def _lan_ip() -> str:
    """This machine's LAN address (no packet is sent)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            return str(s.getsockname()[0])
    except OSError:
        return "127.0.0.1"


def main() -> int:
    """Serve the web app until Ctrl-C (or systemd's SIGINT)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sim", action="store_true", help="on a PC: the simulation's chromapid (started if none runs)")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--no-camera", action="store_true")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--record-dir", type=Path, default=Path.home() / "chromapi_recordings",
                        help="where the camera Record button saves its videos")
    parser.add_argument("--http", action="store_true",
                        help="plain HTTP instead of HTTPS (no phone microphone, traffic readable on the network)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    hardware = not args.sim

    if args.sim:  # the simulation's chromapid, started (with its window) if none runs
        RemoteChromapi(sim=True).__enter__().disconnect()
    link = RobotLink(LOCAL)
    web = Web(link, hardware, Talkie(link, load_config().get("audio", {}), hardware))
    camera = None
    if hardware and not args.no_camera:
        from chromapi.web.camera import CameraStreamer

        camera = CameraStreamer(load_config().get("camera", {}), device=args.camera_index)
        camera.start()
    certificate = None if args.http else tls_certificate()
    app, socketio = build_server(web, camera, args.record_dir, lambda: web.telemetry(camera), Access(),
                                 https=certificate is not None)
    threading.Thread(
        target=lambda: socketio.run(app, host=args.host, port=args.port, use_reloader=False,
                                    allow_unsafe_werkzeug=True, log_output=False,
                                    ssl_context=tls_context(certificate) if certificate else None),
        name="chromapi-web", daemon=True,
    ).start()
    scheme = "https" if certificate else "http"
    if args.sim:
        logger.info("Web app on %s://localhost:%d", scheme, args.port)
    elif args.host == "0.0.0.0":
        logger.info("Web app on %s://%s.local:%d (or %s://%s:%d)", scheme, socket.gethostname().split(".")[0],
                    args.port, scheme, _lan_ip(), args.port)
    else:
        logger.info("Web app on %s://%s:%d", scheme, args.host, args.port)

    if hardware:
        threading.Thread(target=check_updates, args=(web,), name="chromapi-update-check", daemon=True).start()
        web.wifi = Wifi()
        threading.Thread(target=watch_wifi, args=(web,), name="chromapi-wifi-watch", daemon=True).start()
    up_since: Optional[float] = None  # [s] chromapid answering since
    confirmed, said_goodbye = False, False
    try:
        while True:
            data = web.telemetry(camera)
            socketio.emit("telemetry", data)
            power = data.get("power_command")  # the gamepad's START, an empty battery
            if power and not said_goodbye:
                socketio.emit("goodbye", power)
            said_goodbye = bool(power)
            now = time.monotonic()
            up_since = (up_since or now) if link.up else None
            if not confirmed and up_since is not None and now - up_since >= UPDATE_CONFIRM_S:
                sdk_update.confirm()  # the new version runs: no going back
                confirmed = True
            web.talkie.close_idle()
            time.sleep(TELEMETRY_PERIOD_S)
    except KeyboardInterrupt:
        pass
    finally:
        web.shutting_down = True
        web.talkie.listen_stop()
        if camera is not None:
            camera.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
