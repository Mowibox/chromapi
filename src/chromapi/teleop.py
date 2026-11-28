# SPDX-License-Identifier: Apache-2.0
"""What Chromapi does for the web page and the gamepad, run in chromapid.

:class:`Teleop` turns their intentions (sticks, Wake up, emotes, Lean, ring, maintenance, power) into Chromapi calls;
the web app reaches it through chromapid (:meth:`Teleop.call`). While a script drives, the page waits.
"""

import logging
import math
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

from chromapi.chromapi import (
    AUDIO_DIR,
    IDLE_LED_RGB,
    USER_CALIBRATION_PATH,
    Chromapi,
    HardwareBackend,
    forget_calibration,
    load_config,
    save_calibration,
    sdk_version,
)
from chromapi.estimation.attitude import tilt
from chromapi.hardware.battery import CRITICAL, EMPTY, LOW, OK
from chromapi.input.gamepad import GamepadInput
from chromapi.locomotion.balance import BalanceMove
from chromapi.locomotion.gait import WALK_POSTURE
from chromapi.locomotion.recorded_move import (
    EMOTE_MAX_TILT_DEG,
    RecordedLegMove,
    RecordedMove,
    RecordedMoves,
)
from chromapi.media import led
from chromapi.utils.flash import shipped_version, update_available

logger = logging.getLogger(__name__)

INPUT_TIMEOUT_S = 0.4  # [s]
JOYSTICK_DEADZONE = 0.12
NOMINAL_LINEAR_MPS = 0.12  # [m.s⁻¹] at 100 %
MAX_SPEED_SCALE = 2.0
LOW_BATTERY_SPEED_SCALE = 1.0  # speed cap when the battery is low
MIN_SPEED_SCALE = 0.25
BATTERY_MOODS: Dict[Optional[str], str] = {LOW: "tired", CRITICAL: "alert"}
_LEVEL_RANK: Dict[Optional[str], int] = {None: 0, OK: 0, LOW: 1, CRITICAL: 2, EMPTY: 3}
MAX_ANGULAR_RAD_S = math.radians(40.0)  # [rad.s⁻¹]
MAX_LEAN_RAD = math.radians(6.0)  # [rad] at full stick
MAX_LEAN_SHIFT_M = 0.03  # [m] at full stick
HEIGHT_RANGE_M = (-0.04, 0.02)  # [m]
TICK_S = 0.02  # [s] teleop loop
# Gamepad: DualShock-like raw joystick numbers (``jstest /dev/input/js0``)
PAD_DEVICE = "/dev/input/js0"
PAD_CROSS, PAD_CIRCLE, PAD_TRIANGLE, PAD_SQUARE = "0", "1", "2", "3"
PAD_L1, PAD_L2, PAD_R2, PAD_SHARE, PAD_START, PAD_L3, PAD_R3 = "4", "6", "7", "8", "9", "11", "12"
PAD_IDLE_S = 1.0  # [s] at rest this long, the gamepad hands the sticks back to the page
PAD_RETRY_S = 2.0  # [s] how often to look for a gamepad
PAD_SHUTDOWN_HOLD_S = 3.0  # [s] START held
PAD_HEIGHT_RATE_MPS = 0.02  # [m.s⁻¹] D-pad up/down held
PAD_SPEED_STEP = 0.25  # per D-pad press
PAD_TILT_FULL_RAD = math.radians(30.0)  # [rad] controller tilt for a full lean
PAD_TILT_SIGNS = (1.0, -1.0)  # (forward, right)
PAD_FLASH_S = led.BATTERY_FLASH_S  # [s] battery or mood shown on the light bar
PAD_BATTERY_LOW_PERCENT = 20
PAD_BATTERY_CHECK_S = 10.0  # [s]
STATE_STALE_S = 1.0  # [s]
# [0.1 % rated torque] above it at start-up, the firmware still holds the robot up (standing ~125, lying 0)
HELD_LOAD = 80.0
EMPTY_SHUTDOWN_S = 10.0  # [s] at 0 %, time to lie down before powering the Pi off
#: The maintenance jobs, serial port handed over (the SDK update is the web app's, to work without chromapid)
MAINTENANCE = {
    "calibrate_imu": (["calibrate", "imu"], "Calibrating the IMU: keep Chromapi still on a level floor"),
    "calibrate_servos": (["calibrate", "servos", "--all", "--yes"], "Calibrating the servos: keep the legs clear"),
    "update_firmware": (["flash", "--yes"], "Flashing the firmware: do not switch the robot off"),
    "pair_gamepad": (["gamepad", "pair"], "Pairing: hold the controller's pair button until its light flashes fast"),
}
# New servos come with ID 1: set them up from the highest ID down
SERVO_SETUP = sorted(load_config()["servos"]["id_map"].items(), key=lambda joint_id: -joint_id[1])
MAINTENANCE.update({f"setup_servo_{i}": (["motors", "setup", "--id", str(i)], f"Setting up servo {i} ({joint})")
                    for joint, i in SERVO_SETUP})
MAINTENANCE_TIMEOUT_S = 15 * 60  # [s]
MAINTENANCE_CANCEL_S = 5.0  # [s] then killed
UNCANCELLABLE = {"update_firmware"}  # stopped mid-flash, the board stays in reset
POWER_COMMANDS = {"shutdown": "poweroff", "reboot": "reboot"}  # page action -> systemctl command
#: What the page may still do while a script drives Chromapi ("rest" takes it back; the gamepad is the script's)
WHILE_SCRIPT = {"rest", "identify", "show_battery", "maintenance_cancel", *POWER_COMMANDS}
SCRIPT_STATUS = "A script is driving Chromapi: Rest takes it back"
LENT_STATUS = "A program of the robot is using the motherboard: Chromapi is back when it ends"
GREETING_SOUND = AUDIO_DIR / "greeting.wav"
DATASET_MOOD = "happy"  # ring and sound of a dataset move that names no (known) mood
#: What the web app may ask (:meth:`Teleop.call`)
APP_CALLS = frozenset({"request", "set_axes", "release_axes", "set_speed", "set_height", "set_pad_tilt", "set_torch",
                       "set_ring_color", "ring_listening", "moods", "telemetry", "forget_settings", "set_wheel"})
MOVE_EMOTES = ("greet", "kick_left", "kick_right")  # the page's moves; the moods are "mood:<name>"
WHEEL_PAGE = 8  # emotes per page of the page's quick wheel (as many pages as it takes)
DEFAULT_WHEEL = ["greet", "mood:happy", "mood:yes", "mood:no", "mood:surprised", "mood:dizzy", "mood:excited",
                 "kick_left"]
#: Settings the page can reset to the defaults: what they are, for its status
SETTINGS = {"servos": "Servo centers", "imu": "IMU tilt", "ring": "Ring colour"}


def _in_circle(x: float, y: float) -> Tuple[float, float]:
    """Clamp a stick to the unit circle."""
    norm = math.hypot(x, y)
    return (x / norm, y / norm) if norm > 1.0 else (x, y)


class WebInput:
    """Latest sticks from the page, centred when the page goes silent."""

    def __init__(self) -> None:
        """Sticks centred, no message yet."""
        self._lock = threading.Lock()
        self._axes: Dict[str, float] = {}
        self._last_s = float("-inf")  # [s]

    def set_axes(self, axes: Dict[str, Any]) -> None:
        """Store ``lx``, ``ly``, ``rx``, ``ry`` in [-1, 1] (y up-positive), with a deadzone."""
        clean = {}
        for key in ("lx", "ly", "rx", "ry"):
            value = min(max(float(axes.get(key, 0.0)), -1.0), 1.0)
            clean[key] = 0.0 if abs(value) < JOYSTICK_DEADZONE else value
        with self._lock:
            self._axes, self._last_s = clean, time.monotonic()

    def release(self) -> None:
        """Centre the sticks now (last page disconnected)."""
        with self._lock:
            self._axes = {}

    def read(self) -> Dict[str, float]:
        """The sticks, all zero if the page has been silent for :data:`INPUT_TIMEOUT_S`."""
        with self._lock:
            if time.monotonic() - self._last_s >= INPUT_TIMEOUT_S:
                self._axes = {}
            return {key: self._axes.get(key, 0.0) for key in ("lx", "ly", "rx", "ry")}


class GamepadControl:
    """The gamepad, driving the same :class:`Teleop` as the page; it takes over while moved."""

    def __init__(self, device: str = PAD_DEVICE, open_pad: Callable[[str], Any] = GamepadInput) -> None:
        """Nothing opened yet: :meth:`poll` looks for the device every :data:`PAD_RETRY_S`."""
        self.device, self._open = device, open_pad
        self._pad: Any = None
        self._next_try = float("-inf")  # [s]
        self._failures = 0  # opening attempts failed in a row
        self._held_before: Optional[Set[str]] = None
        self._polled = float("-inf")  # [s] last poll
        self._shutdown_since: Optional[float] = None  # [s] START held since; -inf once the shutdown is asked
        self._last_active = float("-inf")  # [s]
        self.sticks = dict.fromkeys(("lx", "ly", "rx", "ry"), 0.0)
        self.mood = 0  # index in led.MOODS, chosen with L2/R2
        self.tilt_lean = False  # Settings: in Lean mode, the controller's tilt leans the robot too
        self._tilt_zero: Optional[Tuple[float, float]] = None  # [rad] the controller's pose when tilting started
        self._color: Optional[Tuple[int, int, int]] = None  # last light bar colour sent
        self._flash: Tuple[Tuple[int, int, int], float] = (IDLE_LED_RGB, float("-inf"))  # (colour, until [s])
        self.battery: Optional[Tuple[int, bool]] = None  # (percent, charging) of the controller
        self._battery_next = float("-inf")  # [s]
        self._battery_warned = False

    @property
    def connected(self) -> bool:
        """A gamepad is open and still there."""
        return self._pad is not None and self._pad.connected

    def active(self, now: float) -> bool:
        """The gamepad moved within :data:`PAD_IDLE_S`: it drives, the page's sticks wait."""
        return self.connected and now - self._last_active < PAD_IDLE_S

    def rumble(self, pulses: int) -> None:
        """Buzz the controller, if there is one."""
        if self.connected:
            self._pad.rumble(pulses)

    def close(self) -> None:
        """When chromapid stops: the light bar gets its own colour back."""
        if self._pad is not None:
            self._pad.stop()
            self._pad = None

    def _reconnect(self, now: float) -> bool:
        if self.connected:
            return True
        self.close()
        self.sticks = dict.fromkeys(self.sticks, 0.0)
        self._held_before, self._shutdown_since, self._tilt_zero, self._color = None, None, None, None
        self.battery, self._battery_next, self._battery_warned = None, float("-inf"), False
        if now < self._next_try or not os.path.exists(self.device):
            return False
        self._next_try = now + PAD_RETRY_S
        pad = self._open(self.device)
        try:
            pad.start()
        except OSError as exc:
            self._failures += 1  # a just-paired pad fails once, before udev sets js0's group
            if self._failures == 2:
                logger.warning("Gamepad: %s", exc)
            return False
        logger.info("Gamepad connected on %s", self.device)
        self._pad, self._failures = pad, 0
        return True

    def poll(self, teleop: "Teleop", now: float) -> None:
        """Read the gamepad: sticks for :meth:`Teleop._drive`, buttons as the page's actions."""
        if not self._reconnect(now):
            return
        user = self._pad.read()
        self.sticks = {"lx": user.lateral, "ly": user.forward, "rx": -user.turn, "ry": user.vertical}
        self._pad.motion = self.tilt_lean and teleop.mode == "lean"
        if self._pad.motion:
            self._tilt_sticks()
        else:
            self._tilt_zero = None
        held = set(user.held)
        if held or any(self.sticks.values()):
            self._last_active = now
        # The D-pad only reports held directions: a press is a new one
        before = held if self._held_before is None else self._held_before
        self._held_before = held
        for button in sorted(set(user.pressed) | (held - before)):
            self._press(button, teleop, now)
        self._hold_to_shutdown(held, teleop, now)
        dt, self._polled = min(now - self._polled, 2 * TICK_S), now  # [s]
        rise = ("dpad_up" in held) - ("dpad_down" in held)
        if rise:
            teleop.height = min(max(teleop.height + rise * PAD_HEIGHT_RATE_MPS * dt, HEIGHT_RANGE_M[0]),
                                HEIGHT_RANGE_M[1])
        color = self._flash[0] if now < self._flash[1] else led.dimmed(led.idle_color())
        if color != self._color:
            self._pad.set_color(color)
            self._color = color
        self._check_battery(teleop, now)

    def _tilt_sticks(self) -> None:
        """The controller's tilt since Lean started, as the right stick."""
        gravity = self._pad.tilt()
        if gravity is None:
            return  # no motion sensors: the right stick still leans
        x, y, z = gravity
        norm = math.sqrt(x * x + y * y + z * z) or 1.0
        forward, right = math.atan2(z, y), math.asin(min(max(x / norm, -1.0), 1.0))  # [rad]
        if self._tilt_zero is None:
            self._tilt_zero = (forward, right)
        if self.sticks["rx"] or self.sticks["ry"]:
            return
        tilt = ((forward - self._tilt_zero[0] + math.pi) % (2 * math.pi) - math.pi, right - self._tilt_zero[1])
        for key, angle, sign in zip(("ry", "rx"), tilt, PAD_TILT_SIGNS):
            value = min(max(sign * angle / PAD_TILT_FULL_RAD, -1.0), 1.0)
            self.sticks[key] = 0.0 if abs(value) < JOYSTICK_DEADZONE else value

    def _press(self, button: str, teleop: "Teleop", now: float) -> None:
        names = [mood.name for mood in led.MOODS]
        if button == PAD_CROSS:
            teleop.request("rest" if teleop.awake else "wake")
        elif button == PAD_SQUARE:
            teleop.request("greet")
        elif button == PAD_TRIANGLE:
            teleop.request("kick")
        elif button == PAD_CIRCLE:
            teleop.request(f"mood:{names[self.mood]}")
        elif button in (PAD_L2, PAD_R2):
            self.mood = (self.mood + (1 if button == PAD_R2 else -1)) % len(names)
            teleop.status = f"Mood: {names[self.mood]} (Circle plays it)"
            self._flash = (led.PAD_MOOD_COLORS[names[self.mood]], now + PAD_FLASH_S)
        elif button == PAD_L1:
            teleop.ring.torch = not teleop.ring.torch
        elif button == PAD_L3:
            teleop.request("crawl" if teleop.gait == "trot" else "trot")
        elif button == PAD_R3:
            teleop.request("lean" if teleop.mode == "turn" else "turn")
        elif button == PAD_SHARE:
            teleop.request("show_battery")
            percent = teleop.robot.battery.percent
            if percent is not None:
                self._flash = (led.battery_color(percent), now + PAD_FLASH_S)
        elif button in ("dpad_left", "dpad_right"):
            step = PAD_SPEED_STEP if button == "dpad_right" else -PAD_SPEED_STEP
            teleop.speed_scale = min(max(teleop.speed_scale + step, MIN_SPEED_SCALE), teleop.max_speed_scale)

    def _hold_to_shutdown(self, held: Set[str], teleop: "Teleop", now: float) -> None:
        """START held :data:`PAD_SHUTDOWN_HOLD_S` powers off."""
        if PAD_START not in held:
            self._shutdown_since = None
            return
        if self._shutdown_since is None:
            self._shutdown_since = now
        left = PAD_SHUTDOWN_HOLD_S - (now - self._shutdown_since)  # [s]; -inf once asked
        if left <= 0.0 and self._shutdown_since != float("-inf"):
            self._shutdown_since = float("-inf")  # once per hold
            teleop.request("shutdown")
        elif left > 0.0:
            teleop.status = f"Keep holding START to power off ({math.ceil(left):.0f} s)"

    def _check_battery(self, teleop: "Teleop", now: float) -> None:
        if now < self._battery_next:
            return
        self._battery_next = now + PAD_BATTERY_CHECK_S
        self.battery = self._pad.battery()
        if self.battery is None:
            return
        percent, charging = self.battery
        if charging or percent > PAD_BATTERY_LOW_PERCENT:
            self._battery_warned = False
        elif not self._battery_warned:
            self._battery_warned = True
            self._pad.rumble(2)
            teleop.status = f"Controller battery low: {percent} %"


class Teleop:
    """What Chromapi is doing for the page and the gamepad; every robot call happens in :meth:`tick`'s thread."""

    def __init__(self, robot: Chromapi, web_input: WebInput, hardware: bool,
                 pad: Optional[GamepadControl] = None, calibration_path: Optional[Path] = None) -> None:
        """Start lying down, trot, turn mode, full speed; ``calibration_path``: where the page's settings are kept."""
        self.calibration_path = calibration_path
        self.wheel: List[str] = list(DEFAULT_WHEEL)  # the page's quick emotes, chosen by its owner
        saved_wheel: Any = None
        if calibration_path is not None:
            settings = load_config(calibration_path=calibration_path)
            saved = settings.get("ring") or {}
            self.set_ring_color(saved.get("rgb"), bool(saved.get("rainbow")), save=False)
            saved_wheel = settings.get("wheel")
        self.robot = robot
        self.web_input = web_input
        self.pad = pad
        self.hardware = hardware
        self.ring = led.LedRing(robot)
        self.awake = False
        self.gait = "trot"
        self.mode = "turn"  # right stick turns; "lean": it tilts the chassis
        self._lean_target: Optional[Tuple[float, ...]] = None  # last (x, y, roll, pitch) sticks sent
        self._leaning = False
        self._lean_height0 = 0.0  # [m] height offset when Lean started
        self.height = 0.0  # [m] chassis height offset, both modes
        self.speed_scale = 1.0
        self.status = "Ready: press Wake up"
        self.shutting_down = False
        self.on_shutdown: Callable[[str], None] = lambda power: None  # "shutdown" or "reboot", to the pages
        self._actions: "queue.Queue[str]" = queue.Queue()
        self._emote: Optional[Union[RecordedLegMove, RecordedMove]] = None
        self._next_greeting_leg = "tl"
        self._next_kick_leg = "tr"
        self._body = BalanceMove(dt=1.0 / robot.loop_hz)  # Lean and the emotes' weight shift
        self._moves = RecordedMoves()  # mood gestures, greeting and kick: assets/moves
        if saved_wheel is not None:
            try:
                self.set_wheel(saved_wheel, save=False)
            except ValueError:
                logger.warning("The saved quick wheel lists unknown emotes: the default one")
        dataset = (getattr(robot, "config", None) or {}).get("moves", {}).get("dataset")
        if dataset:  # downloaded (or the cache) without holding the start-up
            threading.Thread(target=self._load_dataset, args=(dataset,), daemon=True).start()
        self._empty_since: Optional[float] = None  # [s]
        self._battery_rank = 0  # lowest level seen (_LEVEL_RANK)
        self._battery_mood: Optional[str] = None  # played once the emote ends
        self._greeted = False
        self.maintenance: Dict[str, Any] = {}  # job, running, ok, cancelled, log
        self._tool: Optional["subprocess.Popen[str]"] = None
        self.power: Optional[str] = None  # "shutdown" or "reboot" once asked: the web app says goodbye
        self.script = False  # a script drives Chromapi (chromapid): the page waits, the gamepad is the script's
        self.lent = False  # chromapid lent the serial port to a program of the robot
        # chromapid's: take control back from the script, and hand the serial port to a maintenance tool
        self.take_back: Callable[[], bool] = lambda: False
        self.hand_port_over: Callable[[], Any] = lambda: self.robot.disconnect()
        self.take_port_back: Callable[[], bool] = lambda: self.robot.connect()

    def request(self, action: str) -> None:
        """Queue an action (see :meth:`_do`); ``maintenance_cancel`` acts at once."""
        if action == "maintenance_cancel":
            self.cancel_maintenance()
        else:
            self._actions.put(action)

    def cancel_maintenance(self) -> None:
        """Ctrl-C the running maintenance tool (not a flash)."""
        tool = self._tool
        if self.maintenance.get("job") in UNCANCELLABLE or tool is None or tool.poll() is not None:
            return
        self.maintenance["cancelled"] = True
        self.status = "Cancelling..."
        tool.send_signal(signal.SIGINT)
        threading.Timer(MAINTENANCE_CANCEL_S, tool.kill).start()

    @property
    def walking(self) -> bool:
        """A walk is under way (not settled on the neutral stance)."""
        return self.robot.is_walking

    @property
    def max_speed_scale(self) -> float:
        """Speed slider limit, lower when the battery is low."""
        return LOW_BATTERY_SPEED_SCALE if self.robot.battery.level in (LOW, CRITICAL, EMPTY) else MAX_SPEED_SCALE

    def _cap_speed(self) -> None:
        if self.speed_scale > self.max_speed_scale:
            self.speed_scale = self.max_speed_scale
            self.status = f"Battery low: speed capped at {self.max_speed_scale:.0%}"

    @property
    def emote_running(self) -> bool:
        """An emote is playing."""
        return self._emote is not None

    def tick(self) -> None:
        """One loop step: actions, emote, battery, sticks (while a script drives: only Rest, power, battery)."""
        if self.maintenance.get("running"):
            return
        if self.pad is not None and not self.script:  # the gamepad is the script's while it drives
            self.pad.poll(self, time.monotonic())
        while not self._actions.empty():
            action = self._actions.get()
            if self.script and action == "rest" and self.take_back():
                self.script, self.awake = False, True  # Chromapi lies down from wherever the script left it
            elif self.script and action not in WHILE_SCRIPT:
                self.status = SCRIPT_STATUS
                continue
            self._do(action)
        if self._emote is not None and (self._emote.done or self.robot.active_move is not self._emote):
            if self.robot.active_move is self._emote:
                self.robot.stop_move()
            self._emote = None
        self._check_battery()
        self._cap_speed()
        if self.awake and self._emote is None and not self.script:
            self._drive()

    def port_lent(self, on: bool) -> None:
        """The serial port lent by chromapid to a program of the robot (on), or taken back (off)."""
        self.lent = on
        if self.maintenance.get("running"):
            return  # the page's own maintenance: its status stays
        self.status = LENT_STATUS if on else "Ready: press Wake up"

    def script_driving(self, on: bool) -> None:
        """chromapid: a script took control (the page waits, the gamepad is its), or left it (Chromapi as it left it)."""
        self.script = on
        if on:
            self._emote, self._leaning, self._lean_target = None, False, None
            self.ring.stop()  # the ring is the script's: its colours are not drawn over
            self.status = SCRIPT_STATUS
            return
        self.awake = self.robot.torque_on
        self.ring.set_persistent(led.render_idle if self.awake else led.render_off)
        self.ring.start()
        self.status = "The script ended: Chromapi " + ("is standing" if self.awake else "lies down")

    # -- the web app's calls (chromapid) ------------------------------------------------------

    def call(self, name: str, args: Tuple[Any, ...] = (), kwargs: Optional[Dict[str, Any]] = None) -> Any:
        """One of :data:`APP_CALLS`, for the web app."""
        if name not in APP_CALLS:
            raise ValueError(f"not a web app call: {name!r}")
        return getattr(self, name)(*args, **(kwargs or {}))

    def set_axes(self, axes: Dict[str, Any]) -> None:
        """The page's sticks."""
        self.web_input.set_axes(axes or {})

    def release_axes(self) -> None:
        """The driving page left: its sticks centred now."""
        self.web_input.release()

    def set_speed(self, value: float) -> None:
        """Speed scale, clamped to what the battery allows."""
        self.speed_scale = min(max(float(value), MIN_SPEED_SCALE), self.max_speed_scale)

    def set_height(self, mm: float) -> None:
        """Chassis height offset [mm], clamped."""
        self.height = min(max(float(mm) / 1000.0, HEIGHT_RANGE_M[0]), HEIGHT_RANGE_M[1])

    def set_pad_tilt(self, on: bool) -> None:
        """In Lean mode, the controller's tilt leans Chromapi too."""
        if self.pad is not None:
            self.pad.tilt_lean = bool(on)

    def set_torch(self, on: bool) -> None:
        """The whole ring white, over every animation."""
        self.ring.torch = bool(on)

    def set_ring_color(self, rgb: Optional[List[int]] = None, rainbow: bool = False, save: bool = True) -> None:
        """The ring's idle colour (0-255), the rainbow, or the default (nothing given); kept for the next start."""
        rgb = [int(c) for c in rgb] if isinstance(rgb, list) and len(rgb) == 3 else None
        if rainbow:
            led.set_idle_rainbow()
        else:
            led.set_idle_color(tuple(rgb) if rgb is not None else None)  # type: ignore[arg-type]
        if save and self.calibration_path is not None:
            try:
                if rainbow or rgb is not None:
                    save_calibration({"ring": {"rgb": rgb, "rainbow": rainbow}}, self.calibration_path)
                else:
                    forget_calibration(["ring"], self.calibration_path)  # the default again
            except OSError as exc:
                logger.warning("The ring's colour is not kept for the next start: %s", exc)

    def forget_settings(self, what: str) -> None:
        """Back to the defaults: ``"servos"`` or ``"imu"`` (their calibration, Chromapi lying limp), or ``"ring"``."""
        if what not in SETTINGS:
            raise ValueError(f"not a setting: {what!r}")
        if what == "ring":
            self.set_ring_color()
        elif self.awake or self.script or self.robot.torque_on:
            self.status = f"{SETTINGS[what]}: lay Chromapi down first"
            return
        elif self.calibration_path is not None:
            forget_calibration([what], self.calibration_path)
            if isinstance(self.robot.backend, HardwareBackend):  # taken now: limp, nothing moves
                self.robot.config = load_config(calibration_path=self.calibration_path)
                self.robot.backend.apply_calibration(self.robot.config)
        logger.info("%s reset to the default", SETTINGS[what])
        self.status = f"{SETTINGS[what]}: back to the default" + ("" if what == "ring" else ", calibrate again")

    def set_wheel(self, emotes: Optional[List[str]] = None, save: bool = True) -> None:
        """The quick wheel's emotes (existing ones, each once, in pages of WHEEL_PAGE), kept; None: the default."""
        if emotes is None:
            self.wheel = list(DEFAULT_WHEEL)
            if self.calibration_path is not None:
                forget_calibration(["wheel"], self.calibration_path)
            return
        known = set(MOVE_EMOTES) | {"mood:" + m["name"] for m in self.moods()}
        if not isinstance(emotes, list) or not all(e in known for e in emotes):
            raise ValueError("the quick wheel only takes emotes")
        self.wheel = list(dict.fromkeys(emotes))  # each once, in the order chosen
        if save and self.calibration_path is not None:
            save_calibration({"wheel": self.wheel}, self.calibration_path)

    def ring_listening(self, on: bool) -> None:
        """The web app streams Chromapi's microphone: shown on the ring."""
        self.ring.listening = bool(on)

    def telemetry(self) -> Dict[str, Any]:
        """The robot's part of what the page shows."""
        return robot_telemetry(self)

    def moods(self) -> List[Dict[str, str]]:
        """The moods menu: the moods, then the dataset's moves."""
        return ([{"name": m.name, "emoji": m.emoji} for m in led.MOODS]
                + [{"name": name, "emoji": "✨"} for name in self.extra_moves()])

    def _do(self, action: str) -> None:
        if action == "wake" and not self.awake:
            self.status = "Waking up"
            self.robot.wake_up(wait=True)
            self.ring.set_persistent(led.render_idle)
            self.awake = True
            self._lean_target, self._leaning = None, False
            self.status = "Standing"
        elif action == "rest" and self.awake:
            self._lie_down()
            self.status = "Lying down"
        elif action in ("trot", "crawl"):
            if self.walking:
                self.status = "Stop walking before changing the gait"
            else:
                self.gait = action
                self.status = f"Gait: {action}"
        elif action in ("turn", "lean"):
            if self.walking or self._emote is not None:
                self.status = "Stop moving before changing the mode"
            else:
                leaving_lean = action == "turn" and self._leaning
                self.mode, self._lean_target, self._leaning = action, None, False
                if leaving_lean:  # the walk takes over where the chassis stands, height included
                    try:
                        self.robot.walk(pattern=self.gait).set_body_height(WALK_POSTURE[2] + self.height)
                    except RuntimeError as exc:  # battery too low: centred, same height
                        self._body.set_body_pose((0.0, 0.0, self.height - self._lean_height0))
                        self.status = str(exc)
                self.status = f"Mode: {action}"
        elif action in ("greet", "kick", "kick_left", "kick_right"):
            self._start_emote(action)
        elif action == "identify":
            self.ring.play_mood("scream")
        elif action == "show_battery":
            percent = self.robot.battery.percent
            if percent is None:
                self.status = "Battery not read yet"
            else:
                self.ring.flash(led.render_battery(percent), led.BATTERY_FLASH_S)
        elif action.startswith("mood:") and (action[5:] in led.MOODS_BY_NAME or action[5:] in self.extra_moves()):
            self._play_mood(action[5:])
        elif action in MAINTENANCE:
            self._start_maintenance(action)
        elif action in POWER_COMMANDS:
            self._shutdown(POWER_COMMANDS[action])

    def resume_if_held(self) -> None:
        """At start-up, take over a robot the firmware still holds standing."""
        state = self.robot.get_state()
        load = max((abs(v) for v in state.joint_loads.values()), default=0.0) if state else 0.0
        logger.info("Start-up servo load: %.0f (held above %.0f)", load, HELD_LOAD)
        if self.hardware and load > HELD_LOAD:
            self._do("wake")
            self.status = "Still standing: resumed"

    def _lie_down(self) -> None:
        self.robot.stop_walk(wait=True)
        self.ring.set_persistent(led.render_off)
        self.robot.rest()
        self.awake = False
        self._emote, self._leaning = None, False

    def _start_maintenance(self, job: str) -> None:
        if not isinstance(self.robot.backend, HardwareBackend):
            self.status = "Maintenance works on the real robot only"
        elif self.awake:
            self.status = "Maintenance: lay Chromapi down first"
        else:
            self.maintenance = {"job": job, "running": True, "ok": None, "cancelled": False, "log": ""}
            self.status = MAINTENANCE[job][1]
            threading.Thread(target=self._maintain, args=(job,), name="chromapi-maintenance", daemon=True).start()

    def _maintain(self, job: str) -> None:
        """Hand the serial port to the ``chromapi`` tool, then take it back with the new calibration."""
        self.ring.stop()
        try:
            self.hand_port_over()
        except RuntimeError as exc:  # chromapid: Chromapi still held up
            self.ring.start()
            self.status = f"Failed: {exc}"
            self.maintenance = {"job": job, "running": False, "ok": False, "cancelled": False, "log": str(exc)}
            return
        try:
            with subprocess.Popen([sys.executable, "-m", "chromapi", *MAINTENANCE[job][0]], stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True) as tool:
                self._tool = tool
                try:
                    log = tool.communicate(timeout=MAINTENANCE_TIMEOUT_S)[0]
                except subprocess.TimeoutExpired:
                    tool.kill()
                    log = tool.communicate()[0] + f"\ntimed out after {MAINTENANCE_TIMEOUT_S:.0f} s"
            ok, log = tool.returncode == 0, log.strip()
        except OSError as exc:
            ok, log = False, str(exc)
        self._tool = None
        cancelled = bool(self.maintenance.get("cancelled"))
        logger.info("Maintenance %s %s:\n%s", job, "cancelled" if cancelled else "done" if ok else "failed", log)
        if ok and isinstance(self.robot.backend, HardwareBackend):
            self.robot.config = load_config()
            self.robot.backend.apply_calibration(self.robot.config)
        # Released after a calibration (its sweep leaves torque on), not after a setup step: its servos stay centred
        if self.take_port_back() and not job.startswith("setup_servo_"):
            self.robot.disable_motors()
        self.ring.start()
        last = log.splitlines()[-1] if log else ""
        outcome = "Cancelled" if cancelled else "Done" if ok else "Failed"
        self.status = f"{outcome}: {last}" if last else outcome
        self.maintenance = {"job": job, "running": False, "ok": ok, "cancelled": cancelled,
                            "log": "\n".join(log.splitlines()[-40:])}

    def _load_dataset(self, dataset: str) -> None:
        """Add the moves of the Hugging Face dataset ``config["moves"]["dataset"]`` to the bundled ones."""
        try:
            self._moves.update(RecordedMoves(dataset))
        except Exception as exc:  # no huggingface_hub, never downloaded and offline, unknown dataset
            logger.warning("Moves of %s not available: %s", dataset, exc)

    def extra_moves(self) -> List[str]:
        """Body moves without a mood of their own (from a dataset): listed after the moods."""
        return [n for n in self._moves.list_moves() if n not in led.MOODS_BY_NAME and not self._moves.is_leg_move(n)]

    def _play_mood(self, name: str) -> None:
        """Sound and ring, plus the recorded move of the same name when Chromapi can move."""
        duration_s = 0.0  # [s]
        if name in self._moves.list_moves() and self._emote_refusal() is None:
            gesture = self._moves.get(name, self._body)
            self._emote, self._leaning = gesture, False
            self.robot.play_move(gesture)
            duration_s = gesture.duration
        mood = name if name in led.MOODS_BY_NAME else self._moves.mood(name)
        self.ring.play_mood(mood if mood in led.MOODS_BY_NAME else DATASET_MOOD, duration_s)

    def _emote_refusal(self) -> Optional[str]:
        """Why Chromapi cannot play an emote now; None if it can."""
        refusal = None
        if not self.awake:
            refusal = "wake Chromapi up first"
        elif self.mode != "turn":
            refusal = "switch back to Turn mode"
        elif self._emote is not None:
            refusal = "an emote is already playing"
        elif self.robot.is_walking:
            refusal = "wait for Chromapi to stand still"
        else:
            tilt_deg = math.degrees(tilt(self.robot.get_imu_orientation()))
            if tilt_deg > EMOTE_MAX_TILT_DEG:
                refusal = f"Chromapi is not level ({tilt_deg:.0f}°)"
        return refusal

    def _start_emote(self, name: str) -> None:
        refusal = self._emote_refusal()
        if refusal:
            self.status = f"{name.capitalize()}: {refusal}"
            return
        if name == "greet":
            leg, self._next_greeting_leg = self._next_greeting_leg, "tr" if self._next_greeting_leg == "tl" else "tl"
            self._emote = self._moves.get("greeting", self._body, leg)
            self.robot.play_sound(GREETING_SOUND)
        else:
            leg = {"kick_left": "tl", "kick_right": "tr"}.get(name, self._next_kick_leg)
            self._next_kick_leg = "tl" if leg == "tr" else "tr"
            self._emote = self._moves.get("kick", self._body, leg)
        self._leaning = False
        self.robot.play_move(self._emote)
        self.status = name.replace("_", " ").capitalize()

    def _lean(self, x_in: float, y_in: float, roll_in: float, pitch_in: float, height: float) -> None:
        """Pose the chassis, feet planted, from sticks in [-1, 1]."""
        self._lean_target = (x_in, y_in, roll_in, pitch_in, height)
        if not self._leaning or self.robot.active_move is not self._body:
            self.robot.play_move(self._body)
            self._leaning, self._lean_height0 = True, self.robot.body_height() - WALK_POSTURE[2]  # where it stands
        k = min(self.speed_scale, 1.0)
        self._body.set_body_pose(
            (x_in * MAX_LEAN_SHIFT_M * k, y_in * MAX_LEAN_SHIFT_M * k, height - self._lean_height0),
            (roll_in * MAX_LEAN_RAD * k, pitch_in * MAX_LEAN_RAD * k),
        )

    def _drive(self) -> None:
        pad = self.pad
        sticks = pad.sticks if pad is not None and pad.active(time.monotonic()) else self.web_input.read()
        if self.mode == "lean":
            # Chassis frame: +X forward, +Y left; roll > 0 right, pitch > 0 nose down
            shift, tilt = _in_circle(sticks["ly"], -sticks["lx"]), _in_circle(sticks["rx"], sticks["ry"])
            target = (*shift, *tilt, self.height)
            # No ramp: BalanceMove's joint speed limit smooths the stick (feet slide ~1 mm in MuJoCo)
            if target != self._lean_target and (self._lean_target is not None or any(target)):
                self._lean(*target)
            return
        vx = sticks["ly"] * NOMINAL_LINEAR_MPS * self.speed_scale
        vy = -sticks["lx"] * NOMINAL_LINEAR_MPS * self.speed_scale  # stick right, walk() positive left
        wz = -sticks["rx"] * MAX_ANGULAR_RAD_S * self.speed_scale
        height = WALK_POSTURE[2] + self.height  # [m]
        move = self.robot.walk_move
        if vx == vy == wz == 0.0 and self.robot.active_move is not move:
            if (move.height_target if move is not None else WALK_POSTURE[2]) == height:
                return
        try:
            self.robot.walk(vx=vx, vy=vy, wz=wz, pattern=self.gait).set_body_height(height)
        except RuntimeError as exc:  # battery too low
            self.status = str(exc)

    def startup_mood(self) -> str:
        """The startup mood: scream, or the battery's mood if already low."""
        level = self.robot.battery.level
        self._battery_rank = _LEVEL_RANK[level]
        self._greeted = True
        return BATTERY_MOODS.get(level, "alert" if level == EMPTY else "scream")

    def _check_battery(self) -> None:
        level = self.robot.battery.level
        if self._greeted and _LEVEL_RANK[level] > self._battery_rank:
            self._battery_rank = _LEVEL_RANK[level]
            self._battery_mood = BATTERY_MOODS.get(level, self._battery_mood)
            if self.pad is not None and level in (LOW, CRITICAL):
                self.pad.rumble(2 if level == LOW else 3)
        if self._battery_mood is not None and self._emote is None:
            self.ring.play_mood(self._battery_mood)
            self._battery_mood = None
        if level != EMPTY:
            self._empty_since = None
            return
        self.awake = False  # the SDK lies Chromapi down
        self.status = "Battery empty: lying down" + (", then powering off" if self.hardware else "")
        if self._empty_since is None:
            self._empty_since = time.monotonic()
        elif self.hardware and time.monotonic() - self._empty_since > EMPTY_SHUTDOWN_S:
            self._shutdown()

    def _shutdown(self, command: str = "poweroff") -> None:
        """Lie down, release the servos, stop chromapid, then ``systemctl <command>`` (poweroff, reboot)."""
        self.shutting_down = True
        self.power = {v: k for k, v in POWER_COMMANDS.items()}[command]
        self.on_shutdown(self.power)
        self.status = {"reboot": "Restarting", "poweroff": "Powering off"}[command]
        if self.awake:
            self._lie_down()
        self.ring.stop()
        self.robot.disconnect(disable_torque=True)
        if self.hardware and subprocess.run(["systemctl", "--no-ask-password", command], check=False).returncode:
            logger.error("Not allowed to %s the Pi: the robot is lying down and limp, use its switch. "
                         "chromapid started as the system service can do it.", command)


def robot_telemetry(teleop: Teleop) -> Dict[str, Any]:
    """The robot's part of what the page shows (the web app adds its own: camera, Wi-Fi, versions...)."""
    robot = teleop.robot
    connected = robot.is_connected
    state = robot.get_state()
    stale = state is None or time.monotonic() - state.timestamp > STATE_STALE_S
    firmware, shipped = getattr(robot.backend, "firmware_version", None), shipped_version()
    data: Dict[str, Any] = {
        "link": "lent" if teleop.lent else "no serial port" if not connected else "STM32 not answering" if stale
        else "ok",
        "simulation": not teleop.hardware,
        "awake": teleop.awake or (teleop.script and robot.torque_on),
        "script": teleop.script,
        "power_command": teleop.power,
        "gait": teleop.gait,
        "mode": teleop.mode,
        "torch": teleop.ring.torch,
        "ring": "rainbow" if led.idle_rainbow() else "#%02x%02x%02x" % led.idle_color(),
        "speed_scale": teleop.speed_scale,
        "speed_max": teleop.max_speed_scale,
        "height_mm": round(teleop.height * 1000),
        "walking": teleop.walking,
        "emote": teleop.emote_running,
        "wheel": teleop.wheel,
        "maintenance": teleop.maintenance,
        "status": teleop.status,
        "versions": {"sdk": sdk_version(), "firmware": firmware, "firmware_shipped": shipped,
                     "firmware_update": teleop.hardware and connected and not stale and update_available(firmware, shipped)},
        "battery": {"percent": robot.battery.percent, "level": robot.battery.level},
        "gamepad": {"battery": teleop.pad.battery and teleop.pad.battery[0], "tilt_lean": teleop.pad.tilt_lean}
        if teleop.pad is not None and teleop.pad.connected else None,
    }
    if state is not None and not stale:
        data.update(
            voltage=state.voltage_v or None,
            current=state.current_a,
            power=state.power_w,
            tilt_deg=math.degrees(tilt(state.imu_quat_wxyz)),
            contacts={leg: bool(on) for leg, on in state.foot_contacts.items()},
            servos={
                "missing": state.missing_servos,
                "max_temp": max(state.joint_temperatures.values(), default=None),
            },
        )
    return data
