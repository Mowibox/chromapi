# SPDX-License-Identifier: Apache-2.0
"""chromapid, the Chromapi daemon: the one process that owns the robot (or its simulation) and its control loop.

The web app, the gamepad and scripts (``with Chromapi() as robot:``, on the robot or a PC of its network) send it
JSON calls on TCP port 7447. One script drives at a time and the page's "Rest" takes it back; a script that leaves
stops Chromapi where it stands. The robot's other programs borrow its serial port, Chromapi lying down.

Usage::

    chromapid                   # the robot (service chromapid@<user>)
    chromapid --sim             # the simulation (also: chromapi sim)
    chromapid --sim --headless  # without a window
"""

import argparse
import dataclasses
import json
import logging
import signal
import socket
import threading
import time
from collections import Counter
from multiprocessing.connection import Connection, Listener
from pathlib import Path, PurePath
from typing import Any, Callable, Dict, Optional, Set, Tuple, cast

import numpy as np

from chromapi.chromapi import (
    USER_CALIBRATION_PATH,
    Chromapi,
    HardwareBackend,
    RobotState,
    load_config,
)
from chromapi.hardware import motherboard_bridge
from chromapi.locomotion.gait import GaitParams

logger = logging.getLogger(__name__)

PORT = 7447  #: chromapid's TCP port: the robot's on its network, the simulation's on this computer only
LOCAL: Tuple[str, int] = ("localhost", PORT)  #: the chromapid of this computer (the robot itself, or a simulation)
ROBOT_HOST = "chromapi.local"  #: the robot on the network (its alias, deploy/chromapi-alias.sh; one robot)
Address = Tuple[str, int]
MAX_MESSAGE = 1 << 20  # [bytes] a call or a result

#: What a client may read, call and command. Anything else is refused: a client never reaches the servos directly.
PROPERTIES = frozenset({
    "is_walking", "is_moving", "loop_hz", "torque_on", "sound_volume",
    "wake_up_duration_s", "rest_duration_s", "approach_duration_s",
})
READ = frozenset({
    "get_state", "get_joint_positions", "get_current_joint_positions", "get_imu_orientation", "get_imu_yaw",
    "forward_kinematics", "inverse_kinematics", "body_height", "stand_pose", "approach_pose", "rest_pose",
})
MUTATE = frozenset({
    "wake_up", "rest", "approach", "go_to_pose", "walk", "stop_walk", "walk_distance", "turn", "set_joint_targets",
    "enable_motors", "disable_motors", "set_led_all", "set_led", "set_led_bulk", "play_sound", "stop_move",
})
#: chromapid's own: the serial port lent to a program of the robot, what it serves, and a script's Move streamed
DAEMON = frozenset({"release_port", "reacquire_port", "info", "move_step"})
RECONNECT_S = 5.0  # [s] serial port or STM32 not answering at start-up: tried again this often
TICK_S = 0.02  # [s] the main thread's loop (the app's tick, the reconnections)


class ControlLost(RuntimeError):
    """The web page took Chromapi back (its "Rest"): this script no longer drives it."""


# -- the wire: JSON, a closed list of types ------------------------------------------------------------------

_PACKAGE = Path(__file__).resolve().parent  # the SDK's files (sounds...): sent by name, the robot has its own copy
_CLASSES = {cls.__name__: cls for cls in (RobotState, GaitParams)}
_ERRORS: Dict[str, type] = {cls.__name__: cls for cls in (
    ControlLost, ValueError, RuntimeError, TypeError, KeyError, TimeoutError, FileNotFoundError)}


def encode(value: Any) -> Any:
    """``value`` as JSON data: numbers, text, lists, dicts, plus tuples, numpy arrays, paths and :data:`_CLASSES`."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return {"__array__": value.tolist()}
    if isinstance(value, tuple):
        return {"__tuple__": [encode(v) for v in value]}
    if isinstance(value, list):
        return [encode(v) for v in value]
    if isinstance(value, dict) and all(isinstance(k, str) for k in value):
        return {k: encode(v) for k, v in value.items()}
    if isinstance(value, PurePath):
        try:
            return {"__sdk_file__": Path(value).resolve().relative_to(_PACKAGE).as_posix()}
        except ValueError:
            return str(value)  # a file of this computer
    if dataclasses.is_dataclass(value) and _CLASSES.get(type(value).__name__) is type(value):
        return {"__class__": type(value).__name__,
                "fields": {f.name: encode(getattr(value, f.name)) for f in dataclasses.fields(value)}}
    raise TypeError(f"{type(value).__name__} cannot be sent to or from chromapid")


def decode(data: Any) -> Any:
    """The value :func:`encode` made ``data`` of. Only the listed classes are built: no code runs."""
    if isinstance(data, list):
        return [decode(v) for v in data]
    if not isinstance(data, dict):
        return data
    if "__array__" in data:
        return np.asarray(data["__array__"], dtype=float)
    if "__tuple__" in data:
        return tuple(decode(v) for v in data["__tuple__"])
    if "__sdk_file__" in data:
        return _PACKAGE / data["__sdk_file__"]
    if "__class__" in data:
        cls = _CLASSES.get(data["__class__"])
        if cls is None:
            raise TypeError(f"chromapid does not know the class {data['__class__']!r}")
        return cls(**{k: decode(v) for k, v in data["fields"].items()})
    return {k: decode(v) for k, v in data.items()}


def send(conn: Connection, message: Dict[str, Any]) -> None:
    """One JSON message (already :func:`encode`-d)."""
    conn.send_bytes(json.dumps(message).encode())


def receive(conn: Connection) -> Any:
    """One JSON message; EOFError or OSError once the other side is gone."""
    return json.loads(conn.recv_bytes(MAX_MESSAGE))


def error_from(reply: Dict[str, Any]) -> Exception:
    """The exception a reply carries, as its own class when listed (ControlLost...), else a RuntimeError."""
    kind, message = reply["error"]
    cls = _ERRORS.get(kind)
    return cls(message) if cls is not None else RuntimeError(f"{kind}: {message}")


class Chromapid:
    """Serves one :class:`Chromapi` to its clients, one driver at a time; ``app``: the web app's side (Teleop)."""

    def __init__(self, robot: Chromapi, address: Address, app: Any = None, sim: bool = False) -> None:
        """Listen on ``address`` (OSError if taken: another chromapid runs). ``sim``: no serial port to lend."""
        self.robot, self.app, self.sim = robot, app, sim
        self._listener = Listener(address, family="AF_INET")  # no password: JSON, a closed list of types
        self.address: Address = cast(Address, self._listener.address)
        self._lock = threading.Lock()
        self._next_client = 0
        self.driver: Optional[int] = None  # the client (script) driving; None: the app (page, gamepad)
        self._revoked: Set[int] = set()  # scripts the app took control back from
        self._port_holds = 0  # programs the serial port is lent to (the web app's maintenance included)
        self._holds_by: Counter[int] = Counter()  # ... by client: given back if the program dies holding it
        self._port_lock = threading.Lock()  # one connect or disconnect at a time: tools' handover, run()'s retries
        self._closed = False

    # -- calls ------------------------------------------------------------------------------

    def call(self, client: int, name: str, args: Tuple[Any, ...] = (), kwargs: Optional[Dict[str, Any]] = None) -> Any:
        """``name(*args, **kwargs)`` for ``client``; raises what the client should get."""
        kwargs = kwargs or {}
        if name in PROPERTIES:
            return getattr(self.robot, name)
        if name in READ:
            return getattr(self.robot, name)(*args, **kwargs)
        if name in MUTATE:
            self._take(client)
            result = getattr(self.robot, name)(*args, **kwargs)
            return None if name == "walk" else result  # its WalkMove lives here
        if name == "move_step":  # a script's Move: its targets, and the state for its next tick, in one round trip
            self._take(client)
            self.robot.set_joint_targets(*args)
            return self.robot.get_state()
        if name == "release_port":
            self.release_port()
            self._holds_by[client] += 1
            return None
        if name == "reacquire_port":
            if self._holds_by[client] == 0:
                return self.robot.is_connected
            self._holds_by[client] -= 1
            return self.reacquire_port()
        if name in DAEMON:
            return getattr(self, name)(*args, **kwargs)
        if self.app is not None and name.startswith("app."):
            return self.app.call(name[4:], args, kwargs)
        raise ValueError(f"not a Chromapi call: {name!r}")

    def info(self) -> Dict[str, Any]:
        """What this chromapid serves."""
        return {"simulation": self.sim, "connected": self.robot.is_connected,
                "driver": self.driver is not None, "port_handed_over": self._port_holds > 0, "host": socket.gethostname()}

    def _take(self, client: int) -> None:
        with self._lock:
            if client in self._revoked:
                raise ControlLost("The web page took Chromapi back: this script no longer drives it")
            if self._port_holds:
                raise RuntimeError("A program of the robot uses Chromapi's serial port: wait for it to finish")
            if self.driver == client:
                return
            if self.driver is not None:
                raise RuntimeError("Another script is driving Chromapi: stop it first")
            self.driver = client
        logger.info("A script drives Chromapi")
        if self.app is not None:
            self.app.script_driving(True)

    def take_back(self) -> bool:
        """The page (its "Rest") takes control back from the driving script: True if there was one."""
        with self._lock:
            if self.driver is None:
                return False
            self._revoked.add(self.driver)
            self.driver = None
        logger.info("Control taken back from the script")
        self._stop_where_it_stands()
        return True

    def _release(self, client: int) -> None:
        """``client`` left: the serial port it borrowed given back; if it was driving, Chromapi stops where it stands."""
        for _ in range(self._holds_by.pop(client, 0)):  # a program killed before giving it back
            self.reacquire_port()
        with self._lock:
            self._revoked.discard(client)
            if self.driver != client:
                return
            self.driver = None
        logger.info("The script left: Chromapi stops where it stands")
        self._stop_where_it_stands()
        if self.app is not None:
            self.app.script_driving(False)

    def _stop_where_it_stands(self) -> None:
        if self.robot.is_connected:
            self.robot.stop_walk()
            self.robot.stop_move()  # targets held: a standing robot stays standing

    # -- the serial port, lent to the robot's other programs (chromapi tools, BridgeClient) --------------------

    def release_port(self) -> None:
        """Lend the serial port to a program of the robot, Chromapi lying down (several programs: counted)."""
        with self._port_lock, self._lock:
            first = self._port_holds == 0
            if first:
                if self.robot.torque_on:
                    raise RuntimeError("Chromapi is standing: lay it down first (web page or gamepad)")
                if self.robot.is_connected:
                    self.robot.disconnect()
            self._port_holds += 1
        logger.info("Serial port lent to a program of the robot")
        if first and self.app is not None:
            self.app.port_lent(True)

    def reacquire_port(self) -> bool:
        """The program is done: take the port back (once the last one is), with the calibration it may have written."""
        with self._port_lock:
            if self._port_holds > 1:
                self._port_holds -= 1
                return True
            if isinstance(self.robot.backend, HardwareBackend):
                self.robot.config = load_config()
                self.robot.backend.apply_calibration(self.robot.config)
            connected = self.robot.connect()
            self._port_holds = 0  # only now: until connected, run() must not open the port too
        logger.info("Serial port taken back" if connected else "Serial port not taken back: retrying")
        if self.app is not None:
            self.app.port_lent(False)
        return connected

    def reconnect(self) -> bool:
        """run()'s retry: connect the robot, unless it is already or a program of the robot has the port."""
        with self._port_lock:
            return self.robot.is_connected or self.port_handed_over or self.robot.connect()

    @property
    def port_handed_over(self) -> bool:
        """A program of the robot has the serial port."""
        return self._port_holds > 0

    # -- serving ------------------------------------------------------------------------------

    def serve_forever(self) -> None:
        """Accept the clients, each in its own thread, until :meth:`close`."""
        while not self._closed:
            try:
                conn = self._listener.accept()
            except Exception as exc:  # a connection dropped as it opened, or closed
                if self._closed:
                    return
                logger.warning("Connection refused: %s", exc)
                continue
            threading.Thread(target=self._serve, args=(conn,), name="chromapid-client", daemon=True).start()

    def _serve(self, conn: Connection) -> None:
        with self._lock:
            client, self._next_client = self._next_client, self._next_client + 1
        try:
            with conn:
                while True:
                    request = receive(conn)
                    try:
                        name = request["call"]
                        result = self.call(client, name, tuple(decode(request.get("args", []))),
                                           decode(request.get("kwargs", {})))
                        reply: Dict[str, Any] = {"result": encode(result)}
                    except Exception as exc:  # raised in the client; chromapid goes on
                        reply = {"error": [type(exc).__name__, str(exc)]}
                    send(conn, reply)
        except (EOFError, OSError):
            pass
        except Exception as exc:  # not JSON, or not a call
            logger.warning("Client dropped: %s", exc)
        finally:
            self._release(client)

    def close(self) -> None:
        """Stop accepting clients."""
        self._closed = True
        try:
            self._listener.close()
        except OSError:
            pass


def run(daemon: Chromapid, keep_going: Callable[[], bool], tick: Callable[[], None] = lambda: None) -> None:
    """The main loop: serve, connect the robot (again after a failure), run ``tick``, until ``keep_going`` fails.

    The robot is connected first, so that the first scripts find it.
    """
    robot = daemon.robot
    if not robot.is_connected and not robot.connect():
        logger.error("Cannot reach the robot: retrying every %.0f s", RECONNECT_S)
    threading.Thread(target=daemon.serve_forever, name="chromapid-server", daemon=True).start()
    next_try = time.monotonic() + RECONNECT_S
    while keep_going():
        now = time.monotonic()
        if not robot.is_connected and not daemon.port_handed_over and now >= next_try:
            next_try = now + RECONNECT_S
            if not daemon.reconnect():
                logger.error("Cannot reach the robot: retrying every %.0f s", RECONNECT_S)
        tick()
        time.sleep(TICK_S)


def main() -> int:
    """Serve the robot (or the simulation) until Ctrl-C, systemd's SIGINT, the page's power button or the sim closed."""
    parser = argparse.ArgumentParser(prog="chromapid", description=__doc__.splitlines()[0])
    parser.add_argument("--sim", action="store_true", help="the MuJoCo simulation instead of the robot")
    parser.add_argument("--headless", action="store_true", help="with --sim: no window (Ctrl+C to stop)")
    parser.add_argument("--follow", action="store_true", help="with --sim: the camera follows the robot")
    parser.add_argument("--serial-port", default="/dev/ttyAMA0", help="the robot's STM32 bridge")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from chromapi.teleop import (  # the page's and the gamepad's side
        GamepadControl,
        Teleop,
        WebInput,
    )

    if args.sim:
        robot = Chromapi(backend="mujoco", launch_viewer=not args.headless, follow_robot=args.follow)
    else:
        motherboard_bridge.OWNS_PORT = True  # the port's owner: it does not borrow it from itself
        robot = Chromapi(backend="hardware", port=args.serial_port)
    teleop = Teleop(robot, WebInput(), hardware=not args.sim, pad=GamepadControl(),
                    calibration_path=USER_CALIBRATION_PATH)
    address: Address = LOCAL if args.sim else ("0.0.0.0", PORT)  # the robot: its network too
    try:
        daemon = Chromapid(robot, address, app=teleop, sim=args.sim)
    except OSError as exc:
        print(f"[!] Cannot listen on {address} ({exc}): is chromapid already running?")
        return 1
    teleop.take_back = daemon.take_back
    teleop.hand_port_over, teleop.take_port_back = daemon.release_port, daemon.reacquire_port
    greeted = False

    def tick() -> None:
        nonlocal greeted
        if not robot.is_connected:  # not reached yet, or lent to a program of the robot
            return
        if not greeted and robot.get_state() is not None:
            if not teleop.script:  # once the port is open (no frame to a closed port), unless a script has the ring
                teleop.ring.start()
            teleop.resume_if_held()
            if teleop.hardware:  # threaded: the first sound loads PortAudio
                threading.Thread(target=teleop.ring.play_mood, args=(teleop.startup_mood(),), name="chromapid-greeting",
                                 daemon=True).start()
            greeted = True
        teleop.tick()

    where = "the simulation, on this computer" if args.sim else "the robot, on its network"
    logger.info("chromapid serves %s (port %d): scripts use `with Chromapi() as robot:`", where, PORT)
    signal.signal(signal.SIGTERM, _interrupt)  # `kill` too: Chromapi lies down before chromapid ends
    try:
        run(daemon, keep_going=lambda: not teleop.shutting_down and robot.backend.is_alive(), tick=tick)
    except KeyboardInterrupt:
        pass
    finally:
        daemon.close()
        if teleop.pad is not None:
            teleop.pad.close()
        teleop.cancel_maintenance()
        if not teleop.shutting_down and robot.is_connected:  # during maintenance, the port is the tool's
            if teleop.awake or robot.torque_on:
                teleop._lie_down()
            teleop.ring.stop()
            robot.disconnect(disable_torque=True)
    return 0


def _interrupt(signum: int, frame: Any) -> None:
    raise KeyboardInterrupt


def sim_main() -> int:
    """``chromapi sim``: ``chromapid --sim``."""
    import sys

    sys.argv.insert(1, "--sim")
    return main()


if __name__ == "__main__":
    raise SystemExit(main())
