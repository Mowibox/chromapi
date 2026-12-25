# SPDX-License-Identifier: Apache-2.0
"""Chromapi from a script: the robot of a running chromapid (:mod:`chromapi.chromapid`).

``Chromapi()`` drives this computer's chromapid if one runs (the robot, or ``chromapi sim``), else the robot on the
network; ``Chromapi(host=...)`` names one, ``Chromapi(sim=True)`` starts the simulation if needed::

    with Chromapi() as robot:
        robot.wake_up(wait=True)
"""

import logging
import os
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from multiprocessing.connection import Connection
from typing import Any, Callable, Iterator, List, Optional

from chromapi.chromapi import DEFAULT_URDF_PATH, Chromapi, MotorCommand, Move
from chromapi.chromapid import (
    LOCAL,
    MUTATE,
    PORT,
    PROPERTIES,
    READ,
    ROBOT_HOST,
    Address,
    decode,
    encode,
    error_from,
    receive,
    send,
)
from chromapi.kinematics.kromatics import ZERO_POSE, Kromatics

logger = logging.getLogger(__name__)

SIM_START_S = 30.0  # [s] for a simulation started by Chromapi(sim=True) to answer (MuJoCo loads its scene)
CONNECT_S = 3.0  # [s] for a chromapid to accept the connection (a robot on the network)
NOT_RUNNING = ("No Chromapi to drive: none on this computer (on a PC: chromapi sim, or Chromapi(sim=True)) nor "
               f"{ROBOT_HOST} on the network (switch the robot on, same network; several robots: "
               "Chromapi(host=\"chromapi-xxxx.local\"))")


def _open(address: Address, timeout: float = CONNECT_S) -> Connection:
    """A connection to the chromapid at ``address``; OSError if none answers within ``timeout``."""
    sock = socket.create_connection(address, timeout=timeout)
    sock.settimeout(None)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # small calls, no 40 ms wait
    return Connection(sock.detach())


def _request(conn: Connection, name: str, *args: Any, **kwargs: Any) -> Any:
    """``name(*args, **kwargs)`` run by the chromapid of ``conn``; its exception raised here."""
    send(conn, {"call": name, "args": encode(list(args)), "kwargs": encode(kwargs)})
    reply = receive(conn)
    if "error" in reply:
        raise error_from(reply)
    return decode(reply["result"])


#: Calls that move the joints: they replace the script's own move, as they replace the active one in chromapid
_REPLACE_MOVE = frozenset({
    "approach", "go_to_pose", "rest", "set_joint_targets", "turn", "wake_up", "walk", "walk_distance",
})


class RemoteChromapi:
    """The robot (or simulation) of the running chromapid, with :class:`~chromapi.chromapi.Chromapi`'s methods."""

    def __init__(self, sim: bool = False, host: Optional[str] = None, address: Optional[Address] = None) -> None:
        """Nothing is opened before :meth:`connect` (``with`` does it)."""
        self.sim, self.host = sim, host
        self._address = address
        self._conn: Optional[Connection] = None
        self._lock = threading.Lock()  # one call at a time: the script's threads and play_move share the connection
        self._move: Optional[Move] = None
        self._move_stop = threading.Event()
        self._move_thread: Optional[threading.Thread] = None
        self._kinematics: Optional[Kromatics] = None

    # -- connection --------------------------------------------------------------------------

    def _candidates(self) -> List[Address]:
        if self._address is not None:
            return [self._address]
        if self.host is not None:
            return [(self.host, PORT)]
        return [LOCAL] if self.sim else [LOCAL, (ROBOT_HOST, PORT)]

    def connect(self) -> bool:
        """Reach chromapid; ``sim=True``: start the simulation first if none runs. RuntimeError if there is none."""
        for address in self._candidates():
            try:
                self._conn = _open(address)
            except OSError:  # refused, no such host, no answer
                continue
            if address[0] == ROBOT_HOST and self._address is None and self.host is None:  # it may move: say so
                logger.warning("No Chromapi on this computer: driving %s, the robot on the network",
                               self.info().get("host", ROBOT_HOST))
            return True
        if not self.sim:
            raise RuntimeError(NOT_RUNNING if self.host is None and self._address is None else
                               f"No Chromapi answers at {self._candidates()[0][0]}: is it on, on this network?")
        address = LOCAL
        # Its own session: it outlives this script, the next run finds it. No screen (SSH): no window
        headless = sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        logger.info("No simulation running: starting one (chromapid --sim)%s",
                    "" if headless else ", close its window to stop it")
        subprocess.Popen([sys.executable, "-m", "chromapi.chromapid", "--sim", *(["--headless"] if headless else [])],
                         start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.monotonic() + SIM_START_S
        while time.monotonic() < deadline:
            time.sleep(0.5)
            try:
                self._conn = _open(address)
                return True
            except OSError:
                continue
        raise RuntimeError(f"The simulation did not start within {SIM_START_S:.0f} s: try `chromapi sim` to see why")

    def disconnect(self, disable_torque: bool = False) -> None:
        """Leave chromapid: Chromapi stops where it stands (``disable_torque=True``: its servos released too)."""
        self.stop_move(remote=False)
        if self._conn is None:
            return
        if disable_torque:
            try:
                self._call("disable_motors")
            except Exception as exc:
                logger.warning("Could not release the servos: %s", exc)
        with self._lock:
            conn, self._conn = self._conn, None
        if conn is not None:
            conn.close()

    @property
    def is_connected(self) -> bool:
        """This script is connected to chromapid."""
        return self._conn is not None

    def __enter__(self) -> "RemoteChromapi":
        """Connect on entering a ``with`` block."""
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        """Leave chromapid on exiting a ``with`` block - lying Chromapi down first on Ctrl-C or an error."""
        if exc_type is not None and self._conn is not None:
            try:
                self.stop_move()
                self._call("stop_walk", wait=True)
                self._call("rest")
            except BaseException:  # a second Ctrl-C, or control lost: chromapid still stops it where it stands
                logger.warning("Could not lay Chromapi down: it stops where it stands")
        self.disconnect()

    def info(self) -> Any:
        """What chromapid serves: ``simulation``, ``connected`` (to its robot), ``driver`` (a script drives), ``host``."""
        return self._call("info")

    def _call(self, name: str, *args: Any, **kwargs: Any) -> Any:
        """``name(*args, **kwargs)`` run by chromapid; its exception raised here."""
        if name in _REPLACE_MOVE:  # else the move's thread sends its old targets once this call is over
            self.stop_move(remote=False)
        with self._lock:
            if self._conn is None:
                raise RuntimeError("Not connected to Chromapi: use `with Chromapi() as robot:`")
            try:
                return _request(self._conn, name, *args, **kwargs)
            except (EOFError, OSError):
                self._conn = None
                raise RuntimeError("chromapid stopped") from None

    # -- moves of the script ---------------------------------------------------------------

    def play_move(self, move: Move) -> None:
        """Run ``move`` in this script, at the robot's loop rate: its joint targets go to chromapid each tick.

        The previous one (of this script) stops first. :meth:`stop_move` ends it.
        """
        self.stop_move(remote=False)
        self._move, period = move, 1.0 / float(self._call("loop_hz"))
        self._move_stop.clear()
        move.on_start()

        def run() -> None:
            # ponytail: one round trip per tick, jittery over Wi-Fi; push the state from chromapid if 100 Hz matters
            targets = self._call("get_current_joint_positions")
            state = self._call("get_state")
            last = time.monotonic()
            next_tick = last + period
            try:
                while not self._move_stop.is_set():
                    now = time.monotonic()
                    if state is not None:
                        command = MotorCommand(target_angles=dict(targets))
                        move.step(state, command, now - last)
                        targets, last = command.target_angles, now
                        state = self._call("move_step", targets)
                    else:
                        state = self._call("get_state")
                    next_tick = max(next_tick + period, time.monotonic())
                    self._move_stop.wait(max(0.0, next_tick - time.monotonic()))
            except Exception as exc:  # control lost, chromapid stopped, the move's own error
                logger.warning("Move %s stopped: %s", type(move).__name__, exc)
            finally:
                move.on_stop()

        self._move_thread = threading.Thread(target=run, name="chromapi-script-move", daemon=True)
        self._move_thread.start()

    def stop_move(self, remote: bool = True) -> None:
        """Stop this script's move (and chromapid's, the walk's included, unless ``remote=False``)."""
        self._move_stop.set()
        thread, self._move_thread = self._move_thread, None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        self._move = None
        if remote and self._conn is not None:
            self._call("stop_move")

    @property
    def kinematics(self) -> Kromatics:
        """Chromapi's kinematics, here in the script: the IK and FK of a Move of the script (chromapid has its own)."""
        if self._kinematics is None:
            self._kinematics = Kromatics(DEFAULT_URDF_PATH, dt=1.0 / float(self._call("loop_hz")),
                                         initial_pose=dict(ZERO_POSE))
        return self._kinematics

    @property
    def active_move(self) -> Optional[Move]:
        """This script's own move, while it runs (chromapid's moves are not objects of this script)."""
        return self._move


def _remote_method(name: str) -> Callable[..., Any]:
    def method(self: RemoteChromapi, *args: Any, **kwargs: Any) -> Any:
        return self._call(name, *args, **kwargs)

    method.__name__ = method.__qualname__ = name
    method.__doc__ = getattr(Chromapi, name).__doc__
    return method


def _remote_property(name: str) -> property:
    attribute = getattr(Chromapi, name, None)
    return property(lambda self: self._call(name), doc=attribute.__doc__ if isinstance(attribute, property) else None)


for _name in sorted(READ | MUTATE):
    if _name not in RemoteChromapi.__dict__:
        setattr(RemoteChromapi, _name, _remote_method(_name))
for _name in sorted(PROPERTIES):
    if _name not in RemoteChromapi.__dict__:
        setattr(RemoteChromapi, _name, _remote_property(_name))


def borrow_port() -> Optional[Connection]:
    """Borrow the robot's serial port from chromapid (Chromapi lying down, else RuntimeError); None if none runs."""
    try:
        conn = _open(LOCAL, timeout=1.0)
    except OSError:
        return None
    try:
        if _request(conn, "info")["simulation"]:
            conn.close()
            return None
        _request(conn, "release_port")
    except BaseException:
        conn.close()
        raise
    return conn


def give_back_port(conn: Connection) -> None:
    """The program is done with the serial port: chromapid takes it back."""
    try:
        _request(conn, "reacquire_port")
    except (EOFError, OSError, RuntimeError):
        pass  # chromapid stopped meanwhile
    finally:
        conn.close()


@contextmanager
def port_handover() -> Iterator[None]:
    """While a ``chromapi`` tool uses the serial port: borrowed from the robot's chromapid, then given back.

    Nothing to do where none runs. Chromapi must be lying down, otherwise the tool does not start (SystemExit).
    """
    try:
        conn = borrow_port()
    except RuntimeError as exc:
        raise SystemExit(f"[!] {exc}") from None
    try:
        yield
    finally:
        if conn is not None:
            give_back_port(conn)
