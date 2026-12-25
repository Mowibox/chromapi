# SPDX-License-Identifier: Apache-2.0
"""chromapid and its scripts: the real Chromapi (control loop included) on a fake robot, served on a free local port."""

import socket
import threading
import time
from pathlib import Path

import numpy as np

import pytest
from test_chromapi import FakeBackend

from chromapi import chromapid
from chromapi import client as client_module
from chromapi.chromapi import Chromapi, MotorCommand, Move
from chromapi.client import RemoteChromapi
from chromapi.kinematics import kromatics as K


@pytest.fixture
def served(tmp_path):
    """A connected Chromapi on a fake robot, served by chromapid on a free port of this computer."""
    robot = Chromapi(backend="hardware")
    robot.backend = FakeBackend({j: 0.3 for j in K.JOINT_NAMES})
    robot.rest_duration_s = robot.wake_up_duration_s = 0.1  # [s] the page's Rest: no real crouch to wait for
    assert robot.connect()
    daemon = chromapid.Chromapid(robot, ("localhost", 0))
    threading.Thread(target=daemon.serve_forever, daemon=True).start()
    yield daemon
    daemon.close()
    robot.disconnect()


def _script(daemon):
    script = RemoteChromapi(address=daemon.address)
    assert script.connect()
    return script


def _free_port():
    with socket.socket() as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


def _until(condition, timeout_s=2.0):
    deadline = time.monotonic() + timeout_s
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def test_a_script_reads_and_commands_chromapi_through_chromapid(served):
    """Chromapi's methods, run by chromapid; nothing outside the lists reaches the robot."""
    script = _script(served)
    assert script.get_state().joint_positions["tl_1"] == 0.3
    assert script.loop_hz == served.robot.loop_hz and script.torque_on is False
    script.enable_motors()
    assert script.torque_on and served.driver is not None
    assert script.get_current_joint_positions.__doc__ == Chromapi.get_current_joint_positions.__doc__
    with pytest.raises(ValueError, match="not a Chromapi call"):
        script._call("backend")
    with pytest.raises(ValueError, match="not a Chromapi call"):
        script._call("disconnect")
    script.disconnect()


def test_one_driver_at_a_time_and_it_stops_where_it_stands_when_it_leaves(served):
    """A second script may read, not command; the first one leaving stops the move but keeps the torque."""
    first, second = _script(served), _script(served)
    first.enable_motors()
    first.set_joint_targets({"tl_1": 0.5}, duration=5.0)  # a move in progress in chromapid
    assert served.robot.active_move is not None
    assert second.get_state() is not None
    with pytest.raises(RuntimeError, match="Another script is driving"):
        second.stop_walk()
    first.disconnect()
    _until(lambda: served.driver is None)
    assert served.robot.active_move is None and served.robot.torque_on  # stopped, pose held, not limp
    second.stop_walk()  # the next script drives
    second.disconnect()


def test_the_page_takes_chromapi_back_from_a_script(served):
    """The app's "Rest": the script's next command raises ControlLost."""
    script = _script(served)
    script.enable_motors()
    assert served.take_back()
    with pytest.raises(chromapid.ControlLost):
        script.stop_walk()
    assert script.get_state() is not None  # reading still works
    script.disconnect()


def test_a_move_of_the_script_streams_its_targets(served):
    """A Move written in the script runs there; its targets reach the robot at the loop rate."""

    class RaiseTl1(Move):
        def step(self, state, command: MotorCommand, dt: float) -> None:
            command.target_angles["tl_1"] = min(command.target_angles["tl_1"] + 0.01, 0.6)

    script = _script(served)
    script.play_move(RaiseTl1())
    _until(lambda: served.robot.backend.sent and served.robot.backend.sent["tl_1"] >= 0.6)
    assert isinstance(script.active_move, RaiseTl1)
    script.stop_move()
    assert script.active_move is None
    script.disconnect()


def test_a_pose_replaces_the_move_of_the_script(served):
    """No stop_move needed before rest() or a pose: the move's old targets do not come back after it."""

    class HoldTl1(Move):
        def step(self, state, command: MotorCommand, dt: float) -> None:
            command.target_angles["tl_1"] = 0.6

    script = _script(served)
    script.play_move(HoldTl1())
    _until(lambda: served.robot.get_current_joint_positions()["tl_1"] == 0.6)
    script.set_joint_targets({"tl_1": 0.1}, duration=0.1, wait=True)
    assert script.active_move is None
    time.sleep(0.1)  # several ticks
    assert served.robot.get_current_joint_positions()["tl_1"] == pytest.approx(0.1)
    script.disconnect()


def test_the_serial_port_is_handed_to_a_tool_only_lying_down(served, monkeypatch):
    """Maintenance tools: refused while standing; then the port is free until the last tool is done."""
    monkeypatch.setattr(client_module, "LOCAL", served.address)
    served.robot.enable_motors()
    with pytest.raises(SystemExit, match="lay it down first"):
        with client_module.port_handover():
            pass
    served.robot.disable_motors()
    with client_module.port_handover():
        assert not served.robot.is_connected and served.port_handed_over
        with client_module.port_handover():  # a tool run by another tool
            pass
        assert not served.robot.is_connected
        script = _script(served)
        with pytest.raises(RuntimeError, match="uses Chromapi's serial port"):
            script.enable_motors()
        script.disconnect()
    assert served.robot.is_connected and not served.port_handed_over


def test_chromapi_without_a_backend_is_the_running_chromapid(monkeypatch):
    """Chromapi() drives chromapid's robot; with a backend, the robot itself; none running: what to start."""
    assert isinstance(Chromapi(), RemoteChromapi)
    assert Chromapi(sim=True).sim and Chromapi(backend="sim-server").sim
    assert Chromapi(host="chromapi-1a2b.local").host == "chromapi-1a2b.local"
    assert type(Chromapi(backend="hardware")) is Chromapi
    monkeypatch.setattr(client_module, "LOCAL", ("localhost", _free_port()))
    monkeypatch.setattr(client_module, "ROBOT_HOST", "chromapi.invalid")  # no robot on the network either
    with pytest.raises(RuntimeError, match="chromapi sim"):
        RemoteChromapi().connect()


def test_a_second_chromapid_is_refused(served):
    """One chromapid per port: a live one is never replaced."""
    with pytest.raises(OSError):
        chromapid.Chromapid(served.robot, served.address)


def test_the_page_waits_while_a_script_drives_and_its_rest_takes_chromapi_back(served):
    """The web app's Teleop in chromapid: a script drives, the page's Wake up waits, its Rest lays Chromapi down."""
    from chromapi.teleop import SCRIPT_STATUS, Teleop, WebInput

    teleop = Teleop(served.robot, WebInput(), hardware=False)
    served.app, teleop.take_back = teleop, served.take_back
    script, page = _script(served), _script(served)
    script.enable_motors()
    _until(lambda: teleop.script)
    page._call("app.request", "wake")
    teleop.tick()
    assert teleop.status == SCRIPT_STATUS and not teleop.awake
    telemetry = page._call("app.telemetry")
    assert telemetry["script"] and telemetry["awake"]  # held up by the script
    with pytest.raises(ValueError, match="not a web app call"):
        page._call("app.tick")
    page._call("app.request", "rest")
    teleop.tick()
    assert not teleop.script and not teleop.awake and not served.robot.torque_on  # lying down, released
    with pytest.raises(chromapid.ControlLost):
        script.stop_walk()
    script.disconnect()
    page.disconnect()


def test_a_script_ending_standing_leaves_chromapi_standing_for_the_page(served):
    """The page takes over from where the script left Chromapi: standing, its Rest available."""
    from chromapi.teleop import Teleop, WebInput

    teleop = Teleop(served.robot, WebInput(), hardware=False)
    served.app = teleop
    script = _script(served)
    script.enable_motors()
    _until(lambda: teleop.script)
    script.disconnect()
    _until(lambda: not teleop.script)
    assert teleop.awake and "is standing" in teleop.status


def test_the_port_comes_back_with_one_connect_whatever_the_main_loop_does(served, monkeypatch):
    """run()'s retries never race the tool's handback (seen on the robot: a second open hit the port's lock)."""
    monkeypatch.setattr(chromapid, "RECONNECT_S", 0.0)
    monkeypatch.setattr(client_module, "LOCAL", served.address)
    backend, opened = served.robot.backend, []

    def slow_connect():
        opened.append(time.monotonic())
        time.sleep(0.2)  # opening the port, reading the servos
        return True

    backend.connect = slow_connect
    stop = threading.Event()
    loop = threading.Thread(target=chromapid.run, args=(served, lambda: not stop.is_set()), daemon=True)
    loop.start()
    with client_module.port_handover():
        time.sleep(0.1)  # the loop sees the robot disconnected: the port is lent, it must wait
    _until(lambda: served.robot.is_connected)
    time.sleep(0.3)
    stop.set()
    loop.join(timeout=2.0)
    assert len(opened) == 1


def test_the_wire_carries_data_only():
    """JSON with a closed list of types: Chromapi's values go through, nothing else is built (no code runs)."""
    from chromapi.chromapi import AUDIO_DIR, RobotState
    from chromapi.locomotion.gait import GaitParams

    state = RobotState(joint_positions={"tl_1": 0.3}, imu_quat_wxyz=(1.0, 0.0, 0.0, 0.0), battery_percent=None)
    sent = {"state": state, "feet": np.array([0.1, 0.0, -0.12]), "gait": GaitParams(), "sound": AUDIO_DIR / "squeak.wav",
            "mine": Path("/home/someone/song.wav"), "n": np.float64(2.5)}
    got = chromapid.decode(chromapid.encode(sent))
    assert got["state"] == state and isinstance(got["state"].imu_quat_wxyz, tuple)
    assert np.allclose(got["feet"], sent["feet"]) and got["gait"] == GaitParams() and got["n"] == 2.5
    assert got["sound"] == (AUDIO_DIR / "squeak.wav").resolve() and got["mine"] == "/home/someone/song.wav"
    with pytest.raises(TypeError):
        chromapid.decode({"__class__": "Popen", "fields": {"args": ["rm", "-rf", "/"]}})
    with pytest.raises(TypeError):
        chromapid.encode(object())


def test_a_program_of_the_robot_borrows_the_port_when_it_opens_it(served, monkeypatch):
    """BridgeClient (Chromapi(backend="hardware"), the tools, your scripts): lent lying down, back when closed."""
    from chromapi.hardware.motherboard_bridge import BridgeClient
    from chromapi.teleop import LENT_STATUS, Teleop, WebInput

    class Port:
        is_open = True

        def reset_input_buffer(self):
            pass

        def close(self):
            self.is_open = False

    monkeypatch.setattr(client_module, "LOCAL", served.address)
    monkeypatch.setattr("serial.Serial", lambda *args, **kwargs: Port())
    teleop = Teleop(served.robot, WebInput(), hardware=False)
    served.app = teleop
    served.robot.enable_motors()
    with pytest.raises(RuntimeError, match="lay it down first"):
        BridgeClient(port="/dev/dummy").connect()
    served.robot.disable_motors()
    program = BridgeClient(port="/dev/dummy")
    assert program.connect()
    assert served.port_handed_over and not served.robot.is_connected and teleop.status == LENT_STATUS
    program.close()
    _until(lambda: served.robot.is_connected and not served.port_handed_over)
    assert not teleop.lent


def test_a_program_killed_with_the_port_gives_it_back(served):
    """chromapid sees the connection close: the port comes back without the program's give-back."""
    conn = client_module._open(served.address)
    client_module._request(conn, "release_port")
    assert served.port_handed_over
    conn.close()  # killed: no reacquire_port
    _until(lambda: served.robot.is_connected and not served.port_handed_over)
