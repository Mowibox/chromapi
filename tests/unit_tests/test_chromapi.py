# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Chromapi's control loop targets, on a fake backend (no serial port)."""

import sys
import threading
import time

from chromapi.chromapi import Chromapi, RobotState
from chromapi.kinematics import kromatics as K
from chromapi.media.audio import MicStream, PersistentAudioOutput, find_output_device, play_wav


class FakeBackend:
    """Limp legs at ``positions``; ``hide`` joints are missing from the first ``hide_reads`` snapshots."""

    def __init__(self, positions, hide=(), hide_reads=0):
        """Nothing sent yet."""
        self.positions, self.hide, self.hide_reads = dict(positions), set(hide), hide_reads
        self.reads, self.sent, self.torque_on_with = 0, None, None
        self.lock = threading.Lock()

    def connect(self):
        return True

    def close(self):
        pass

    def is_alive(self):
        return True

    def read_state(self):
        with self.lock:
            self.reads += 1
            hidden = self.hide if self.reads <= self.hide_reads else set()
            return RobotState(joint_positions={j: q for j, q in self.positions.items() if j not in hidden},
                              voltage_v=7.4, timestamp=time.monotonic())

    def send_joint_targets(self, q):
        with self.lock:
            self.sent = dict(q)
        return True

    def set_led_all(self, r, g, b):
        pass

    def set_led(self, index, r, g, b):
        pass

    def set_led_bulk(self, colors):
        pass

    def set_torque_enabled(self, enabled, joints=None):
        if enabled:
            time.sleep(0.05)  # a few loop ticks: what reaches the servos when the torque comes on
            with self.lock:
                self.torque_on_with = dict(self.sent)


def _robot(backend):
    robot = Chromapi(backend="hardware")
    robot.backend = backend
    return robot


def test_connect_waits_for_a_servo_missing_from_the_first_snapshot():
    """A reply lost at start-up must not leave its joint at ZERO_POSE (a full-speed jump at the first torque)."""
    lying = {j: 0.3 for j in K.JOINT_NAMES}
    robot = _robot(FakeBackend(lying, hide={"tl_2"}, hide_reads=3))
    assert robot.connect()
    try:
        assert robot.get_current_joint_positions()["tl_2"] == 0.3
    finally:
        robot.disconnect()


def test_torque_comes_on_where_the_legs_are_now():
    """Limp legs moved since connect: the servos get their measured angles, not the stale targets, at torque-on."""
    backend = FakeBackend({j: 0.3 for j in K.JOINT_NAMES})
    robot = _robot(backend)
    assert robot.connect()
    try:
        with backend.lock:
            backend.positions["br_3"] = -0.9  # moved by hand, or fallen under its weight
        time.sleep(0.05)
        robot.enable_motors()
        assert backend.torque_on_with["br_3"] == -0.9 and backend.torque_on_with["tl_1"] == 0.3
    finally:
        robot.disconnect()


def test_no_target_reaches_limp_servos():
    """An STS3215 switches its torque back on when it gets a target: lying limp (or held at start-up), none is sent."""
    class Bridge:
        def __init__(self):
            self.sent = []

        def set_positions(self, raw):
            self.sent.append("targets")
            return True

        def set_torque(self, enabled, ids):
            self.sent.append(("torque", enabled))
            return True

    backend = Chromapi(backend="hardware").backend
    backend._bridge = bridge = Bridge()
    pose = {j: 0.0 for j in K.JOINT_NAMES}
    backend.send_joint_targets(pose)  # start-up: never sent before the torque is asked
    backend.set_torque_enabled(True)
    backend.send_joint_targets(pose)
    backend.set_torque_enabled(False)
    backend.send_joint_targets(pose)
    assert bridge.sent == [("torque", True), "targets", ("torque", False)]


def test_connect_without_a_sound_server(tmp_path, monkeypatch):
    """PortAudio failing as soon as sounddevice is imported (Ubuntu 26.04 without PulseAudio): no sound, no crash."""
    (tmp_path / "sounddevice.py").write_text("raise Exception('PulseAudio_Initialize: Can\\'t connect to server')\n")
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.delitem(sys.modules, "sounddevice", raising=False)
    robot = _robot(FakeBackend({j: 0.3 for j in K.JOINT_NAMES}))
    assert robot.connect()
    robot.disconnect()
    assert play_wav("any.wav") is False and find_output_device("any") is None
    assert PersistentAudioOutput().start() is False and MicStream(lambda chunk: None).start() is False
