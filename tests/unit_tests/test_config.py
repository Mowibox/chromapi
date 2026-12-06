# SPDX-License-Identifier: Apache-2.0
"""Package defaults + per-robot calibration file."""

import yaml

from chromapi.chromapi import DEFAULT_CONFIG_PATH, load_config, save_calibration


def test_calibration_overrides_only_what_was_measured(tmp_path):
    calib = tmp_path / "chromapi" / "calibration.yaml"
    defaults_before = DEFAULT_CONFIG_PATH.read_text()

    assert load_config(calibration_path=calib)["servos"]["zero_offset_steps"]["tl_2"] == 0  # no file yet

    save_calibration({"servos": {"zero_offset_steps": {"tl_2": 17}}}, calib)
    save_calibration({"imu": {"mount_offset_wxyz": [0.9, 0.1, 0.0, 0.0]}}, calib)
    save_calibration({"servos": {"zero_offset_steps": {"br_3": -4}}}, calib)

    config = load_config(calibration_path=calib)
    offsets = config["servos"]["zero_offset_steps"]
    assert (offsets["tl_2"], offsets["br_3"], offsets["tl_1"]) == (17, -4, 0)
    assert config["imu"]["mount_offset_wxyz"] == [0.9, 0.1, 0.0, 0.0]
    assert config["servos"]["id_map"]["tl_1"] == 1  # untouched defaults still come through

    assert yaml.safe_load(calib.read_text()) == {  # the file holds the measurements and nothing else
        "servos": {"zero_offset_steps": {"tl_2": 17, "br_3": -4}},
        "imu": {"mount_offset_wxyz": [0.9, 0.1, 0.0, 0.0]},
    }
    assert DEFAULT_CONFIG_PATH.read_text() == defaults_before
    assert not list(calib.parent.glob("*.tmp"))


def test_tibia_folds_with_the_femur_direction(monkeypatch):
    """Raw servo direction x config sign = femur direction; lowering femur -> tibia folded down."""
    from chromapi.utils import calibrate_servo_centers as cal

    moves = []
    monkeypatch.setattr(cal, "_move_to_pose", lambda bridge, servos, pose: moves.append(pose))
    servos = {"sign": {"tl_2": -1, "tr_2": 1}}
    for femur, raw_direction, expected in [
        ("tl_2", -1, cal.TIBIA_FEMUR_UP_RAD),  # sign -1: raw steps down = femur angle up
        ("tl_2", +1, cal.TIBIA_FEMUR_DOWN_RAD),
        ("tr_2", -1, cal.TIBIA_FEMUR_DOWN_RAD),
    ]:
        cal._tibia_follows_femur(None, servos, femur)(raw_direction)
        assert moves[-1] == {femur[:-1] + "3": expected}


def test_a_femur_clearance_leaves_its_tibia_to_the_sweep():
    """The tibia folds once, for the first half-sweep's side: no up-then-down on the left legs (sign -1)."""
    from chromapi.kinematics import kromatics as K
    from chromapi.utils import calibrate_servo_centers as cal

    for femur in ("tl_2", "tr_2", "bl_2", "br_2"):
        pose = cal.clearance_pose(femur)
        assert pose[femur] == 0.0 and pose[femur[:-1] + "3"] == K.REST_POSE[femur[:-1] + "3"]
    assert cal.clearance_pose("tl_3")["tl_3"] == 0.0


def test_a_rising_femur_waits_for_its_tibia():
    """Robot on its back: a femur rising toward the table moves after its tibia, a lowering one before it."""
    from chromapi.utils import calibrate_servo_centers as cal

    pose = {"tl_1": 0.0, "tl_2": 1.4, "tl_3": -1.7, "tr_1": 0.0, "tr_2": -0.5, "tr_3": 0.0}
    order = cal._move_order(pose, {"tl_2": -0.5, "tr_2": 1.4})
    assert order.index("tl_3") < order.index("tl_2")
    assert order.index("tr_2") < order.index("tr_3")


def test_a_sweep_approaches_the_stop_finely(monkeypatch):
    """Big increments far from the stop, then the first spike backs off: the stop is found to one fine step."""
    from chromapi.utils import calibrate_servo_centers as cal

    monkeypatch.setattr(cal.time, "sleep", lambda s: None)
    stop, goals = 2600, []

    class Servo:
        def write_servo_register(self, servo_id, reg, size, value):
            goals.append(value)

        def read_servo_register(self, servo_id, reg, size):
            if reg == cal.REG_PRESENT_LOAD:
                return 900 if goals[-1] > stop else 50
            return min(goals[-1], stop)

    found = cal._sweep_to_limit(Servo(), 1, 2048, +1, baseline=50, margin=200, step=12, verbose=False)
    assert stop - 12 < found <= stop
    assert len(goals) < (stop - 2048) // 12  # far fewer moves than a fine sweep all the way
