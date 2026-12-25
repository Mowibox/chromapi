# SPDX-License-Identifier: Apache-2.0
"""Chromapi class for controlling a Chromapi robot.

High-level SDK entry point: ``Chromapi()`` drives the robot (or simulation) of a running chromapid;
``Chromapi(backend="hardware")`` or ``"mujoco"`` runs it in this process, as chromapid does.

Standing is not the zero configuration
---------------------------------------
Note that for Chromapi q = 0 on every joint means the legs are splayed out flat, roughly level (see
Onshape assembly). It is a valid, structurally stable configuration (the motors are strong), but it is 
not what you want to power on into for locomotion. Because of this:

- :meth:`Chromapi.connect` never commands ``ZERO_POSE`` on its own; it only reads back
  whatever configuration the robot/sim is already in.
- :meth:`Chromapi.wake_up` is the only way to reach :meth:`Chromapi.stand_pose` - always
  through a smooth interpolation, never a jump, regardless of the starting configuration.
- :meth:`Chromapi.rest` returns to a compact, *load-bearing* crouch
  (:data:`chromapi.kinematics.kromatics.REST_POSE`), not to
  :data:`~chromapi.kinematics.kromatics.ZERO_POSE`.
"""

from __future__ import annotations

import importlib.metadata
import inspect
import logging
import os
import signal
import sys
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
    cast,
)

import numpy as np
import numpy.typing as npt
import yaml

from chromapi.estimation.attitude import IDENTITY_QUAT, ImuMount
from chromapi.hardware.battery import CRITICAL, EMPTY, LOW, OK, Battery
from chromapi.hardware.motherboard_bridge import (
    BRIDGE_PROTOCOL_VERSION,
    DEFAULT_BAUDRATE,
    BridgeClient,
)
from chromapi.kinematics import kromatics as K

if TYPE_CHECKING:
    from chromapi.locomotion.gait import GaitParams, WalkMove

logger = logging.getLogger(__name__)

_PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = _PACKAGE_DIR / "config" / "config.yaml"
USER_CALIBRATION_PATH = (
    Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "chromapi" / "calibration.yaml"
)
DEFAULT_URDF_PATH = _PACKAGE_DIR / "model" / "urdf" / "robot.urdf"
DEFAULT_MJCF_PATH = _PACKAGE_DIR / "model" / "mjcf" / "scene.xml"
AUDIO_DIR = _PACKAGE_DIR / "assets" / "audio"
DEFAULT_CHROMAPI_SCREAM_PATH = AUDIO_DIR / "chromapi_scream.wav"
IDLE_LED_RGB = (63, 1, 88)
IK_QUERY_ITERATIONS = 100  # QP iterations of inverse_kinematics(): far targets need more than the walk's
IK_TOLERANCE_M = 0.001  # [m]
WAIT_MARGIN_S = 1.0  # [s] a wait=True call gives up this long after the move should have ended
STOP_WAIT_S = 3.0  # [s]
GIL_SWITCH_INTERVAL_S = 0.001  # [s]
CONTROL_LOOP_RT_PRIORITY = 10

#: STS3215 magnetic-encoder resolution (steps per revolution) and center step, standard
#: Feetech convention (see stm32-sts3215-lib's ``sts3215_regs.h``/memory table).
STS3215_STEPS_PER_REV = 4096  # [step.rev⁻¹]
STS3215_CENTER_STEP = 2048  # [step]
#: While walking, servo replies get lost now and then (~0.1 s): report a servo only after this many control
#: ticks in a row without an answer, which means it is really disconnected.
SERVO_MISSING_CYCLES = 50
#: After a reset (power-on, a flash) the firmware calibrates its IMU, so we wait a little before it answers anything [s].
STM32_BOOT_WAIT_S = 10.0
# At connect, every servo must answer once: a reply lost would leave its target at ZERO_POSE
CONNECT_ALL_SERVOS_WAIT_S = 0.5
_STEPS_PER_RAD = STS3215_STEPS_PER_REV / (2.0 * np.pi)  # [step.rad⁻¹]

def sdk_version() -> str:
    """Installed version of this SDK."""
    try:
        return importlib.metadata.version("chromapi")
    except importlib.metadata.PackageNotFoundError:
        return "unknown (not installed)"

# ========================================================================================
# Chromapi state
# ========================================================================================
@dataclass
class RobotState:
    """A timestamped snapshot of the robot's proprioceptive state."""

    joint_positions: Dict[str, float] = field(default_factory=dict)  # [rad]
    joint_velocities: Dict[str, float] = field(default_factory=dict)  # [rad.s⁻¹]
    joint_loads: Dict[str, float] = field(default_factory=dict)  # [0.1 %] of rated torque (raw STS3215 load)
    joint_currents: Dict[str, float] = field(default_factory=dict)  # [A] motor current magnitude (≥ 0)
    joint_temperatures: Dict[str, float] = field(default_factory=dict)  # [°C]
    missing_servos: List[str] = field(default_factory=list)  # joints whose servo stopped answering
    imu_quat_wxyz: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)  # unit quaternion
    imu_gyro: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # [rad.s⁻¹] bias-corrected
    imu_gyro_raw: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # [rad.s⁻¹] as read by the sensor
    imu_accel: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # [m.s⁻²] specific force: (0, 0, +g) when level
    foot_contacts: Dict[str, bool] = field(default_factory=dict)
    voltage_v: float = 0.0  # [V]
    current_a: float = 0.0  # [A]
    power_w: float = 0.0  # [W]
    battery_percent: Optional[float] = None  # [%] smoothed charge estimate; None until read, and in simulation
    timestamp: float = 0.0  # [s]
    mcu_time_us: int = 0  # [µs] STM32 time of the servo read; 0 in simulation

# ========================================================================================
# Backend abstraction - real hardware vs MuJoCo, behind one interface
# ========================================================================================
class RobotBackend(ABC):
    """What Chromapi needs from a hardware or simulated backend.

    Implemented by the real robot (:class:`HardwareBackend`) and the MuJoCo simulation (:class:`MuJoCoBackend`),
    keeping :class:`Chromapi` itself backend-agnostic.
    """

    @abstractmethod
    def connect(self) -> bool:
        """Open the connection (serial port, or instantiate the sim). Returns success."""

    @abstractmethod
    def close(self) -> None:
        """Release the connection/simulation resources."""

    @abstractmethod
    def send_joint_targets(self, q: Dict[str, float]) -> bool:
        """Send target joint angles [rad], keyed by joint name. Returns success."""

    @abstractmethod
    def read_state(self) -> Optional[RobotState]:
        """Read back the current proprioceptive state, or None on failure/timeout."""

    def set_torque_enabled(
        self, enabled: bool, joints: Optional[Sequence[str]] = None
    ) -> None:
        """Enable/disable actuator torque on the given joints (default: all). No-op if unsupported."""

    def set_led_all(self, r: int, g: int, b: int) -> None:
        """Set every ring LED to one color. No-op if unsupported."""

    def set_led(self, index: int, r: int, g: int, b: int) -> None:
        """Set a single ring LED (0-17). No-op if unsupported."""

    def set_led_bulk(self, colors: Sequence[Tuple[int, int, int]]) -> None:
        """Set all 18 ring LEDs at once from a list of (r, g, b) tuples. No-op if unsupported."""

    def is_alive(self) -> bool:
        """Whether the backend is still usable - False once it can no longer be driven.

        Checked once per :meth:`Chromapi._control_loop` tick; returning False ends the
        control loop (see :class:`MuJoCoBackend`'s override, for the interactive viewer
        window being closed). Always True by default (real hardware has no equivalent
        "closed" state short of :meth:`close`).
        """
        return True


class HardwareBackend(RobotBackend):
    """Real Chromapi hardware, over the STM32 UART bridge (:class:`BridgeClient`)."""

    def __init__(
        self,
        servo_config: Dict[str, Dict[str, Any]],
        port: str = "/dev/ttyAMA0",
        baudrate: int = DEFAULT_BAUDRATE,
        imu_mount: Optional[ImuMount] = None,
    ) -> None:
        """Build the backend from the ``servos:`` section of ``config.yaml``.

        Args:
            servo_config: The ``config["servos"]`` mapping (``id_map``, ``sign``,
                ``zero_offset_steps`` - see ``config/config.yaml``).
            port: Serial device for the RPi4 <-> STM32 UART bridge.
            baudrate: Must match the bridge firmware (2 Mbps).
            imu_mount: IMU board offset, applied to every IMU reading (``config["imu"]``).

        """
        self._imu_mount: ImuMount = imu_mount if imu_mount is not None else ImuMount()
        self._bridge = BridgeClient(port=port, baudrate=baudrate)
        self.firmware_version: Optional[str] = None  # "major.minor.patch", read by connect()
        self._misses: Dict[str, int] = {}  # consecutive bus cycles without an answer, per joint
        self._answered: Set[str] = set()  # joints whose servo answered at least once
        self._missing_since: Dict[str, float] = {}  # [s] joints reported missing, since when
        self._id_map: Dict[str, int] = dict(servo_config["id_map"])
        # Joints torqued by this program: a target switches an STS3215 back on, none is sent while all are off
        self._torque_on: Set[str] = set()
        self._sign: Dict[str, int] = dict(servo_config["sign"])
        self._zero_offset: Dict[str, int] = dict(servo_config["zero_offset_steps"])  # [step]
        self._id_to_joint: Dict[int, str] = {v: k for k, v in self._id_map.items()}
        missing = set(K.JOINT_NAMES) - set(self._id_map)
        if missing:
            raise ValueError(f"servo config is missing joints: {sorted(missing)}")

    def connect(self) -> bool:
        """Open the UART serial port to the STM32 bridge, and log the firmware version."""
        if not self._bridge.connect():
            return False
        self._wait_until_answering()
        version = self._bridge.get_version()
        if version is not None:
            self.firmware_version = ".".join(map(str, version[1]))
        if version is None:
            logger.warning("chromapi SDK %s, motherboard firmware older than 2.0.0 (no version command) - "
                           "please update it", sdk_version())
        elif version[0] != BRIDGE_PROTOCOL_VERSION:
            logger.warning(
                "Motherboard firmware %d.%d.%d speaks bridge protocol %d, chromapi SDK %s speaks %d - "
                "update one of them", *version[1], version[0], sdk_version(), BRIDGE_PROTOCOL_VERSION,
            )
        else:
            logger.info("chromapi SDK %s, motherboard firmware %d.%d.%d, bridge protocol %d",
                        sdk_version(), *version[1], version[0])
        return True

    def close(self) -> None:
        """Close the UART serial port."""
        self._bridge.close()

    def _wait_until_answering(self) -> bool:
        """Wait (at most STM32_BOOT_WAIT_S) for the STM32's state stream."""
        bridge_log = logging.getLogger("BridgeClient")
        level = bridge_log.level
        bridge_log.setLevel(logging.CRITICAL)  # its timeouts are expected while the board boots
        try:
            deadline = time.monotonic() + STM32_BOOT_WAIT_S  # [s]
            waiting = False
            while time.monotonic() < deadline:
                if self._bridge.get_state() is not None:
                    return True
                if not waiting:
                    logger.info("Waiting for the motherboard to answer (it calibrates its IMU after a reset)...")
                    waiting = True
            logger.warning("The motherboard does not answer after %.0f s", STM32_BOOT_WAIT_S)
            return False
        finally:
            bridge_log.setLevel(level)

    def apply_calibration(self, config: Dict[str, Any]) -> None:
        """Take the servo zero offsets and the IMU mount of ``config`` (after ``chromapi calibrate``)."""
        self._zero_offset = dict(config["servos"]["zero_offset_steps"])  # [step]
        self._imu_mount = ImuMount(tuple(config.get("imu", {}).get("mount_offset_wxyz", IDENTITY_QUAT)))

    def _rad_to_steps(self, joint: str, angle_rad: float) -> int:
        raw = (  # [step]
            STS3215_CENTER_STEP
            + self._sign[joint] * angle_rad * _STEPS_PER_RAD
            + self._zero_offset[joint]
        )
        return min(max(round(raw), 0), STS3215_STEPS_PER_REV - 1) 

    def _steps_to_rad(self, joint: str, raw_steps: int) -> float:
        raw = raw_steps - STS3215_CENTER_STEP - self._zero_offset[joint]  # [step]
        return self._sign[joint] * raw / _STEPS_PER_RAD

    def send_joint_targets(self, q: Dict[str, float]) -> bool:
        """Pack joint angles into the 12-servo raw-step frame and send SET_POSITIONS."""
        if not self._torque_on:
            return True  # limp: a target would switch the torque back on
        # ponytail: SET_POSITIONS writes all 12, a joint released alone gets torqued again (needs a firmware mask)
        raw_steps = [STS3215_CENTER_STEP] * 12  # [step]
        for joint, angle in q.items():
            servo_id = self._id_map.get(joint)
            if servo_id is None:
                continue
            raw_steps[servo_id - 1] = self._rad_to_steps(joint, angle)
        return self._bridge.set_positions(raw_steps)

    def read_state(self) -> Optional[RobotState]:
        """Return a :class:`RobotState`."""
        snapshot = self._bridge.get_state()
        if snapshot is None:
            return None

        state = RobotState(timestamp=time.monotonic(), mcu_time_us=snapshot["t_us"])
        for servo in snapshot["servos"]:
            joint = self._id_to_joint.get(servo["id"])
            if joint is None:
                continue
            if servo["fresh"]:
                self._answered.add(joint)
            # A servo that never answered has no position (0 in the snapshot): leave it out, so that connect() holds
            # it at ZERO_POSE (raw center) instead of driving a servo that appears on its ID to step 0.
            if joint in self._answered:
                state.joint_positions[joint] = self._steps_to_rad(joint, servo["pos"])
            # STS3215 "Present Speed" shares the position register's step resolution
            # (Feetech convention: raw units are steps/second).
            state.joint_velocities[joint] = (
                self._sign[joint] * servo["speed"] / _STEPS_PER_RAD
            )
            state.joint_loads[joint] = float(servo["load"])
            state.joint_currents[joint] = servo["current_A"]  # magnitude, no direction
            state.joint_temperatures[joint] = float(servo["temp_C"])
            self._misses[joint] = 0 if servo["fresh"] else self._misses.get(joint, 0) + 1
            if self._misses[joint] >= SERVO_MISSING_CYCLES:
                state.missing_servos.append(joint)
                if joint not in self._missing_since:
                    self._missing_since[joint] = state.timestamp
                    logger.warning("Servo %s (id %d) not answering (battery %.2f V, %.2f A)", joint, servo["id"],
                                   snapshot["power"]["voltage_V"], snapshot["power"]["current_A"])
            elif joint in self._missing_since and servo["fresh"]:
                logger.warning("Servo %s (id %d) back after %.2f s", joint, servo["id"],
                               state.timestamp - self._missing_since.pop(joint))

        # The firmware sends the IMU in the URDF/MJCF "imu" frame (x forward, y left, z up), as MuJoCo does
        state.imu_quat_wxyz = self._imu_mount.apply(snapshot["imu"]["quat"])
        state.imu_gyro_raw = self._imu_mount.apply_vector(snapshot["imu"]["gyro_rps"])  # [rad.s⁻¹]
        state.imu_gyro = self._imu_mount.apply_vector(snapshot["imu"]["gyro_corr_rps"])  # [rad.s⁻¹]
        state.imu_accel = self._imu_mount.apply_vector(snapshot["imu"]["acc_mps2"])  # [m.s⁻²]
        state.foot_contacts = {
            "tl": snapshot["switches"]["TL"],
            "tr": snapshot["switches"]["TR"],
            "bl": snapshot["switches"]["BL"],
            "br": snapshot["switches"]["BR"],
        }
        state.voltage_v = snapshot["power"]["voltage_V"]
        state.current_a = snapshot["power"]["current_A"]
        state.power_w = snapshot["power"]["power_W"]
        return state

    def set_torque_enabled(
        self, enabled: bool, joints: Optional[Sequence[str]] = None
    ) -> None:
        """Switch STS3215 torque on the given joints."""
        target_joints = joints if joints is not None else K.JOINT_NAMES
        servo_ids = [self._id_map[j] for j in target_joints if j in self._id_map]
        if enabled:
            self._torque_on.update(target_joints)
        else:
            self._torque_on.difference_update(target_joints)
        if servo_ids:
            self._bridge.set_torque(enabled, servo_ids)

    def set_led_all(self, r: int, g: int, b: int) -> None:
        """Set every ring LED via a single bridge frame."""
        self._bridge.set_led_color_all(r, g, b, wait=False)

    def set_led(self, index: int, r: int, g: int, b: int) -> None:
        """Set a single ring LED via the bridge."""
        self._bridge.set_led_color(index, r, g, b, wait=False)

    def set_led_bulk(self, colors: Sequence[Tuple[int, int, int]]) -> None:
        """Set all 18 ring LEDs via a single bridge frame."""
        self._bridge.set_led_color_bulk(list(colors), wait=False)


#: Chassis height [m] at which Chromapi rests on the floor in ZERO_POSE (settles at 0.0774 m): start_in_pose lowers from above it.
_SPAWN_HEIGHT_M = 0.08


class MuJoCoBackend(RobotBackend):
    """MuJoCo simulation backend, driving ``model/mjcf/scene.xml``."""

    def __init__(
        self,
        mjcf_path: Union[str, Path] = DEFAULT_MJCF_PATH,
        realtime: bool = True,
        launch_viewer: bool = False,
        key_callback: Optional[Callable[[int], None]] = None,
        follow_robot: bool = False,
    ) -> None:
        """Load the MJCF model.

        Args:
            mjcf_path: Path to ``model/mjcf/scene.xml`` 
            realtime: If True, steps the simulation in real-time. If False, steps as fast as possible.
            launch_viewer: If True, opens an interactive ``mujoco.viewer`` window.
            key_callback: Receives a raw GLFW keycode on every keypress in
            the viewer window for teleop use.
            follow_robot: If True, the viewer camera tracks the chassis (Esc frees it).

        """
        if os.environ.get("XDG_SESSION_TYPE") == "wayland" and os.environ.get("DISPLAY"):
            # GLFW's Wayland build draws no title bar (no close button): the X11 one, through XWayland, does.
            os.environ.setdefault("PYGLFW_LIBRARY_VARIANT", "x11")
        import mujoco  # local import: mujoco is an optional ("sim") dependency

        self._mujoco = mujoco
        self._model = mujoco.MjModel.from_xml_path(str(mjcf_path))
        self._data = mujoco.MjData(self._model)
        self._realtime = realtime
        self._last_step_time: Optional[float] = None  # [s]
        self._viewer: Any = None  # mujoco.viewer.Handle once connect() opened it
        self._viewer_thread: Optional[threading.Thread] = None
        self._launch_viewer = launch_viewer
        self._key_callback = key_callback
        self._follow_robot = follow_robot

        self._chassis_body_id = mujoco.mj_name2id(
            self._model, mujoco.mjtObj.mjOBJ_BODY, "chassis_assembly"
        )
        self._foot_body_ids = {
            leg: mujoco.mj_name2id(
                self._model, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_foot"
            )
            for leg in K.LEG_NAMES
        }
        self._floor_geom_id = mujoco.mj_name2id(
            self._model, mujoco.mjtObj.mjOBJ_GEOM, "floor"
        )

        self._led_ring_material_id = mujoco.mj_name2id(
            self._model, mujoco.mjtObj.mjOBJ_MATERIAL, "ws2812b_cob_pixel_ring_27mm_material"
        )
        self._led_ring_default_rgb: Optional[npt.NDArray[np.float64]] = (
            self._model.mat_rgba[self._led_ring_material_id][:3].copy()
            if self._led_ring_material_id >= 0
            else None
        )

        # A foot is "in contact" if any geom belonging to its tibia body touches the floor.
        self._foot_geom_ids: Dict[str, List[int]] = {leg: [] for leg in K.LEG_NAMES}
        tibia_body_of_leg = {
            "tl": "left_tibia_assembly",
            "bl": "left_tibia_assembly_2",
            "br": "right_tibia_assembly",
            "tr": "right_tibia_assembly_2",
        }
        for leg, body_name in tibia_body_of_leg.items():
            body_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            self._foot_geom_ids[leg] = [
                g for g in range(self._model.ngeom) if self._model.geom_bodyid[g] == body_id
            ]

        # The MJCF puts the chassis at z = 0, inside the floor: start lying in REST_POSE, as the real robot.
        self.start_in_pose(K.REST_POSE)

    def connect(self) -> bool:
        """No-op (the model is already loaded); optionally opens the interactive viewer."""
        if self._launch_viewer and self._viewer is None:
            import mujoco.viewer

            threads_before = set(threading.enumerate())
            self._viewer = mujoco.viewer.launch_passive(
                self._model,
                self._data,
                key_callback=self._key_callback,
                show_left_ui=False,  # Tab / Shift+Tab bring the panels back
                show_right_ui=False,
            )
            self._viewer_thread = next(iter(set(threading.enumerate()) - threads_before), None)
            with self._viewer.lock():  # three-quarter front view, close on the robot
                cam = self._viewer.cam
                cam.lookat[:] = self._data.xpos[self._chassis_body_id] - (0.0, 0.0, 0.025)
                cam.distance = 0.85  # [m]
                cam.elevation = -18.0  # [deg]
                cam.azimuth = 195.0  # [deg]
                if self._follow_robot:
                    cam.type = self._mujoco.mjtCamera.mjCAMERA_TRACKING
                    cam.trackbodyid = self._chassis_body_id
        return True

    def close(self) -> None:
        """Close the interactive viewer, if one was opened."""
        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception:
                logger.debug("MuJoCo viewer close() raised (already closed?) - ignoring", exc_info=True)
            if self._viewer_thread is not None:
                self._viewer_thread.join(timeout=5.0)
            self._viewer = None
            self._viewer_thread = None

    def is_alive(self) -> bool:
        """Check if the interactive viewer window is still open."""
        return self._viewer is None or self._viewer.is_running()

    @property
    def viewer(self) -> Any:
        """The ``mujoco.viewer`` handle opened by :meth:`connect`, or None if not launched."""
        return self._viewer

    _MAX_CATCHUP_S = 0.1  # [s]

    def send_joint_targets(self, q: Dict[str, float]) -> bool:
        """Write joint targets to the position actuators and step the simulation forward."""
        for joint, angle in q.items():
            try:
                self._data.actuator(joint).ctrl[0] = angle
            except KeyError:
                continue

        now = time.monotonic()  # [s]
        if self._realtime and self._last_step_time is not None:
            elapsed_sim_needed = min(  # [s]
                self._MAX_CATCHUP_S, max(0.0, now - self._last_step_time)
            )
        else:
            elapsed_sim_needed = self._model.opt.timestep
        self._last_step_time = now

        n_substeps = max(1, round(elapsed_sim_needed / self._model.opt.timestep))
        for _ in range(n_substeps):
            self._mujoco.mj_step(self._model, self._data)

        if self._viewer is not None and self._viewer.is_running():
            self._viewer.sync()
        return True

    def read_state(self) -> Optional[RobotState]:
        """Read joint/IMU/contact state directly from MjData."""
        state = RobotState(timestamp=time.monotonic())
        for joint in K.JOINT_NAMES:
            try:
                state.joint_positions[joint] = float(self._data.joint(joint).qpos[0])
                state.joint_velocities[joint] = float(self._data.joint(joint).qvel[0])
            except KeyError:
                continue

        try:
            quat = self._data.sensor("orientation").data
            state.imu_quat_wxyz = (
                float(quat[0]),
                float(quat[1]),
                float(quat[2]),
                float(quat[3]),
            )
            gyro = self._data.sensor("imu_ang_vel").data  # [rad.s⁻¹]
            state.imu_gyro = (float(gyro[0]), float(gyro[1]), float(gyro[2]))
            state.imu_gyro_raw = state.imu_gyro
            accel = self._data.sensor("imu_accel").data  # [m.s⁻²]
            state.imu_accel = (float(accel[0]), float(accel[1]), float(accel[2]))
        except KeyError:
            logger.warning("MJCF model has no 'imu' sensors - IMU state left at defaults")

        for leg, geom_ids in self._foot_geom_ids.items():
            state.foot_contacts[leg] = self._is_contact(geom_ids)

        return state

    def _is_contact(self, geom_ids: List[int]) -> bool:
        geom_id_set = set(geom_ids)
        for i in range(self._data.ncon):
            contact = self._data.contact[i]
            pair = {contact.geom1, contact.geom2}
            if self._floor_geom_id in pair and pair & geom_id_set:
                return True
        return False

    def _set_led_ring_rgb(self, rgb: npt.NDArray[np.float64]) -> None:
        """Apply an (r, g, b) triplet (0-255 scale) to the ring material."""
        if self._led_ring_material_id < 0:
            return
        peak = float(np.max(rgb))
        if peak <= 0.0:
            normalized = (
                self._led_ring_default_rgb
                if self._led_ring_default_rgb is not None
                else np.zeros(3)
            )
        else:
            normalized = rgb / peak
        self._model.mat_rgba[self._led_ring_material_id][:3] = normalized

    def set_led_all(self, r: int, g: int, b: int) -> None:
        """Recolor the LED ring material according to the given RGB triplet (0-255 scale) - see :meth:`_set_led_ring_rgb`."""
        self._set_led_ring_rgb(np.array([r, g, b], dtype=np.float64))

    def set_led_bulk(self, colors: Sequence[Tuple[int, int, int]]) -> None:
        """Recolor the LED ring material to the *average* of ``colors`` - see :meth:`_set_led_ring_rgb`."""
        if not colors:
            return
        mean_rgb = np.mean(np.asarray(colors, dtype=np.float64), axis=0)
        self._set_led_ring_rgb(mean_rgb)

    def start_in_pose(self, q: Dict[str, float], settle_s: float = 0.5) -> None:
        """Put Chromapi in the joint configuration ``q`` [rad], lying on the floor - simulation-only.

        Call before :meth:`connect`: the chassis is lowered until something touches the floor, then the
        physics runs ``settle_s`` [s] with the actuators holding ``q``.
        """
        for joint, angle in q.items():
            self._data.joint(joint).qpos[0] = angle
            self._data.actuator(joint).ctrl[0] = angle
        self._data.qvel[:] = 0.0
        z = _SPAWN_HEIGHT_M + 0.1  # [m] above any crouch
        while z > 0.0:
            self._data.qpos[2] = z
            self._mujoco.mj_forward(self._model, self._data)
            contacts = (self._data.contact[i] for i in range(self._data.ncon))
            if any(self._floor_geom_id in (c.geom1, c.geom2) for c in contacts):
                break
            z -= 0.001
        for _ in range(round(settle_s / self._model.opt.timestep)):
            self._mujoco.mj_step(self._model, self._data)


# ========================================================================================
# Move / behavior abstraction - the RL residual & scripted-motion extension point
# ========================================================================================

@dataclass
class MotorCommand:
    """The joint-target output of a :class:`Move`, built on top of a kinematic reference."""

    target_angles: Dict[str, float]  # [rad]

class Move(ABC):
    """A stateful behavior driving joint targets on every control-loop tick."""

    @abstractmethod
    def step(self, state: RobotState, command: MotorCommand, dt: float) -> None:
        """Update ``command.target_angles`` in place for this tick.

        Args:
            state: Latest proprioceptive snapshot.
            command: Target joints to update - starts each tick pre-filled with the previous
                tick's targets.
            dt: Time since the previous tick [s].

        """

    def on_start(self) -> None:
        """Run once when the move becomes active (:meth:`Chromapi.play_move`)."""

    def on_stop(self) -> None:
        """Run once when the move is deactivated (:meth:`Chromapi.stop_move`)."""

# ========================================================================================
# Chromapi
# ========================================================================================


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge two dicts, returning a new dict."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_yaml(path: Path) -> Dict[str, Any]:
    """Read a YAML file and return its contents as a dict."""
    return dict(yaml.safe_load(path.read_text()) or {}) if path.exists() else {}


def load_config(
    config_path: Union[str, Path] = DEFAULT_CONFIG_PATH,
    calibration_path: Union[str, Path] = USER_CALIBRATION_PATH,
) -> Dict[str, Any]:
    """Return the package defaults (``config_path``) with this robot's calibration merged over them."""
    with open(config_path) as f:
        defaults = dict(yaml.safe_load(f))
    return _deep_merge(defaults, _read_yaml(Path(calibration_path)))


def save_calibration(
    updates: Dict[str, Any], calibration_path: Union[str, Path] = USER_CALIBRATION_PATH
) -> Path:
    """Merge the given updates into the calibration file, creating it if necessary, and return the path."""
    path = Path(calibration_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = _deep_merge(_read_yaml(path), updates)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(yaml.safe_dump(data, sort_keys=False))
    os.replace(tmp, path)
    return path


def forget_calibration(sections: Sequence[str], calibration_path: Union[str, Path] = USER_CALIBRATION_PATH) -> None:
    """Remove ``sections`` (``"servos"``, ``"imu"``...) from the calibration file: the package defaults again."""
    path = Path(calibration_path)
    data = {k: v for k, v in _read_yaml(path).items() if k not in sections}
    if not data:
        path.unlink(missing_ok=True)
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(yaml.safe_dump(data, sort_keys=False))
    os.replace(tmp, path)


def _minimum_jerk(t01: float) -> float:
    """Minimum-jerk time-scaling s(t) in [0, 1] for a normalized time t01 in [0, 1] (zero vel/accel at ends)."""
    t01 = float(np.clip(t01, 0.0, 1.0))
    return 10.0 * t01**3 - 15.0 * t01**4 + 6.0 * t01**5


_YAW_PRESTAGE_THRESHOLD_RAD = 0.2  # [rad]
_SETTLE_MAX_S = 0.4  # [s] at most, for the servos to stop after a transition
_SETTLE_WINDOW_S = 0.05  # [s]
_SETTLE_MOTION_RAD = 0.005  # [rad] the joints moved less than this over the window: settled


class Chromapi:
    """High-level SDK for the Chromapi 12-DOF quadruped, real or simulated.

    ::

        with Chromapi() as robot:  # the robot, or the simulation: whichever chromapid runs
            robot.wake_up()
            robot.go_to_pose(body_rpy=(0.0, 0.1, 0.0))  # look down
            state = robot.get_state()
            robot.rest()

    Without ``backend``: the robot of a running chromapid (see :mod:`chromapi.client`). With ``backend="hardware"``
    or ``"mujoco"`` (advanced): the robot in this process, its control loop in a thread at ``loop_hz``.
    """

    def __new__(cls, backend: Optional[str] = None, *args: Any, sim: bool = False, host: Optional[str] = None,
                **kwargs: Any) -> "Chromapi":
        """No ``backend``: the robot of a running chromapid (a :class:`~chromapi.client.RemoteChromapi`)."""
        if backend is None or backend == "sim-server":  # "sim-server": its name before chromapid
            from chromapi.client import RemoteChromapi

            return cast("Chromapi", RemoteChromapi(sim=sim or backend == "sim-server", host=host))
        return super().__new__(cls)

    def __init__(
        self,
        backend: Optional[str] = None,
        config_path: Union[str, Path] = DEFAULT_CONFIG_PATH,
        mjcf_path: Union[str, Path] = DEFAULT_MJCF_PATH,
        port: str = "/dev/ttyAMA0",
        baudrate: int = DEFAULT_BAUDRATE,
        launch_viewer: bool = False,
        key_callback: Optional[Callable[[int], None]] = None,
        follow_robot: bool = False,
        sim: bool = False,
        host: Optional[str] = None,
    ) -> None:
        """Build a Chromapi instance without connecting yet (see :meth:`connect`).

        Args:
            backend: ``"hardware"`` (real robot over UART) or ``"mujoco"`` (simulation in this process). None (the
                default): the running chromapid instead (see the class documentation), and the other arguments
                but ``sim`` do not apply.
            sim: Without ``backend``: the simulation of this computer, started if none runs.
            host: Without ``backend``: the robot at this address on the network (``"chromapi-xxxx.local"``, an IP).
            config_path: Path to ``config.yaml`` (servo ID map, control-loop frequency, ...),
                with :data:`USER_CALIBRATION_PATH` merged over it.
            mjcf_path: MJCF scene to load for the ``"mujoco"`` backend.
            port: Serial port for the ``"hardware"`` backend.
            baudrate: Baud rate for the ``"hardware"`` backend (must match the firmware).
            launch_viewer: For the ``"mujoco"`` backend, open an interactive viewer window.
            key_callback: For the ``"mujoco"`` backend with ``launch_viewer=True``, a
                keyboard callback forwarded to the viewer.
            follow_robot: For the ``"mujoco"`` backend with ``launch_viewer=True``, the camera
                tracks the robot.

        """
        self.config = load_config(config_path)
        control_cfg = self.config.get("control", {})
        self.loop_hz: float = float(control_cfg.get("loop_hz", 100.0))  # [Hz]
        self.wake_up_duration_s: float = float(control_cfg.get("wake_up_duration_s", 3.5))  # [s]
        self.rest_duration_s: float = float(control_cfg.get("rest_duration_s", 2.0))  # [s]
        self.approach_duration_s: float = float(control_cfg.get("approach_duration_s", 2.0))  # [s]
        audio_cfg = self.config.get("audio", {})
        self.sound_volume: float = float(audio_cfg.get("volume", 0.25))
        self._speaker_hint: str = str(audio_cfg.get("speaker", "")) if backend == "hardware" else ""
        self.kinematics = K.Kromatics(
            DEFAULT_URDF_PATH, dt=1.0 / self.loop_hz, initial_pose=dict(K.ZERO_POSE)
        )
        self._query_kinematics: Optional[K.Kromatics] = None  # its own solver: the walk uses self.kinematics
        self._query_lock = threading.Lock()

        if backend == "hardware":
            imu_cfg = self.config.get("imu", {})
            self.backend: RobotBackend = HardwareBackend(
                self.config["servos"],
                port=port,
                baudrate=baudrate,
                imu_mount=ImuMount(tuple(imu_cfg.get("mount_offset_wxyz", IDENTITY_QUAT))),
            )
        elif backend == "mujoco":
            self.backend = MuJoCoBackend(
                mjcf_path,
                launch_viewer=launch_viewer,
                key_callback=key_callback,
                follow_robot=follow_robot,
            )
        else:
            raise ValueError(f"Unknown backend {backend!r}, expected 'hardware' or 'mujoco' (or none: chromapid)")

        self.battery = Battery(self.config["battery"])
        self._battery_level: Optional[str] = None
        self._connected = False
        self._state_lock = threading.Lock()
        self._latest_state: Optional[RobotState] = None
        self._targets_lock = threading.Lock()
        self._current_targets: Dict[str, float] = dict(K.ZERO_POSE)  # [rad]
        self._active_move: Optional[Move] = None
        self._walk_move: Optional["WalkMove"] = None
        self._stop_event = threading.Event()
        self._loop_thread: Optional[threading.Thread] = None
        self.torque_on = False  # as last commanded (enable_motors / disable_motors); False until then

    def connect(self) -> bool:
        """Open the backend connection and start the background control loop."""
        if self._connected:
            return True
        if not self.backend.connect():
            return False

        state = self.backend.read_state()
        deadline = time.monotonic() + CONNECT_ALL_SERVOS_WAIT_S  # [s]
        while (state is None or len(state.joint_positions) < len(K.JOINT_NAMES)) and time.monotonic() < deadline:
            time.sleep(0.01)
            state = self.backend.read_state() or state
        with self._targets_lock:
            if state is not None and state.joint_positions:
                self._current_targets.update(state.joint_positions)
                unread = sorted(set(K.JOINT_NAMES) - set(state.joint_positions))
                if unread:
                    logger.warning("Servos %s not answering: held at ZERO_POSE until they do", unread)
            else:
                logger.warning(
                    "Could not read initial joint state - holding the built-in ZERO_POSE "
                    "(legs splayed) until the first command; call wake_up() promptly."
                )

        for module in ("sounddevice", "chromapi.media.audio", "chromapi.locomotion.gait"):
            try:
                __import__(module)
            except Exception:  # sounddevice raises its own PortAudioError without a sound server
                pass

        self._connected = True
        self._stop_event.clear()
        sys.setswitchinterval(GIL_SWITCH_INTERVAL_S)
        self._loop_thread = threading.Thread(
            target=self._control_loop, name="chromapi-control-loop", daemon=True
        )
        self._loop_thread.start()
        return True

    def disconnect(self, disable_torque: bool = False) -> None:
        """Stop the control loop and close the backend connection.

        Args:
            disable_torque: If True, disable motor torque after the control loop thread has actually stopped.

        """
        if not self._connected:
            return
        self._stop_event.set()
        if self._loop_thread is not None:
            self._loop_thread.join(timeout=2.0)
            if self._loop_thread.is_alive():
                logger.warning(
                    "Control loop did not stop within 2s - leaving the backend connection "
                    "open rather than risk closing it out from under the still-running loop thread."
                )
                return
        if disable_torque:
            self.backend.set_torque_enabled(False)
            self.torque_on = False
        self.backend.close()
        self._connected = False

    def __enter__(self) -> "Chromapi":
        """Connect on entering a ``with`` block."""
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        """Disconnect on exiting a ``with`` block - lying down first if it ends on Ctrl-C or an error."""
        if exc_type is not None and self._connected and self.backend.is_alive():
            try:
                self.stop_walk()
                self._wait_until_stopped(timeout_s=1.0)
                self.set_led_all(0, 0, 0)
                self.rest()
            except BaseException:  # a second Ctrl-C: give up lying down, still disconnect
                logger.warning("Interrupted while lying down - disconnecting where it stands")
        self.disconnect()

    def __del__(self) -> None:
        """Best-effort cleanup if :meth:`disconnect` was not called explicitly."""
        try:
            self.disconnect()
        except Exception:
            pass

    def _control_loop(self) -> None:
        if isinstance(self.backend, HardwareBackend):
            # Real-time priority, allowed for the service only
            try:
                os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(CONTROL_LOOP_RT_PRIORITY))
                logger.info("Control loop: real-time priority %d", CONTROL_LOOP_RT_PRIORITY)
            except (OSError, AttributeError):
                pass
        period = 1.0 / self.loop_hz  # [s]
        last_tick = time.monotonic()  # [s]
        next_deadline = last_tick + period  # [s]
        while not self._stop_event.is_set():
            if not self.backend.is_alive():
                logger.info("Viewer window closed - stopping, as with Ctrl-C")
                os.kill(os.getpid(), signal.SIGINT)  # unlike interrupt_main(), also ends a sleep()
                return
            tick_start = time.monotonic()
            dt = tick_start - last_tick  # [s]
            last_tick = tick_start

            state = self.backend.read_state()
            if state is not None:
                self.battery.update(state.voltage_v, state.current_a, state.timestamp)
                state.battery_percent = self.battery.percent
                with self._state_lock:
                    self._latest_state = state
                self._check_battery()

            with self._targets_lock:
                if self._active_move is not None and state is not None:
                    command = MotorCommand(target_angles=dict(self._current_targets))
                    try:
                        self._active_move.step(state, command, dt)
                    except Exception:
                        logger.exception("Move.step() raised - holding last targets")
                    else:
                        self._current_targets = command.target_angles
                targets = dict(self._current_targets)

            self.backend.send_joint_targets(targets)

            elapsed = time.monotonic() - tick_start  # [s]
            # In simulation the viewer's sync() alone often takes 20 ms; the physics catches up.
            if elapsed > 2 * period and isinstance(self.backend, HardwareBackend):
                logger.warning(
                    "Control loop overrun: tick took %.1f ms (target period %.1f ms)",
                    elapsed * 1000,
                    period * 1000,
                )

            now = time.monotonic()  # [s]
            sleep_for = next_deadline - now  # [s]
            if sleep_for > 0:
                time.sleep(sleep_for)
            elif sleep_for < -period:
                next_deadline = now
            next_deadline += period

    def _check_battery(self) -> None:
        """Log each drop to a lower battery level; at 0 %, lie down (control loop thread, so no waiting here)."""
        order = (None, OK, LOW, CRITICAL, EMPTY)
        level = self.battery.level
        if order.index(level) <= order.index(self._battery_level):  # never back up: no flicker at a threshold
            return
        self._battery_level = level
        if level == EMPTY:
            logger.error("Battery empty (%.2f V without load) - lying down; need to charge", self.battery.ocv_v)
            with self._targets_lock:
                start = dict(self._current_targets)
            self.play_move(_InterpolationMove(start, self.rest_pose(), self.rest_duration_s))
        elif level is not None:
            logger.info("Battery %s: %.0f %%", level, self.battery.percent)

    # -- state --------------------------------------------------------------------------

    def get_state(self) -> Optional[RobotState]:
        """Return the latest :class:`RobotState` snapshot (updated at ``loop_hz``)."""
        with self._state_lock:
            return self._latest_state

    def get_current_joint_positions(self) -> Dict[str, float]:
        """Return the last commanded joint targets (not the measured state)."""
        with self._targets_lock:
            return dict(self._current_targets)

    def get_joint_positions(self) -> Dict[str, float]:
        """Return the measured joint angles [rad]; the commanded ones until the first reading."""
        state = self.get_state()
        if state is not None and state.joint_positions:
            return dict(state.joint_positions)
        return self.get_current_joint_positions()

    @property
    def is_connected(self) -> bool:
        """The control loop runs."""
        return self._connected

    @property
    def active_move(self) -> Optional[Move]:
        """The :class:`Move` driving the joints, None if they hold."""
        return self._active_move

    @property
    def walk_move(self) -> Optional["WalkMove"]:
        """The last :class:`~chromapi.locomotion.gait.WalkMove` from :meth:`walk`, active or not."""
        return self._walk_move

    @property
    def is_walking(self) -> bool:
        """A walk is under way (not yet settled on the neutral stance)."""
        move = self._walk_move
        return move is not None and self._active_move is move and not move.settled

    @property
    def is_moving(self) -> bool:
        """A transition, a walk or another move with a ``done`` flag is under way."""
        return self.is_walking or getattr(self._active_move, "done", True) is False

    def _wait_while_moving(self, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s  # [s]
        while self.is_moving and time.monotonic() < deadline:
            time.sleep(0.01)

    def _wait_until_settled(self) -> None:
        """Wait (up to :data:`_SETTLE_MAX_S`) for the measured joints to stop moving."""
        deadline = time.monotonic() + _SETTLE_MAX_S  # [s]
        before = self.get_joint_positions()
        while time.monotonic() < deadline:
            time.sleep(_SETTLE_WINDOW_S)
            now = self.get_joint_positions()
            if max((abs(now[j] - before[j]) for j in now if j in before), default=0.0) < _SETTLE_MOTION_RAD:
                return
            before = now

    def get_imu_orientation(self) -> Tuple[float, float, float, float]:
        """Return the trunk orientation quaternion (w, x, y, z), or identity if no state yet."""
        state = self.get_state()
        return state.imu_quat_wxyz if state is not None else (1.0, 0.0, 0.0, 0.0)

    # -- kinematics -----------------------------------------------------------------------

    def _query_solver(self) -> K.Kromatics:
        if self._query_kinematics is None:
            self._query_kinematics = K.Kromatics(DEFAULT_URDF_PATH, dt=1.0 / self.loop_hz)
        return self._query_kinematics

    def forward_kinematics(self, q: Optional[Dict[str, float]] = None) -> Dict[str, npt.NDArray[np.float64]]:
        """Foot positions (x, y, z) [m] in the chassis frame, for ``q`` [rad] or the measured joints by default."""
        if q is None:
            q = self.get_joint_positions()
        with self._query_lock:
            return self._query_solver().forward_kinematics(q)

    def body_height(self) -> float:
        """Hip-to-foot drop [m] of the joint targets, mean of the 4 legs (the walk's ``body_height``)."""
        q = self.get_joint_positions()
        with self._query_lock:
            return self._query_solver().body_height(q)

    def inverse_kinematics(self, feet: Dict[str, Sequence[float]]) -> Dict[str, float]:
        """Joint angles [rad] placing each foot of ``feet`` (leg -> (x, y, z) [m], chassis frame); the others stay.

        Moves nothing: pass the result to :meth:`set_joint_targets`. Raises ValueError if a foot is out of reach.
        """
        q0 = self.get_current_joint_positions()
        targets = {leg: np.asarray(xyz, dtype=float) for leg, xyz in feet.items()}
        with self._query_lock:
            solver = self._query_solver()
            q, _ = solver.inverse_kinematics({**solver.forward_kinematics(q0), **targets}, q_init=q0,
                                             iterations=IK_QUERY_ITERATIONS)
            q = {joint: q[joint] if joint[:2] in targets else angle for joint, angle in q0.items()}
            reached = solver.forward_kinematics(q)
        error_m = max(float(np.linalg.norm(reached[leg] - target)) for leg, target in targets.items())
        if error_m > IK_TOLERANCE_M:
            raise ValueError(f"foot target out of reach ({error_m * 1000:.1f} mm off)")
        return q

    # -- direct joint control ------------------------------------------------------------

    def set_joint_targets(
        self, q: Union[Dict[str, float], Sequence[float]], duration: float = 0.0, wait: bool = False
    ) -> None:
        """Command joint targets directly, optionally with a minimum-jerk transition.

        Args:
            q: Target joint angles [rad], as a joint dict or a length-12 array in
                ``kromatics.JOINT_NAMES`` order. Joints not present in a dict keep their
                current target.
            duration: If > 0, interpolate from the current targets over this duration [s]. If 0,
                jump immediately (only safe for small corrections).
            wait: Return once the transition is over.

        """
        target_dict = K.Kromatics.to_dict(q) if not isinstance(q, dict) else dict(q)
        if duration <= 0.0:
            with self._targets_lock:
                self._current_targets.update(target_dict)
                self._active_move = None
            return

        with self._targets_lock:
            start = dict(self._current_targets)
        self.play_move(_InterpolationMove(start, target_dict, duration))
        if wait:
            self._wait_while_moving(duration + WAIT_MARGIN_S)

    # -- high-level poses -----------------------------------------------------------------

    def stand_pose(self) -> Dict[str, float]:
        """Return the nominal standing joint configuration (``kromatics.WAKE_UP_POSE``)."""
        return dict(K.WAKE_UP_POSE)

    def approach_pose(self) -> Dict[str, float]:
        """Return the compact "legs pulled in" pose (``kromatics.APPROACH_POSE``)."""
        return dict(K.APPROACH_POSE)

    def rest_pose(self) -> Dict[str, float]:
        """Return the compact resting joint configuration (``kromatics.REST_POSE``)."""
        return dict(K.REST_POSE)

    def approach(self, duration: Optional[float] = None, wait: bool = False) -> None:
        """Smoothly pull the legs in to :meth:`approach_pose`, from whatever configuration."""
        self.set_joint_targets(self.approach_pose(), duration=duration or self.approach_duration_s, wait=wait)

    def wake_up(self, duration: Optional[float] = None, wait: bool = False) -> None:
        """Smoothly stand up from whatever configuration the robot is currently in.

        Args:
            duration: Transition time [s] (default: ``config["control"]["wake_up_duration_s"]``).
            wait: Return once standing.

        """
        self.enable_motors()
        total_duration = duration or self.wake_up_duration_s  # [s]
        target = self.stand_pose()
        current = self.get_current_joint_positions()

        yaw_joints = [K.joint_name(leg, 1) for leg in K.LEG_NAMES]
        max_yaw_delta = max(  # [rad]
            abs(target[joint] - current.get(joint, 0.0)) for joint in yaw_joints
        )
        if max_yaw_delta <= _YAW_PRESTAGE_THRESHOLD_RAD:
            self.set_joint_targets(target, duration=total_duration, wait=wait)
            return

        yaw_prestage = dict(current)
        for joint in yaw_joints:
            yaw_prestage[joint] = target[joint]
        prestage_duration = total_duration * 0.6  # [s]
        rise_duration = total_duration * 0.4  # [s]
        self.set_joint_targets(yaw_prestage, duration=prestage_duration, wait=True)
        self._wait_until_settled()
        self.set_joint_targets(target, duration=rise_duration, wait=wait)

    def rest(self, duration: Optional[float] = None, disable_torque: bool = True, wait: bool = False) -> None:
        """Smoothly crouch down to :meth:`rest_pose` and optionally release motor torque.

        Args:
            duration: Transition time [s] (default: ``config["control"]["rest_duration_s"]``).
            disable_torque: If True (default), disable torque once crouch is reached (this waits too).
            wait: Return once lying down.

        """
        self.set_joint_targets(self.rest_pose(), duration=duration or self.rest_duration_s,
                               wait=wait or disable_torque)
        if disable_torque:
            self._wait_until_settled()
            self.disable_motors()

    def go_to_pose(
        self,
        body_xyz: Sequence[float] = (0.0, 0.0, 0.0),
        body_rpy: Sequence[float] = (0.0, 0.0, 0.0),
        duration: float = 1.0,
        reference_height: Optional[float] = None,
        x_reach: Optional[float] = None,
        y_reach: Optional[float] = None,
        wait: bool = False,
    ) -> bool:
        """Tilt the trunk while standing, feet planted (quasi-static body posing).

        Args:
            body_xyz: Translation of the chassis relative to the nominal stand pose
                (world/ground frame) [m].
            body_rpy: Orientation of the chassis relative to level [rad].
            duration: Transition time [s].
            reference_height: Stance height for the default footprint [m].
            x_reach: Footprint half-width along chassis X for the same default footprint [m].
            y_reach: Footprint half-width along chassis Y for the same default footprint [m].
            wait: Return once the pose is reached.

        Returns:
            True if the target pose was reachable by all 4 legs (the transition is still
            started either way, converging to the closest reachable configuration).

        """
        height = (  # [m]
            reference_height
            if reference_height is not None
            else K.Kromatics._STAND_REACH[2]
        )
        x_reach_m = x_reach if x_reach is not None else K.Kromatics._STAND_REACH[0]  # [m]
        y_reach_m = y_reach if y_reach is not None else K.Kromatics._STAND_REACH[1]  # [m]
        footprint = self.kinematics.stance_targets(height, x_reach_m, y_reach_m)
        q_target, converged = self.kinematics.body_ik(
            np.asarray(body_xyz),
            np.asarray(body_rpy),
            foot_targets_world=footprint,
            reference_height=height,
        )
        if not converged:
            logger.warning("go_to_pose target is outside the reachable envelope for some leg")
        self.set_joint_targets(q_target, duration=duration, wait=wait)
        return converged

    # -- walking --------------------------------------------------------------------------

    def walk(
        self,
        vx: float = 0.0,
        vy: float = 0.0,
        wz: float = 0.0,
        pattern: str = "trot",
        params: Optional["GaitParams"] = None,
    ) -> "WalkMove":
        """Start (or update) open-loop walking at the given body-frame velocity.

        Args:
            vx: Commanded forward velocity (positive = forward) [m.s⁻¹].
            vy: Commanded lateral velocity (positive = left) [m.s⁻¹].
            wz: Commanded yaw rate (positive = turn left) [rad.s⁻¹].
            pattern: ``"trot"`` (default, faster, dynamic) or ``"crawl"`` (statically stable).
            params: Explicit :class:`~chromapi.locomotion.gait.GaitParams`, overriding
                ``pattern``.

        Returns:
            The active :class:`~chromapi.locomotion.gait.WalkMove` (None in a script through chromapid: it stays there)

        Raises:
            RuntimeError: Starting to walk with the battery under ``critical_percent``. An ongoing walk
                still takes new velocities, until the battery is empty and Chromapi lies down.

        """
        percent = self.battery.percent
        starting = self._walk_move is None or self._active_move is not self._walk_move
        if starting and percent is not None and percent < self.battery.critical_percent:
            raise RuntimeError(f"Battery at {percent:.0f} %: too low to walk, need to charge")

        from chromapi.locomotion.gait import GaitParams as _GaitParams
        from chromapi.locomotion.gait import WalkMove as _WalkMove

        if params is not None:
            resolved_params = params
        elif pattern == "trot":
            resolved_params = _GaitParams.trot()
        elif pattern == "crawl":
            resolved_params = _GaitParams.crawl()
        else:
            resolved_params = _GaitParams(pattern=pattern)

        current = self._walk_move
        if current is None or replace(resolved_params, body_height=current.gait.params.body_height) != current.gait.params:
            current = _WalkMove(self.kinematics, resolved_params)
            self._walk_move = current
        current.set_velocity(vx, vy, wz)  # chassis frame: +X forward, +Y left
        if self._active_move is not current:
            self.play_move(current)
        return current

    def stop_walk(self, wait: bool = False) -> None:
        """Ramp the walking velocity to zero, settling the feet at the neutral stance footprint.

        Args:
            wait: Return once the feet are settled (up to :data:`STOP_WAIT_S`).

        """
        if self._walk_move is not None:
            self._walk_move.set_velocity(0.0, 0.0, 0.0)
        if wait:
            self._wait_while_moving(STOP_WAIT_S)

    def _wait_until_stopped(self, timeout_s: float = 3.0) -> None:
        """Block until the walking velocity has ramped down to zero (after :meth:`stop_walk`)."""
        deadline = time.monotonic() + timeout_s  # [s]
        while self._walk_move is not None and self._walk_move.gait.twist.any() and time.monotonic() < deadline:
            time.sleep(0.01)

    def walk_distance(
        self,
        distance_m: float,
        speed: float = 0.08,
        lateral: bool = False,
        **walk_kwargs: Any,
    ) -> None:
        """Walk forward (or sideways) approximately ``distance_m``, then stop (returns once stopped).

        Args:
            distance_m: Signed distance to walk [m]. Positive = forward (or left, with
                ``lateral=True``).
            speed: Commanded walking speed (magnitude only) [m.s⁻¹].
            lateral: If True, move sideways (left/right) instead of forward/backward.
            **walk_kwargs: Forwarded to :meth:`walk` (``pattern``, ``params``).

        """
        if speed <= 0.0:
            raise ValueError(f"speed must be positive, got {speed}")
        direction = 1.0 if distance_m >= 0.0 else -1.0
        if lateral:
            self.walk(vx=0.0, vy=direction * speed, wz=0.0, **walk_kwargs)
        else:
            self.walk(vx=direction * speed, vy=0.0, wz=0.0, **walk_kwargs)
        time.sleep(abs(distance_m) / speed)
        self.stop_walk()
        self._wait_until_stopped()

    def turn(
        self,
        degrees: float,
        angular_speed_deg_s: float = 30.0,
        **walk_kwargs: Any,
    ) -> None:
        """Turn in place by ``degrees``, measured on the IMU yaw, then stop (returns once stopped).

        The open-loop gait slips, so the turn is stopped on the measured yaw rather than after
        the theoretical time - early enough for the yaw-rate ramp-down to finish the angle. Falls
        back to three times that theoretical time (plus the speed ramp) if the IMU yaw never gets there.

        Args:
            degrees: Signed angle to turn [deg]. Positive = left.
            angular_speed_deg_s: Commanded turning speed (magnitude only) [deg.s⁻¹].
            **walk_kwargs: Forwarded to :meth:`walk` (``pattern``, ``params``).

        """
        if angular_speed_deg_s <= 0.0:
            raise ValueError(f"angular_speed_deg_s must be positive, got {angular_speed_deg_s}")
        direction = 1.0 if degrees >= 0.0 else -1.0
        target_rad = abs(np.radians(degrees))  # [rad]
        angular_speed_rad_s = np.radians(angular_speed_deg_s)  # [rad.s⁻¹]
        move = self.walk(vx=0.0, vy=0.0, wz=direction * angular_speed_rad_s, **walk_kwargs)
        max_yaw_accel = move.gait.params.max_angular_acceleration_rad_s2  # [rad.s⁻²]
        ramp_s = angular_speed_rad_s / max_yaw_accel  # [s] to reach the speed - longer than a small turn itself
        deadline = time.monotonic() + 3.0 * (target_rad / angular_speed_rad_s + ramp_s)  # [s]
        previous_yaw = self.get_imu_yaw()  # [rad]
        turned = 0.0  # [rad]
        while abs(turned) < target_rad - move.gait.twist[2] ** 2 / (2.0 * max_yaw_accel):
            if time.monotonic() > deadline:
                logger.warning("turn: IMU yaw at %.0f of %.0f deg - stopping on time", np.degrees(abs(turned)), abs(degrees))
                break
            time.sleep(0.01)
            yaw = self.get_imu_yaw()
            turned += (yaw - previous_yaw + np.pi) % (2.0 * np.pi) - np.pi
            previous_yaw = yaw
        self.stop_walk()
        self._wait_until_stopped()

    def get_imu_yaw(self) -> float:
        """Return the trunk heading from the IMU [rad], positive = left (drifts slowly over minutes)."""
        w, x, y, z = self.get_imu_orientation()
        return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))

    # -- motors / LEDs ----------------------------------------------------------------

    def enable_motors(self, joints: Optional[Sequence[str]] = None) -> None:
        """Enable actuator torque (STS3215 ``TORQUE_SWITCH``) on the given joints (default: all), where they are.

        Their targets become the measured angles first: limp, a leg moves (by hand, under its weight) away from its last
        target, and the servo would jump back to it at full speed when the torque comes on.
        """
        state = self.get_state()
        if state is not None and state.joint_positions:
            with self._targets_lock:
                for joint in joints if joints is not None else K.JOINT_NAMES:
                    if joint in state.joint_positions:
                        self._current_targets[joint] = state.joint_positions[joint]
        self.backend.set_torque_enabled(True, joints)
        self.torque_on = True

    def disable_motors(self, joints: Optional[Sequence[str]] = None) -> None:
        """Disable actuator torque on the given joints (default: all) - motors go limp."""
        self.backend.set_torque_enabled(False, joints)
        self.torque_on = joints is not None and self.torque_on  # some joints still held

    def set_led_all(self, r: int, g: int, b: int) -> None:
        """Set every ring LED to one RGB color."""
        self.backend.set_led_all(r, g, b)

    def set_led(self, index: int, r: int, g: int, b: int) -> None:
        """Set a single ring LED (0-17)."""
        self.backend.set_led(index, r, g, b)

    def set_led_bulk(self, colors: Sequence[Tuple[int, int, int]]) -> None:
        """Set all 18 ring LEDs at once from a list of (r, g, b) tuples."""
        self.backend.set_led_bulk(colors)

    def play_sound(self, path: Union[str, Path], volume: Optional[float] = None, wait: bool = False,
                   gain: float = 1.0) -> bool:
        """Play a .wav on Chromapi's speaker (``config["audio"]``), or the PC's default output in simulation.

        ``gain`` multiplies the volume (``config["audio"]["volume"]`` by default), for a sound recorded quieter.

        Returns False, with a warning in the log, if it could not be played (no ``audio`` extra,
        no output device).
        """
        from chromapi.media.audio import find_output_device, play_wav

        device = find_output_device(self._speaker_hint) if self._speaker_hint else None
        return play_wav(path, wait=wait, volume=(self.sound_volume if volume is None else volume) * gain, device=device)

    # -- moves / behaviors --------------------------------------------------------------

    def play_move(self, move: Move) -> None:
        """Activate ``move``, stopping (``on_stop``) the active one first."""
        with self._targets_lock:
            previous = self._active_move
            self._active_move = None
        if previous is not None:
            previous.on_stop()
        move.on_start()
        with self._targets_lock:
            self._active_move = move

    def stop_move(self) -> None:
        """Deactivate the current move, freezing the joint targets at their last value."""
        with self._targets_lock:
            move = self._active_move
            self._active_move = None
        if move is not None:
            move.on_stop()


# help(Chromapi), IDEs and the API reference show __init__'s arguments, not __new__'s (*args, **kwargs)
_init = inspect.signature(Chromapi.__init__)
setattr(Chromapi, "__signature__", _init.replace(parameters=list(_init.parameters.values())[1:], return_annotation=_init.empty))


class _InterpolationMove(Move):
    """Internal one-shot minimum-jerk transition between two joint configurations."""

    def __init__(self, start: Dict[str, float], target: Dict[str, float], duration: float) -> None:
        """Store the endpoints; ``duration`` <= 0 completes on the first tick."""
        self._start = start
        self._target = target
        self._duration = max(duration, 1e-6)  # [s]
        self._elapsed = 0.0  # [s]
        self.done = False

    def step(self, state: RobotState, command: MotorCommand, dt: float) -> None:
        """Advance the interpolation by ``dt`` and write the blended targets."""
        self._elapsed += dt
        self.done = self._elapsed >= self._duration
        s = _minimum_jerk(self._elapsed / self._duration)
        for joint, target in self._target.items():
            start = self._start.get(joint, target)
            command.target_angles[joint] = (1.0 - s) * start + s * target
