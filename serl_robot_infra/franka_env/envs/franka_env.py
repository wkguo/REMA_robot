"""Gym Interface for Franka"""
import os
import numpy as np
import gymnasium as gym
import cv2
import copy
from scipy.spatial.transform import Rotation
import time
import requests
import queue
import threading
import warnings
from datetime import datetime
from collections import OrderedDict
from typing import Dict

from franka_env.camera.video_capture import VideoCapture
from franka_env.camera.rs_capture import RSCapture
from franka_env.utils.rotations import euler_2_quat, quat_2_euler


def _next_record_video_index(video_dir: str) -> int:
    if not video_dir or not os.path.isdir(video_dir):
        return 0

    max_index = -1
    for name in os.listdir(video_dir):
        if not name.startswith("video_"):
            continue
        index_text = name[len("video_"):].split("_", 1)[0]
        try:
            max_index = max(max_index, int(index_text))
        except ValueError:
            continue
    return max_index + 1


class ImageDisplayer(threading.Thread):
    def __init__(self, queue, name):
        threading.Thread.__init__(self)
        self.queue = queue
        self.daemon = True  # make this a daemon thread
        self.name = name

    def run(self):
        while True:
            img_array = self.queue.get()  # retrieve an image from the queue
            if img_array is None:  # None is our signal to exit
                break

            frame = np.concatenate(
                [cv2.resize(v, (320, 256)) for k, v in img_array.items() if "full" not in k], axis=1
            )

            cv2.imshow(self.name, frame)
            cv2.waitKey(1)


##############################################################################


class DefaultEnvConfig:
    """Default configuration for FrankaEnv. Fill in the values below."""

    SERVER_URL: str = "http://127.0.0.1:5000/"
    REALSENSE_CAMERAS: Dict = {
        "wrist_1": "130322274175",
        "wrist_2": "127122270572",
    }
    IMAGE_CROP: dict[str, callable] = {}
    TARGET_POSE: np.ndarray = np.zeros((6,))
    GRASP_POSE: np.ndarray = np.zeros((6,))
    REWARD_THRESHOLD: np.ndarray = np.zeros((6,))
    ACTION_SCALE = np.zeros((3,))
    RESET_POSE = np.zeros((6,))
    RANDOM_RESET = False
    RANDOM_XY_RANGE = (0.0,)
    RANDOM_RZ_RANGE = (0.0,)
    ABS_POSE_LIMIT_HIGH = np.zeros((6,))
    ABS_POSE_LIMIT_LOW = np.zeros((6,))
    COMPLIANCE_PARAM: Dict[str, float] = {}
    RESET_PARAM: Dict[str, float] = {}
    PRECISION_PARAM: Dict[str, float] = {}
    LOAD_PARAM: Dict[str, float] = {
        "mass": 0.0,
        "F_x_center_load": [0.0, 0.0, 0.0],
        "load_inertia": [0, 0, 0, 0, 0, 0, 0, 0, 0]
    }
    DISPLAY_IMAGE: bool = True
    GRIPPER_SLEEP: float = 0.1
    MAX_EPISODE_LENGTH: int = 100
    JOINT_RESET_PERIOD: int = 0
    RECORD_VIDEO: bool = False
    RECORD_VIDEO_CAMERA = None
    RECORD_VIDEO_USE_CROP: bool = True
    RECORD_VIDEO_CROP: Dict = {}
    RECORD_VIDEO_DIR: str = "./videos"
    RECORD_VIDEO_FPS: int = 10
    RECORD_VIDEO_PREFIX: str = "franka"

    # If True, the gripper opens at the end of every reset; if False, it closes.
    INIT_GRIPPER_OPEN: bool = True
    GRIPPER_INIT_OPEN: bool = INIT_GRIPPER_OPEN
    # Seconds to hold after reset completes before handing control back.
    RESET_BUFFER: float = 0.0

    # Optional rig check, run before the first motion. Absolute poses are only
    # valid in the end-effector frame they were taught in (set in Desk).
    #   EXPECT_GRIPPER_TYPE: "Franka", "Robotiq" or None. Compared with the
    #       server's --gripper_type flag.
    #   EXPECT_EE_FLANGE_TO_TIP_M: flange-to-tip distance in meters, e.g. 0.10340
    #       for the Franka Hand, 0.158585 for the Robotiq 2F-85. The server
    #       computes it from forward kinematics.
    # None skips the check.
    EXPECT_GRIPPER_TYPE = None
    EXPECT_EE_FLANGE_TO_TIP_M = None
    EE_TOOL_LENGTH_TOL_M: float = 0.005


##############################################################################


class FrankaEnv(gym.Env):
    def __init__(
        self,
        hz=10,
        fake_env=False,
        save_video=False,
        config: DefaultEnvConfig = None,
        set_load=False,
    ):
        self.action_scale = config.ACTION_SCALE
        self._TARGET_POSE = config.TARGET_POSE
        self._RESET_POSE = config.RESET_POSE
        self._REWARD_THRESHOLD = config.REWARD_THRESHOLD
        self.url = config.SERVER_URL
        self.config = config
        self.max_episode_length = config.MAX_EPISODE_LENGTH
        self.display_image = config.DISPLAY_IMAGE
        self.gripper_sleep = config.GRIPPER_SLEEP
        self.gripper_init_open = getattr(
            config,
            "INIT_GRIPPER_OPEN",
            getattr(config, "GRIPPER_INIT_OPEN", True),
        )
        self.reset_buffer = getattr(config, "RESET_BUFFER", 0.0)
        self.recover_before_each_pose = getattr(config, "RECOVER_BEFORE_EACH_POSE", False)
        self.debug_gripper = False
        self._last_valid_quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self._warned_invalid_quat = False

        # Must run before the first server query and the first motion.
        self._verify_rig(fake_env=fake_env)

        # convert last 3 elements from euler to quat, from size (6,) to (7,)
        self.resetpos = np.concatenate(
            [config.RESET_POSE[:3], euler_2_quat(config.RESET_POSE[3:])]
        )
        self._update_currpos()
        self.last_gripper_act = time.time()
        self.lastsent = time.time()
        self.randomreset = config.RANDOM_RESET
        self.random_xy_range = config.RANDOM_XY_RANGE
        self.random_rz_range = config.RANDOM_RZ_RANGE
        self.hz = hz
        self.joint_reset_cycle = config.JOINT_RESET_PERIOD  # reset the robot joint every 200 cycles

        self.save_video = save_video or bool(getattr(config, "RECORD_VIDEO", False))
        self.record_video_mode = "all"
        self.record_video_dir = os.environ.get(
            "REMA_VIDEO_DIR",
            getattr(config, "RECORD_VIDEO_DIR", "./videos"),
        )
        self.record_video_fps = getattr(config, "RECORD_VIDEO_FPS", 10)
        self.record_video_prefix = getattr(config, "RECORD_VIDEO_PREFIX", "franka")
        self.record_video_use_crop = bool(getattr(config, "RECORD_VIDEO_USE_CROP", True))
        self.record_video_crop = getattr(config, "RECORD_VIDEO_CROP", {})
        self.record_video_camera_cfg = getattr(config, "RECORD_VIDEO_CAMERA", None)
        self.record_video_camera_name = None
        self.record_video_cap = None
        self.record_video_outcome = "unknown"
        self.record_video_tag = None
        self.record_video_index = _next_record_video_index(self.record_video_dir)
        if self.save_video:
            print("Saving videos!")
            if self.record_video_index > 0:
                print(
                    "Continuing video recording index from "
                    f"{self.record_video_index:06d}."
                )
            self.recording_frames = []
        self._recording_enabled = True
        self._recording_has_episode_frames = False

        # boundary box
        self.xyz_bounding_box = gym.spaces.Box(
            config.ABS_POSE_LIMIT_LOW[:3],
            config.ABS_POSE_LIMIT_HIGH[:3],
            dtype=np.float64,
        )
        self.rpy_bounding_box = gym.spaces.Box(
            config.ABS_POSE_LIMIT_LOW[3:],
            config.ABS_POSE_LIMIT_HIGH[3:],
            dtype=np.float64,
        )
        # Action/Observation Space
        self.action_space = gym.spaces.Box(
            np.ones((7,), dtype=np.float32) * -1,
            np.ones((7,), dtype=np.float32),
        )

        self.observation_space = gym.spaces.Dict(
            {
                "state": gym.spaces.Dict(
                    {
                        "tcp_pose": gym.spaces.Box(
                            -np.inf, np.inf, shape=(7,)
                        ),  # xyz + quat
                        "tcp_vel": gym.spaces.Box(-np.inf, np.inf, shape=(6,)),
                        "gripper_pose": gym.spaces.Box(-1, 1, shape=(1,)),
                        "tcp_force": gym.spaces.Box(-np.inf, np.inf, shape=(3,)),
                        "tcp_torque": gym.spaces.Box(-np.inf, np.inf, shape=(3,)),
                    }
                ),
                "images": gym.spaces.Dict(
                    {key: gym.spaces.Box(0, 255, shape=(128, 128, 3), dtype=np.uint8) 
                                for key in config.REALSENSE_CAMERAS}
                ),
            }
        )
        self.cycle_count = 0

        if fake_env:
            return

        self.cap = None
        self.init_cameras(config.REALSENSE_CAMERAS)
        if self.save_video and self.record_video_camera_cfg is not None:
            self.record_video_mode = "single"
            self._init_recording_camera(self.record_video_camera_cfg)
        if self.display_image:
            self.img_queue = queue.Queue()
            self.displayer = ImageDisplayer(self.img_queue, self.url)
            self.displayer.start()

        if set_load:
            input("Put arm into programing mode and press enter.")
            requests.post(self.url + "set_load", json=self.config.LOAD_PARAM)
            input("Put arm into execution mode and press enter.")
            for _ in range(2):
                self._recover()
                time.sleep(1)

        if not fake_env:
            self.terminate = False
            try:
                from pynput import keyboard
            except ImportError as exc:
                print(f"Warning: ESC keyboard listener unavailable ({exc}).")
            else:
                def on_press(key):
                    if key == keyboard.Key.esc:
                        self.terminate = True
                self.listener = keyboard.Listener(on_press=on_press)
                self.listener.start()

        print("Initialized Franka")

    def _init_recording_camera(self, camera_config):
        camera_kwargs = dict(camera_config)
        self.record_video_camera_name = camera_kwargs.pop(
            "name",
            camera_kwargs.get("serial_number", "recording_camera"),
        )
        self.record_video_cap = VideoCapture(
            RSCapture(name=self.record_video_camera_name, **camera_kwargs)
        )

    def set_video_outcome(self, success: bool | None, tag: str | None = None):
        if success is None:
            self.record_video_outcome = "unknown"
        else:
            self.record_video_outcome = "success" if bool(success) else "failure"
        self.record_video_tag = tag

    def set_video_recording_enabled(self, enabled: bool):
        self._recording_enabled = bool(enabled)

    def clear_video_recording_buffer(self):
        if self.save_video:
            self.recording_frames.clear()
        self._recording_has_episode_frames = False

    def _begin_reset_video_boundary(self):
        if self.save_video:
            self.save_video_recording()
            self.set_video_recording_enabled(False)
            self.clear_video_recording_buffer()

    def _finish_reset_video_boundary(self):
        self.set_video_outcome(None)
        if self.save_video:
            self.clear_video_recording_buffer()
            self.set_video_recording_enabled(True)

    def _resolve_video_crop(self, camera_name: str):
        if not self.record_video_use_crop:
            return None
        record_crop = getattr(self.config, "RECORD_VIDEO_CROP", {})
        if camera_name in record_crop:
            return record_crop[camera_name]
        return self.record_video_crop.get(camera_name)

    def _capture_recording_frame(self, append=True):
        if self.record_video_mode != "single" or self.record_video_cap is None:
            return None
        try:
            rgb = self.record_video_cap.read()
        except queue.Empty:
            print(
                f"{self.record_video_camera_name} recording camera frozen; skipping frame."
            )
            return None
        crop_fn = self._resolve_video_crop(self.record_video_camera_name)
        frame = crop_fn(rgb) if crop_fn is not None else rgb
        if append:
            self.recording_frames.append(copy.deepcopy(frame))
        return frame

    def _capture_reset_recording_frame(self):
        if (
            self.save_video
            and self._recording_enabled
            and self.record_video_mode == "single"
            and self._recording_has_episode_frames
        ):
            self._capture_recording_frame()

    def _sanitize_quat(self, quat: np.ndarray, *, context: str = "") -> np.ndarray:
        """Normalize quaternion and fallback to last valid orientation if invalid."""
        quat = np.asarray(quat, dtype=np.float64)
        is_valid = quat.shape == (4,) and np.all(np.isfinite(quat))
        if is_valid:
            norm = np.linalg.norm(quat)
            is_valid = norm >= 1e-8
        if not is_valid:
            if not self._warned_invalid_quat:
                context_msg = f" ({context})" if context else ""
                warnings.warn(
                    "Detected invalid TCP quaternion; using last valid orientation"
                    f"{context_msg}.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._warned_invalid_quat = True
            return self._last_valid_quat.copy()

        quat = quat / np.linalg.norm(quat)
        self._last_valid_quat = quat
        self._warned_invalid_quat = False
        return quat

    def clip_safety_box(self, pose: np.ndarray) -> np.ndarray:
        """Clip the pose to be within the safety box."""
        pose[:3] = np.clip(
            pose[:3], self.xyz_bounding_box.low, self.xyz_bounding_box.high
        )
        pose[3:] = self._sanitize_quat(pose[3:], context="clip_safety_box")
        euler = Rotation.from_quat(pose[3:]).as_euler("xyz")

        # Clip first euler angle separately due to discontinuity from pi to -pi
        sign = np.sign(euler[0])
        euler[0] = sign * (
            np.clip(
                np.abs(euler[0]),
                self.rpy_bounding_box.low[0],
                self.rpy_bounding_box.high[0],
            )
        )

        euler[1:] = np.clip(
            euler[1:], self.rpy_bounding_box.low[1:], self.rpy_bounding_box.high[1:]
        )
        pose[3:] = Rotation.from_euler("xyz", euler).as_quat()

        return pose

    def step(self, action: np.ndarray) -> tuple:
        """standard gym step function."""
        start_time = time.time()
        action = np.clip(action, self.action_space.low, self.action_space.high)
        xyz_delta = action[:3]

        self.nextpos = self.currpos.copy()
        self.nextpos[:3] = self.nextpos[:3] + xyz_delta * self.action_scale[0]

        # GET ORIENTATION FROM ACTION
        curr_quat = self._sanitize_quat(self.currpos[3:], context="step.currpos")
        self.nextpos[3:] = (
            Rotation.from_rotvec(action[3:6] * self.action_scale[1])
            * Rotation.from_quat(curr_quat)
        ).as_quat()

        gripper_action = action[6] * self.action_scale[2]

        self._send_gripper_command(gripper_action)
        self._send_pos_command(self.clip_safety_box(self.nextpos))

        self.curr_path_length += 1
        dt = time.time() - start_time
        time.sleep(max(0, (1.0 / self.hz) - dt))

        self._update_currpos()
        ob = self._get_obs()
        reward = self.compute_reward(ob)
        done = self.curr_path_length >= self.max_episode_length or reward or self.terminate
        return ob, int(reward), done, False, {"succeed": reward}

    def compute_reward(self, obs) -> bool:
        current_pose = obs["state"]["tcp_pose"]
        # convert from quat to euler first
        current_quat = self._sanitize_quat(current_pose[3:], context="compute_reward")
        current_rot = Rotation.from_quat(current_quat).as_matrix()
        target_rot = Rotation.from_euler("xyz", self._TARGET_POSE[3:]).as_matrix()
        diff_rot = current_rot.T  @ target_rot
        diff_euler = Rotation.from_matrix(diff_rot).as_euler("xyz")
        delta = np.abs(np.hstack([current_pose[:3] - self._TARGET_POSE[:3], diff_euler]))
        # print(f"Delta: {delta}")
        if np.all(delta < self._REWARD_THRESHOLD):
            return True
        else:
            # print(f'Goal not reached, the difference is {delta}, the desired threshold is {self._REWARD_THRESHOLD}')
            return False

    def get_im(self) -> Dict[str, np.ndarray]:
        """Get images from the realsense cameras."""
        images = {}
        display_images = {}
        full_res_images = {}  # New dictionary to store full resolution cropped images
        for key, cap in self.cap.items():
            try:
                rgb = cap.read()
                cropped_rgb = self.config.IMAGE_CROP[key](rgb) if key in self.config.IMAGE_CROP else rgb
                resized = cv2.resize(
                    cropped_rgb, self.observation_space["images"][key].shape[:2][::-1]
                )
                images[key] = resized[..., ::-1]
                display_images[key] = resized
                display_images[key + "_full"] = cropped_rgb
                full_res_images[key] = copy.deepcopy(cropped_rgb)  # Store the full resolution cropped image
            except queue.Empty:
                input(
                    f"{key} camera frozen. Check connect, then press enter to relaunch..."
                )
                cap.close()
                self.init_cameras(self.config.REALSENSE_CAMERAS)
                return self.get_im()

        # Store full resolution cropped images separately
        if self.save_video and self._recording_enabled:
            if self.record_video_mode == "single":
                recording_frame = self._capture_recording_frame()
                if recording_frame is not None:
                    display_key = self.record_video_camera_name or "recording_camera"
                    if display_key in display_images:
                        display_key = f"{display_key}_record"
                    display_images[display_key] = recording_frame
            else:
                self.recording_frames.append(full_res_images)
            self._recording_has_episode_frames = True

        if self.display_image:
            self.img_queue.put(display_images)
        return images

    def interpolate_move(self, goal: np.ndarray, timeout: float):
        """Move the robot to the goal position with linear interpolation."""
        if goal.shape == (6,):
            goal = np.concatenate([goal[:3], euler_2_quat(goal[3:])])
        steps = int(timeout * self.hz)
        self._update_currpos()
        path = np.linspace(self.currpos, goal, steps)
        for p in path:
            self._send_pos_command(p)
            self._capture_reset_recording_frame()
            time.sleep(1 / self.hz)
        self.nextpos = p
        self._update_currpos()

    def go_to_reset(self, joint_reset=False):
        """
        The concrete steps to perform reset should be
        implemented each subclass for the specific task.
        Should override this method if custom reset procedure is needed.
        """
        # Change to precision mode for reset        # Use compliance mode for coupled reset
        self._update_currpos()
        self._send_pos_command(self.currpos)
        time.sleep(0.3)
        requests.post(self.url + "update_param", json=self.config.PRECISION_PARAM)
        time.sleep(0.5)

        # Perform joint reset if needed
        if joint_reset:
            print("JOINT RESET")
            requests.post(self.url + "jointreset")
            time.sleep(0.5)

        # Perform Carteasian reset
        if self.randomreset:  # randomize reset position in xy plane
            reset_pose = self.resetpos.copy()
            reset_pose[:2] += np.random.uniform(
                -self.random_xy_range, self.random_xy_range, (2,)
            )
            euler_random = self._RESET_POSE[3:].copy()
            euler_random[-1] += np.random.uniform(
                -self.random_rz_range, self.random_rz_range
            )
            reset_pose[3:] = euler_2_quat(euler_random)
            self.interpolate_move(reset_pose, timeout=1)
        else:
            reset_pose = self.resetpos.copy()
            self.interpolate_move(reset_pose, timeout=1)

        # Change to compliance mode
        requests.post(self.url + "update_param", json=self.config.COMPLIANCE_PARAM)

    def reset(self, joint_reset=False, **kwargs):
        # Force gripper to accept the init command immediately after reset.
        self._begin_reset_video_boundary()
        self.last_gripper_act = 0.0
        requests.post(self.url + "update_param", json=self.config.COMPLIANCE_PARAM)

        self.cycle_count += 1
        if self.joint_reset_cycle!=0 and self.cycle_count % self.joint_reset_cycle == 0:
            self.cycle_count = 0
            joint_reset = True

        self._recover()
        self.go_to_reset(joint_reset=joint_reset)
        self._recover()
        self.curr_path_length = 0

        self._apply_reset_gripper_and_buffer()

        self._update_currpos()
        obs = self._get_obs()
        self.terminate = False
        self._finish_reset_video_boundary()
        return obs, {"succeed": False}

    def _apply_reset_gripper_and_buffer(self):
        """Apply GRIPPER_INIT_OPEN pose and RESET_BUFFER dwell after reset."""
        self._send_gripper_command(1.0 if self.gripper_init_open else -1.0)
        self._save_video_during_reset_buffer()

    def _save_video_during_reset_buffer(self):
        if self.reset_buffer > 0:
            print(
                f"Reset complete. Waiting {self.reset_buffer:.1f}s before resuming "
                "control / data collection."
            )
            time.sleep(self.reset_buffer)

    def save_video_recording(self):
        try:
            if len(self.recording_frames):
                if not os.path.exists(self.record_video_dir):
                    os.makedirs(self.record_video_dir)

                timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
                video_index = self.record_video_index
                self.record_video_index += 1
                outcome = getattr(self, "record_video_outcome", "unknown")
                tag = getattr(self, "record_video_tag", None)
                outcome_label = f"{outcome}_{tag}" if tag else outcome

                if self.record_video_mode == "single":
                    camera_key = self.record_video_camera_name or "camera"
                    video_path = os.path.join(
                        self.record_video_dir,
                        f"video_{video_index:06d}_{outcome_label}_{timestamp}.mp4",
                    )
                    first_frame = self.recording_frames[0]
                    height, width = first_frame.shape[:2]
                    video_writer = cv2.VideoWriter(
                        video_path,
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        self.record_video_fps,
                        (width, height),
                    )
                    for frame in self.recording_frames:
                        video_writer.write(frame)
                    video_writer.release()
                    print(f"Saved video for camera {camera_key} at {video_path}")
                else:
                    for camera_key in self.recording_frames[0].keys():
                        video_path = os.path.join(
                            self.record_video_dir,
                            f"video_{video_index:06d}_{camera_key}_{outcome_label}_{timestamp}.mp4",
                        )

                        first_frame = self.recording_frames[0][camera_key]
                        height, width = first_frame.shape[:2]

                        video_writer = cv2.VideoWriter(
                            video_path,
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            self.record_video_fps,
                            (width, height),
                        )

                        for frame_dict in self.recording_frames:
                            video_writer.write(frame_dict[camera_key])

                        video_writer.release()
                        print(f"Saved video for camera {camera_key} at {video_path}")

            self.recording_frames.clear()
            self._recording_has_episode_frames = False
        except Exception as e:
            print(f"Failed to save video: {e}")

    def init_cameras(self, name_serial_dict=None):
        """Init both wrist cameras."""
        if self.cap is not None:  # close cameras if they are already open
            self.close_cameras()

        self.cap = OrderedDict()
        for cam_name, kwargs in name_serial_dict.items():
            cap = VideoCapture(
                RSCapture(name=cam_name, **kwargs)
            )
            self.cap[cam_name] = cap

    def close_cameras(self):
        """Close both wrist cameras."""
        try:
            for cap in self.cap.values():
                cap.close()
        except Exception as e:
            print(f"Failed to close cameras: {e}")
        if self.record_video_cap is not None:
            try:
                self.record_video_cap.close()
            except Exception as e:
                print(f"Failed to close recording camera: {e}")
            finally:
                self.record_video_cap = None

    def _recover(self):
        """Internal function to recover the robot from error state."""
        requests.post(self.url + "clearerr")

    def _send_pos_command(self, pos: np.ndarray):
        """Internal function to send position command to the robot."""
        self._recover()
        arr = np.array(pos).astype(np.float32)
        data = {"arr": arr.tolist()}
        requests.post(self.url + "pose", json=data)

    def _verify_rig(self, fake_env: bool = False):
        """Check the server's gripper and end-effector frame against the config.

        Absolute poses (TARGET_POSE, RESET_POSE, ABS_POSE_LIMIT_*, GRASP_POSE)
        are in the end-effector frame set in Desk at teaching time. The server
        reports O_T_EE unchanged, and interpolate_move() does not clip to the
        safety box, so a changed tool frame is not caught elsewhere.

        Returns without contacting the server if no EXPECT_* value is set.
        """
        expect_gripper = getattr(self.config, "EXPECT_GRIPPER_TYPE", None)
        expect_tip = getattr(self.config, "EXPECT_EE_FLANGE_TO_TIP_M", None)
        if expect_gripper is None and expect_tip is None:
            return
        if fake_env:
            print("[rig check] fake_env=True, skipping.")
            return

        try:
            state = requests.post(self.url + "getstate", timeout=5.0).json()
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"Rig check could not reach the robot server at {self.url}: {exc}. "
                f"This config ({type(self.config).__name__}) declares the rig it was "
                f"taught on, so it will not run without confirming it."
            ) from exc

        problems = []

        if expect_gripper is not None:
            actual = state.get("gripper_type", "__missing__")
            if actual == "__missing__":
                problems.append(
                    "the server did not report 'gripper_type'. It is either an older "
                    "franka_server_ros2.py or a different server (the ROS 1 "
                    "franka_server.py also serves /getstate). Relaunch "
                    "serl_robot_infra/robot_servers/franka_server_ros2.py."
                )
            elif actual != expect_gripper:
                problems.append(
                    f"gripper backend is '{actual}', this config expects "
                    f"'{expect_gripper}'. Relaunch the server with "
                    f"--gripper_type={expect_gripper}."
                )

        if expect_tip is not None:
            tol = float(getattr(self.config, "EE_TOOL_LENGTH_TOL_M", 0.005))
            actual_tip = state.get("ee_flange_to_tip", "__missing__")
            if actual_tip == "__missing__":
                problems.append(
                    "the server did not report 'ee_flange_to_tip' (same two causes as "
                    "above). Without it the end-effector frame cannot be confirmed."
                )
            elif actual_tip is None:
                # The server supports the field but could not compute it.
                problems.append(
                    "the server reported ee_flange_to_tip=null, meaning it has no joint "
                    "or pose telemetry yet, or the Desk profile is not a pure "
                    "tool-length offset (it carries an x/y shift or a rotation). Check "
                    "that the arm controller is up, then read the profile out of Desk."
                )
            elif abs(float(actual_tip) - float(expect_tip)) > tol:
                delta_mm = (float(expect_tip) - float(actual_tip)) * 1000.0
                problems.append(
                    f"Desk is serving a flange->tip of {float(actual_tip):.5f} m, this "
                    f"config was taught at {float(expect_tip):.5f} m (tolerance "
                    f"{tol * 1000:.1f} mm). Every absolute pose in it is off by "
                    f"{delta_mm:+.1f} mm along the tool axis. Either set the Desk "
                    f"end-effector profile to {float(expect_tip):.5f} m, or re-teach "
                    f"the poses against the profile Desk actually has."
                )

        if problems:
            raise RuntimeError(
                "Rig check FAILED for config "
                f"{type(self.config).__name__}:\n  - " + "\n  - ".join(problems)
            )

        tip_text = (
            f"{float(state['ee_flange_to_tip']):.5f} m"
            if state.get("ee_flange_to_tip") is not None
            else "not checked"
        )
        print(
            f"[rig check] OK -- gripper={state.get('gripper_type')}, "
            f"flange->tip={tip_text}"
        )

    def _send_gripper_command(self, pos: float, mode="binary"):
        """Internal function to send gripper command to the robot."""
        if mode == "binary":
            gripper_pos = float(np.asarray(self.curr_gripper_pos).reshape(-1)[0])
            elapsed = time.time() - self.last_gripper_act
            if self.debug_gripper and abs(pos) >= 0.5:
                print(
                    "[gripper debug] "
                    f"requested_pos={pos:.4f} "
                    f"current_gripper_pos={gripper_pos:.4f} "
                    f"elapsed_since_last={elapsed:.3f}s "
                    f"sleep_threshold={self.gripper_sleep:.3f}s"
                )
            if (pos <= -0.5) and (gripper_pos > 0.05) and (elapsed > self.gripper_sleep):  # close gripper
                response = requests.post(self.url + "close_gripper")
                if self.debug_gripper:
                    print(
                        "[gripper debug] close_gripper "
                        f"status={response.status_code}"
                    )
                self.last_gripper_act = time.time()
                # time.sleep(self.gripper_sleep)
            elif (pos >= 0.5) and (gripper_pos < 0.95) and (elapsed > self.gripper_sleep):  # open gripper
                response = requests.post(self.url + "open_gripper")
                if self.debug_gripper:
                    print(
                        "[gripper debug] open_gripper "
                        f"status={response.status_code}"
                    )
                self.last_gripper_act = time.time()
                # time.sleep(self.gripper_sleep)
            else:
                if self.debug_gripper and abs(pos) >= 0.5:
                    print(
                        "[gripper debug] no-op "
                        f"(requested_pos={pos:.4f}, "
                        f"current_gripper_pos={gripper_pos:.4f}, "
                        f"elapsed_since_last={elapsed:.3f}s)"
                    )
                return
        elif mode == "continuous":
            raise NotImplementedError("Continuous gripper control is optional")

    def _update_currpos(self):
        """
        Internal function to get the latest state of the robot and its gripper.
        """
        ps = requests.post(self.url + "getstate").json()
        self.currpos = np.array(ps["pose"])
        if self.currpos.shape[0] >= 7:
            self.currpos[3:] = self._sanitize_quat(self.currpos[3:], context="_update_currpos")
        self.currvel = np.array(ps["vel"])

        self.currforce = np.array(ps["force"])
        self.currtorque = np.array(ps["torque"])
        self.currjacobian = np.reshape(np.array(ps["jacobian"]), (6, 7))

        self.q = np.array(ps["q"])
        self.dq = np.array(ps["dq"])

        self.curr_gripper_pos = np.array(ps["gripper_pos"])

    def update_currpos(self):
        """
        Internal function to get the latest state of the robot and its gripper.
        """
        ps = requests.post(self.url + "getstate").json()
        self.currpos = np.array(ps["pose"])
        if self.currpos.shape[0] >= 7:
            self.currpos[3:] = self._sanitize_quat(self.currpos[3:], context="update_currpos")
        self.currvel = np.array(ps["vel"])

        self.currforce = np.array(ps["force"])
        self.currtorque = np.array(ps["torque"])
        self.currjacobian = np.reshape(np.array(ps["jacobian"]), (6, 7))

        self.q = np.array(ps["q"])
        self.dq = np.array(ps["dq"])

        self.curr_gripper_pos = np.array(ps["gripper_pos"])

    def _get_obs(self) -> dict:
        images = self.get_im()
        state_observation = {
            "tcp_pose": self.currpos,
            "tcp_vel": self.currvel,
            "gripper_pose": self.curr_gripper_pos,
            "tcp_force": self.currforce,
            "tcp_torque": self.currtorque,
        }
        return copy.deepcopy(dict(images=images, state=state_observation))

    def close(self):
        if hasattr(self, 'listener'):
            self.listener.stop()
        if self.save_video:
            self.save_video_recording()
        self.close_cameras()
        if self.display_image:
            self.img_queue.put(None)
            cv2.destroyAllWindows()
            self.displayer.join()
