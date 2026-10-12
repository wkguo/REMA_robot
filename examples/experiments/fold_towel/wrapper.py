from typing import OrderedDict
import time

import gymnasium as gym
import numpy as np
import requests

from franka_env.camera.rs_capture import RSCapture
from franka_env.camera.video_capture import VideoCapture
from franka_env.envs.franka_env import FrankaEnv
from franka_env.utils.rotations import euler_2_quat


class USBEnv(FrankaEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def _ensure_gripper_open(self):
        self._update_currpos()
        gripper_pos = float(np.asarray(self.curr_gripper_pos).reshape(-1)[0])
        if gripper_pos < 0.95:
            print(
                f"Reset: gripper is closed ({gripper_pos:.3f}), opening before reset motion."
            )
            self._send_gripper_command(1.0)
            time.sleep(0.5)
            self._update_currpos()

    def init_cameras(self, name_serial_dict=None):
        """Open the RealSense cameras listed in name_serial_dict."""
        if self.cap is not None:
            self.close_cameras()

        self.cap = OrderedDict()
        for cam_name, kwargs in name_serial_dict.items():
            cap = VideoCapture(RSCapture(name=cam_name, **kwargs))
            self.cap[cam_name] = cap

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.success = False
        self._update_currpos()
        obs = self._get_obs()
        return obs, info

    def interpolate_move(self, goal: np.ndarray, timeout: float):
        """Move the robot to the goal position with linear interpolation."""
        if goal.shape == (6,):
            goal = np.concatenate([goal[:3], euler_2_quat(goal[3:])])
        self._send_pos_command(goal)
        time.sleep(timeout)
        self._update_currpos()

    def go_to_reset(self, joint_reset=False):
        """Move to the reset pose: z first, then x/y."""
        if joint_reset:
            print("JOINT RESET")
            requests.post(self.url + "jointreset")
            time.sleep(0.5)

        self._ensure_gripper_open()

        if self.randomreset:
            reset_pose = self.resetpos.copy()
            reset_pose[:2] += np.random.uniform(
                -self.random_xy_range, self.random_xy_range, (2,)
            )
            euler_random = self._RESET_POSE[3:].copy()
            euler_random[-1] += np.random.uniform(
                -self.random_rz_range, self.random_rz_range
            )
            reset_pose[3:] = euler_2_quat(euler_random)
        else:
            reset_pose = self.resetpos.copy()

        self._update_currpos()

        z_reset_pose = self.currpos.copy()
        z_reset_pose[2] = reset_pose[2]
        z_reset_pose[3:] = reset_pose[3:]
        print(
            "Reset: moving z-axis first "
            f"(current_z={self.currpos[2]:.4f} -> reset_z={reset_pose[2]:.4f})."
        )
        self.interpolate_move(z_reset_pose, timeout=0.6)

        xy_reset_pose = z_reset_pose.copy()
        xy_reset_pose[0] = reset_pose[0]
        xy_reset_pose[1] = reset_pose[1]
        xy_reset_pose[3:] = reset_pose[3:]
        print(
            "Reset: moving x/y to final reset pose "
            f"(x={xy_reset_pose[0]:.4f}, y={xy_reset_pose[1]:.4f})."
        )
        self.interpolate_move(xy_reset_pose, timeout=0.8)

        requests.post(self.url + "update_param", json=self.config.COMPLIANCE_PARAM)

    def _apply_reset_gripper_and_buffer(self):
        """Skip the base-class gripper command; go_to_reset already handles it."""
        self._save_video_during_reset_buffer()


class GripperPenaltyWrapper(gym.Wrapper):
    def __init__(
        self,
        env,
        penalty=-0.02,
        closed_threshold=0.10,
        open_threshold=0.90,
    ):
        super().__init__(env)
        assert env.action_space.shape == (7,)
        self.penalty = penalty
        self.closed_threshold = closed_threshold
        self.open_threshold = open_threshold
        self.last_gripper_pos = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_gripper_pos = obs["state"][0, 0]
        return obs, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        if "intervene_action" in info:
            action = info["intervene_action"]

        redundant_close = (
            action[-1] < -0.5 and self.last_gripper_pos <= self.closed_threshold
        )
        redundant_open = (
            action[-1] > 0.5 and self.last_gripper_pos >= self.open_threshold
        )
        if redundant_close or redundant_open:
            info["grasp_penalty"] = self.penalty
            info["grasp_penalty_reason"] = (
                "redundant_close" if redundant_close else "redundant_open"
            )
        else:
            info["grasp_penalty"] = 0.0
            info["grasp_penalty_reason"] = "none"

        self.last_gripper_pos = observation["state"][0, 0]
        return observation, reward, terminated, truncated, info
