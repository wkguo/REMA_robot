from typing import OrderedDict
import time

import numpy as np
import requests

from franka_env.camera.rs_capture import RSCapture
from franka_env.camera.video_capture import VideoCapture
from franka_env.envs.franka_env import FrankaEnv
from franka_env.utils.rotations import euler_2_quat


class USBEnv(FrankaEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._open_gripper_before_next_reset = False
        self.gripper_closed_threshold = float(
            getattr(self.config, "GRIPPER_CLOSED_THRESHOLD", 0.065)
        )

    def send_manual_gripper_command(self, pos: float, mode="binary"):
        return super()._send_gripper_command(pos, mode=mode)

    def request_open_gripper_before_next_reset(self):
        if not self.gripper_init_open:
            self._open_gripper_before_next_reset = False
            print(
                "Ignoring open-gripper reset request because "
                "INIT_GRIPPER_OPEN is False."
            )
            return
        self._open_gripper_before_next_reset = True
        print("Next reset will open the gripper before reset motion.")

    def _send_gripper_command(self, pos: float, mode="binary"):
        if not self.gripper_init_open and abs(pos) >= 0.5:
            if getattr(self, "debug_gripper", False):
                print(
                    "Ignoring automatic gripper command because static_tube_insert "
                    "uses manual SpaceMouse gripper control."
                )
            return None
        return super()._send_gripper_command(pos, mode=mode)

    def _ensure_gripper_closed(self):
        self._update_currpos()
        gripper_pos = float(np.asarray(self.curr_gripper_pos).reshape(-1)[0])
        if self.gripper_init_open and gripper_pos > self.gripper_closed_threshold:
            print(
                f"Reset: gripper gap is {gripper_pos:.3f}, above closed threshold "
                f"{self.gripper_closed_threshold:.3f}; closing before reset motion."
            )
            self._send_gripper_command(-1.0)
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
        steps = max(1, int(timeout * self.hz))
        self._update_currpos()
        path = np.linspace(self.currpos, goal, steps)
        for waypoint in path:
            self._send_pos_command(waypoint)
            time.sleep(1 / self.hz)
        self._update_currpos()

    def go_to_reset(self, joint_reset=False):
        """Move to the reset pose: z first, then x/y."""
        if joint_reset:
            print("JOINT RESET")
            requests.post(self.url + "jointreset")
            time.sleep(0.5)

        self._update_currpos()
        self._send_pos_command(self.currpos)
        time.sleep(0.3)
        requests.post(self.url + "update_param", json=self.config.PRECISION_PARAM)
        time.sleep(0.5)

        if self._open_gripper_before_next_reset and self.gripper_init_open:
            self._open_gripper_before_next_reset = False
            print("Reset: opening gripper before reset motion.")
            self._send_gripper_command(1.0)
            time.sleep(0.8)
            self._update_currpos()
        else:
            self._open_gripper_before_next_reset = False
            self._ensure_gripper_closed()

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
        z_reset_pose[2] = 0.28
        self.interpolate_move(z_reset_pose, timeout=1.0)

        xy_reset_pose = z_reset_pose.copy()
        xy_reset_pose[0] = reset_pose[0]
        xy_reset_pose[1] = reset_pose[1]
        xy_reset_pose[2] = z_reset_pose[2]
        xy_reset_pose[3:] = reset_pose[3:]
        self.interpolate_move(xy_reset_pose, timeout=2.5)

        requests.post(self.url + "update_param", json=self.config.COMPLIANCE_PARAM)
        self._update_currpos()

    def _apply_reset_gripper_and_buffer(self):
        """Open the gripper only if INIT_GRIPPER_OPEN; never send a close command here."""
        if self.gripper_init_open:
            self._send_gripper_command(1.0)
        self._save_video_during_reset_buffer()
