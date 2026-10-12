"""Rollout recorder for the actor loop.

Writes HIL-SERL transitions as
  1. .pkl transition lists (same schema as the HIL-SERL replay buffer)
  2. per-episode CSV + MP4 files in a LeRobot-style raw layout

Usage (`--save_lerobot_format` in examples/train_rema.py):

    writer = RolloutWriter(run_dir=Path(checkpoint_path) / "lerobot_raw",
                           task_description="insert tube", save_lerobot=True)
    writer.start_episode(episode_idx=ep)
    writer.record_step(obs, action, reward, done, info)
    writer.end_episode(success=(reward > 0.5))
    writer.save_pkl(Path(checkpoint_path) / "buffer" / "transitions_<step>.pkl")
"""

from __future__ import annotations

import csv
import json
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def _state_to_cartesian_and_gripper(state: np.ndarray) -> tuple[np.ndarray, float]:
    """Split obs['state'] into 6-d Cartesian pose (xyz + rpy) and gripper."""
    state = np.asarray(state, dtype=np.float32).ravel()
    cartesian = state[:6]  # x, y, z, roll, pitch, yaw
    gripper = float(state[6]) if len(state) > 6 else 0.0
    return cartesian, gripper


def _cartesian_to_quat(cartesian: np.ndarray) -> np.ndarray:
    """Convert [x,y,z,roll,pitch,yaw] to [x,y,z,qx,qy,qz,qw]."""
    pos = cartesian[:3]
    rpy = cartesian[3:6]
    quat = Rotation.from_euler("xyz", rpy).as_quat()  # xyzw
    return np.concatenate([pos, quat])


@dataclass
class _EpisodeBuffers:
    frames_rows: list = field(default_factory=list)
    robot_rows: list = field(default_factory=list)
    pose_rows: list = field(default_factory=list)
    gripper_rows: list = field(default_factory=list)
    events_rows: list = field(default_factory=list)
    wrist_frames: list = field(default_factory=list)
    side_frames: list = field(default_factory=list)


class RolloutWriter:
    """Dual-format RL rollout recorder: .pkl (replay) + CSV/MP4 (lerobot)."""

    PKL_COLUMNS = ("observations", "next_observations", "actions",
                   "rewards", "masks", "dones")

    def __init__(
        self,
        run_dir: Path,
        task_description: str = "rl_rollout",
        save_pkl: bool = True,
        save_lerobot: bool = True,
        fps: float = 10.0,
        image_wh: tuple[int, int] = (640, 480),
    ):
        self.run_dir = Path(run_dir)
        self.task_description = task_description
        self.save_pkl = save_pkl
        self.save_lerobot = save_lerobot
        self.fps = fps
        self.image_wh = image_wh

        self._pkl_transitions: list[dict] = []
        self._episode_buffers: _EpisodeBuffers | None = None
        self._current_episode_dir: Path | None = None
        self._episode_idx: int = 0
        self._frame_idx: int = 0
        self._prev_obs: dict | None = None
        self._prev_action: np.ndarray | None = None

        if save_lerobot:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            task_file = self.run_dir / "task_description.txt"
            task_file.write_text(task_description)

    def start_episode(self, episode_idx: int) -> None:
        self._episode_idx = episode_idx
        self._frame_idx = 0
        self._prev_obs = None
        self._prev_action = None

        if self.save_lerobot:
            ep_dir = self.run_dir / f"demo_{episode_idx:04d}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            self._current_episode_dir = ep_dir
            self._episode_buffers = _EpisodeBuffers()

    def record_step(
        self,
        obs: dict,
        action: np.ndarray,
        reward: float,
        done: bool,
        info: dict,
    ) -> None:
        """Call once per environment step."""
        ts = time.time()

        if self.save_pkl and self._prev_obs is not None:
            transition = dict(
                observations=self._prev_obs,
                next_observations=obs,
                actions=np.asarray(self._prev_action, dtype=np.float32),
                rewards=float(reward),
                masks=1.0 - float(done),
                dones=bool(done),
            )
            if "grasp_penalty" in info:
                transition["grasp_penalty"] = info["grasp_penalty"]
            self._pkl_transitions.append(transition)

        if self.save_lerobot and self._episode_buffers is not None:
            self._write_lerobot_step(obs, action, reward, done, ts)

        self._prev_obs = obs
        self._prev_action = action
        self._frame_idx += 1

    def end_episode(self, success: bool = False) -> None:
        if self.save_lerobot and self._episode_buffers is not None:
            self._flush_episode_to_disk(success)
        self._episode_buffers = None
        self._current_episode_dir = None

    def save_pkl(self, path: Path) -> None:
        """Flush accumulated transitions to a pkl file."""
        if not self._pkl_transitions:
            return
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self._pkl_transitions, f)
        self._pkl_transitions = []

    def _write_lerobot_step(
        self,
        obs: dict,
        action: np.ndarray,
        reward: float,
        done: bool,
        ts: float,
    ) -> None:
        buf = self._episode_buffers
        fi = self._frame_idx
        success_flag = 1 if reward > 0.5 else 0

        buf.frames_rows.append([ts, fi, success_flag, "wrist_camera.mp4", "side_camera.mp4"])

        state = obs.get("state", np.zeros(7))
        cartesian, gripper = _state_to_cartesian_and_gripper(state)
        pose_quat = _cartesian_to_quat(cartesian)

        # joint states are not in the HIL-SERL obs; write zeros
        buf.robot_rows.append([ts, fi, success_flag, ts] + [0.0]*21)

        # end_effector_pose
        buf.pose_rows.append(
            [ts, fi, success_flag, ts,
             *pose_quat[:3].tolist(),          # px, py, pz
             *pose_quat[3:].tolist()]           # qx, qy, qz, qw
        )

        # gripper_state
        buf.gripper_rows.append([ts, fi, success_flag, ts, gripper/2, gripper/2, gripper, ""])

        # camera frames
        images = obs.get("images", obs.get("image", {}))
        if isinstance(images, np.ndarray):
            images = {"view": images}
        img_list = list(images.values())
        wrist_frame = obs.get("wrist_image", img_list[0] if img_list else None)
        side_frame = img_list[1] if len(img_list) > 1 else (img_list[0] if img_list else None)

        if wrist_frame is not None:
            buf.wrist_frames.append(cv2.resize(wrist_frame, self.image_wh))
        if side_frame is not None:
            buf.side_frames.append(cv2.resize(side_frame, self.image_wh))

    def _flush_episode_to_disk(self, success: bool) -> None:
        buf = self._episode_buffers
        ep_dir = self._current_episode_dir
        w, h = self.image_wh

        # CSV headers
        _write_csv(ep_dir / "frames.csv",
            ["timestamp_sec", "frame_index", "success_flag", "wrist_video", "side_video"],
            buf.frames_rows)
        _write_csv(ep_dir / "robot_joint_states.csv",
            ["timestamp_sec", "frame_index", "success_flag", "source_stamp_sec",
             *[f"joint_{i+1}_pos" for i in range(7)],
             *[f"joint_{i+1}_vel" for i in range(7)],
             *[f"joint_{i+1}_eff" for i in range(7)]],
            buf.robot_rows)
        _write_csv(ep_dir / "end_effector_pose.csv",
            ["timestamp_sec", "frame_index", "success_flag", "source_stamp_sec",
             "px", "py", "pz", "qx", "qy", "qz", "qw"],
            buf.pose_rows)
        _write_csv(ep_dir / "gripper_state.csv",
            ["timestamp_sec", "frame_index", "success_flag", "source_stamp_sec",
             "finger_left", "finger_right", "gripper_width", "last_gripper_command"],
            buf.gripper_rows)
        _write_csv(ep_dir / "events.csv",
            ["timestamp_sec", "event", "detail", "success_flag"],
            buf.events_rows)

        # Videos
        _write_video(ep_dir / "wrist_camera.mp4", buf.wrist_frames, self.fps, (w, h))
        _write_video(ep_dir / "side_camera.mp4", buf.side_frames, self.fps, (w, h))

        # Metadata
        meta = {
            "task_description": self.task_description,
            "episode_index": self._episode_idx,
            "success": success,
            "num_frames": self._frame_idx,
            "collection_frequency_hz": self.fps,
            "source": "rl_rollout",
        }
        with open(ep_dir / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2)


def _write_csv(path: Path, header: list, rows: list) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _write_video(path: Path, frames: list, fps: float, wh: tuple[int, int]) -> None:
    if not frames:
        return
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(path), fourcc, fps, wh)
    for frame in frames:
        if frame.shape[:2] != (wh[1], wh[0]):
            frame = cv2.resize(frame, wh)
        vw.write(frame)
    vw.release()
