import os
from pathlib import Path

import numpy as np

from franka_env.envs.wrappers import (
    KeyboardSuccessWrapper,
    GripperCloseEnv,
    Quat2EulerWrapper,
    SpacemouseIntervention,
)
from franka_env.envs.relative_env import RelativeFrame
from franka_env.envs.franka_env import DefaultEnvConfig
from serl_launcher.wrappers.serl_obs_wrappers import SERLObsWrapper
from serl_launcher.wrappers.chunking import ChunkingWrapper

from experiments.config import DefaultTrainingConfig
from experiments.static_tube_insert.wrapper import USBEnv

REMA_OUT_DIR = Path(os.environ.get("REMA_OUT_DIR", "."))


class EnvConfig(DefaultEnvConfig):
    SERVER_URL: str = "http://127.0.0.1:5000/"
    # Pause after each gripper command; the ROS 2 gripper backend takes async goals.
    GRIPPER_SLEEP: float = 0.4
    INIT_GRIPPER_OPEN: bool = False
    GRIPPER_INIT_OPEN: bool = INIT_GRIPPER_OPEN
    # The pre-grasped tube holds the gripper wider than the default 0.05,
    # so widths up to this value count as closed.
    GRIPPER_CLOSED_THRESHOLD: float = 0.065
    RESET_BUFFER: float = 3.0
    # Rollout video recording.
    RECORD_VIDEO: bool = True
    RECORD_VIDEO_CAMERA = None  # or a RealSense dict to record from a dedicated camera
    RECORD_VIDEO_USE_CROP: bool = True
    RECORD_VIDEO_CROP = {}
    RECORD_VIDEO_DIR: str = os.environ.get(
        "REMA_VIDEO_DIR",
        str(REMA_OUT_DIR / "videos"),
    )
    RECORD_VIDEO_FPS: int = 10
    RECORD_VIDEO_PREFIX: str = "static_tube_insert"
    REALSENSE_CAMERAS = {
        "third_view": {
            "serial_number": "THIRD_VIEW_SERIAL",  # find with rs-enumerate-devices
            "dim": (1280, 720),
            "exposure": 10500,
        },
        "wrist_view": {
            "serial_number": "WRIST_VIEW_SERIAL",
            "dim": (1280, 720),
            "exposure": 10500,
        },
    }
    
    IMAGE_CROP = {
        "third_view": lambda img: img[0:450, 450:850],
        "wrist_view": lambda img: img[-300:, 550:850],
    }
    RESET_POSE = np.array([0.45, -0.08, 0.28, np.pi, 0, -0])
    ACTION_SCALE = np.array([0.04, 0.3, 1])
    RANDOM_RESET = True
    DISPLAY_IMAGE = os.environ.get("REMA_DISPLAY_IMAGE", "1") not in {
        "0",
        "false",
        "False",
    }
    RANDOM_XY_RANGE = 0.01
    RANDOM_RZ_RANGE = 0.1
    ABS_POSE_LIMIT_HIGH = RESET_POSE + np.array([0.10, 0.20, 0.02, 0.03, 0.03, 0.2])
    ABS_POSE_LIMIT_LOW = RESET_POSE - np.array([0.03, 0.02, 0.1, 0.03, 0.03, 0.2])
    COMPLIANCE_PARAM = {
        "translational_stiffness": 1500,
        "translational_damping": 89,
        "rotational_stiffness": 150,
        "rotational_damping": 7,
        "translational_Ki": 0,
        "translational_clip_x": 0.006,
        "translational_clip_y": 0.0059,
        "translational_clip_z": 0.0055,
        "translational_clip_neg_x": 0.005,
        "translational_clip_neg_y": 0.005,
        "translational_clip_neg_z": 0.0055,
        "rotational_clip_x": 0.02,
        "rotational_clip_y": 0.02,
        "rotational_clip_z": 0.015,
        "rotational_clip_neg_x": 0.02,
        "rotational_clip_neg_y": 0.02,
        "rotational_clip_neg_z": 0.015,
        "rotational_Ki": 0,
    }
    PRECISION_PARAM = {
        "translational_stiffness": 2000,
        "translational_damping": 89,
        "rotational_stiffness": 150,
        "rotational_damping": 7,
        "translational_Ki": 0.0,
        "translational_clip_x": 0.01,
        "translational_clip_y": 0.01,
        "translational_clip_z": 0.01,
        "translational_clip_neg_x": 0.01,
        "translational_clip_neg_y": 0.01,
        "translational_clip_neg_z": 0.01,
        "rotational_clip_x": 0.03,
        "rotational_clip_y": 0.03,
        "rotational_clip_z": 0.03,
        "rotational_clip_neg_x": 0.03,
        "rotational_clip_neg_y": 0.03,
        "rotational_clip_neg_z": 0.03,
        "rotational_Ki": 0.0,
    }
    MAX_EPISODE_LENGTH = 250


class TrainConfig(DefaultTrainingConfig):
    image_keys = ["third_view","wrist_view"]
    classifier_keys = ["third_view"]
    proprio_keys = ["tcp_pose", "tcp_vel", "tcp_force", "tcp_torque", "gripper_pose"]
    checkpoint_period = 2000
    cta_ratio = 2
    random_steps = 0
    discount = 0.98
    buffer_period = 0
    save_buffer_every_trajectory = True
    encoder_type = "resnet-pretrained"
    setup_mode = "single-arm-fixed-gripper"
    manual_success_label = True
    INIT_GRIPPER_OPEN = EnvConfig.INIT_GRIPPER_OPEN

    def get_environment(self, fake_env=False, save_video=False, classifier=False):
        env = USBEnv(
            fake_env=fake_env,
            save_video=save_video,
            config=self.configure_env(EnvConfig()),
            hz=float(os.environ.get("REMA_ACTOR_HZ", "10")),
        )
        if not fake_env:
            env = SpacemouseIntervention(env)
        env = GripperCloseEnv(env)
        env = RelativeFrame(env)
        env = Quat2EulerWrapper(env)
        env = SERLObsWrapper(env, proprio_keys=self.proprio_keys)
        env = ChunkingWrapper(env, obs_horizon=1, act_exec_horizon=None)

        # Success is labeled with the keyboard instead of a reward classifier.
        if classifier and not fake_env:
            env = KeyboardSuccessWrapper(env)

        return env
