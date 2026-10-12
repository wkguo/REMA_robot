import os
from pathlib import Path

import numpy as np

from franka_env.envs.wrappers import (
    KeyboardSuccessWrapper,
    Quat2EulerWrapper,
    SpacemouseIntervention,
)
from franka_env.envs.relative_env import RelativeFrame
from franka_env.envs.franka_env import DefaultEnvConfig
from serl_launcher.wrappers.serl_obs_wrappers import SERLObsWrapper
from serl_launcher.wrappers.chunking import ChunkingWrapper

from experiments.config import DefaultTrainingConfig
from experiments.fold_towel.wrapper import USBEnv, GripperPenaltyWrapper

REMA_OUT_DIR = Path(os.environ.get("REMA_OUT_DIR", "."))


class EnvConfig(DefaultEnvConfig):
    SERVER_URL: str = "http://127.0.0.1:5000/"
    # Pause after each gripper command; the ROS 2 gripper backend takes async goals.
    GRIPPER_SLEEP: float = 0.4
    INIT_GRIPPER_OPEN: bool = True
    GRIPPER_INIT_OPEN: bool = INIT_GRIPPER_OPEN
    RESET_BUFFER: float = 5.0
    # Gripper open/close is an atomic event: one logged action, then the actor
    # waits until the gripper reaches the target.
    LABEL_DIRECT_GRIPPER_UNTIL_REACHED: bool = False
    DIRECT_GRIPPER_LABEL_STEPS: int = 1
    DIRECT_GRIPPER_CLOSE_THRESHOLD: float = 0.12
    DIRECT_GRIPPER_OPEN_THRESHOLD: float = 0.90
    BLOCK_ARM_DURING_DIRECT_GRIPPER: bool = True

    # Set RECORD_VIDEO=True to save the full rollout from the dedicated camera below.
    RECORD_VIDEO: bool = True
    RECORD_VIDEO_CAMERA = None  # or a RealSense dict to record from a dedicated camera
    RECORD_VIDEO_USE_CROP: bool = True
    RECORD_VIDEO_CROP = {}
    RECORD_VIDEO_DIR: str = os.environ.get(
        "REMA_VIDEO_DIR",
        str(REMA_OUT_DIR / "videos"),
    )
    RECORD_VIDEO_FPS: int = 10
    RECORD_VIDEO_PREFIX: str = "fold_towel"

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
        "third_view": lambda img: img[0:450, 400:900],
        "wrist_view": lambda img: img[-350:, 510:890],
    }
     
    RESET_POSE = np.array([0.53, -0.20, 0.30, np.pi, 0, -0])
    ACTION_SCALE = np.array([0.1, 0.5, 1])
    RANDOM_RESET = False
    DISPLAY_IMAGE = os.environ.get("REMA_DISPLAY_IMAGE", "1") not in {
        "0",
        "false",
        "False",
    }
    RANDOM_XY_RANGE = 0.02
    RANDOM_RZ_RANGE = 0.05
    ABS_POSE_LIMIT_HIGH = RESET_POSE + np.array([0.02, 0.33, 0.02, 0.3, 0.03, 0.03])
    ABS_POSE_LIMIT_LOW = RESET_POSE - np.array([0.02, 0.02, 0.11, 0.3, 0.03, 0.03])
    COMPLIANCE_PARAM = {
        "translational_stiffness": 1000,
        "translational_damping": 89,
        "rotational_stiffness": 150,
        "rotational_damping": 7,
        "translational_Ki": 0,
        "translational_clip_x": 0.01,
        "translational_clip_y": 0.01,
        "translational_clip_z": 0.008,
        "translational_clip_neg_x": 0.01,
        "translational_clip_neg_y": 0.01,
        "translational_clip_neg_z": 0.008,
        "rotational_clip_x": 0.02,
        "rotational_clip_y": 0.02,
        "rotational_clip_z": 0.015,
        "rotational_clip_neg_x": 0.02,
        "rotational_clip_neg_y": 0.02,
        "rotational_clip_neg_z": 0.015,
        "rotational_Ki": 0,
    }
    PRECISION_PARAM = {
        "translational_stiffness": 1000,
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
    proprio_keys = ["tcp_pose", "tcp_vel", "gripper_pose"]
    checkpoint_period = 2000
    cta_ratio = 2
    random_steps = 0
    discount = 0.98
    buffer_period = 1000
    encoder_type = "resnet-pretrained"
    setup_mode = "single-arm-learned-gripper"
    manual_success_label = True
    INIT_GRIPPER_OPEN = EnvConfig.INIT_GRIPPER_OPEN
    gripper_penalty = -0.02
    gripper_penalty_closed_threshold = EnvConfig.DIRECT_GRIPPER_CLOSE_THRESHOLD
    gripper_penalty_open_threshold = EnvConfig.DIRECT_GRIPPER_OPEN_THRESHOLD
    reset_gripper_noop_steps = 8
    atomic_gripper_actions = True
    atomic_gripper_close_threshold = EnvConfig.DIRECT_GRIPPER_CLOSE_THRESHOLD
    atomic_gripper_open_threshold = 0.95
    atomic_gripper_timeout_s = 4.0
    atomic_gripper_poll_s = 0.05
    atomic_gripper_video_period_s = 0.1
    log_gripper_debug = True

    def get_environment(self, fake_env=False, save_video=False, classifier=False):
        env = USBEnv(
            fake_env=fake_env,
            save_video=save_video,
            config=self.configure_env(EnvConfig()),
            hz=float(os.environ.get("REMA_ACTOR_HZ", "10")),
        )
        if not fake_env:
            env = SpacemouseIntervention(env)
        env = RelativeFrame(env)
        env = Quat2EulerWrapper(env)
        env = SERLObsWrapper(env, proprio_keys=self.proprio_keys)
        env = ChunkingWrapper(env, obs_horizon=1, act_exec_horizon=None)

        # Success is labeled with the keyboard instead of a reward classifier.
        if classifier and not fake_env:
            env = KeyboardSuccessWrapper(env)

        env = GripperPenaltyWrapper(
            env,
            penalty=self.gripper_penalty,
            closed_threshold=self.gripper_penalty_closed_threshold,
            open_threshold=self.gripper_penalty_open_threshold,
        )
        return env
