"""HIL-SERL actor/learner loop with REMA episode-level reward relabeling.

The loop follows hil-serl's `examples/train_rlpd.py`. The differences are the
`rema_*` flags, the end-of-episode relabeling in `actor()`, and a few FR3 /
Robotiq additions (atomic gripper events, time-based checkpoints, episode log).
Pass `--nouse_rema` to run the plain HIL-SERL (RLPD) baseline.
"""

import glob
import json
import time
import jax
import jax.numpy as jnp
import numpy as np
import tqdm
from absl import app, flags
from flax.training import checkpoints
import os
import copy
import pickle as pkl
from datetime import datetime
from gymnasium.wrappers.record_episode_statistics import RecordEpisodeStatistics

from serl_launcher.agents.continuous.sac import SACAgent
from serl_launcher.agents.continuous.sac_hybrid_single import SACAgentHybridSingleArm
from serl_launcher.agents.continuous.sac_hybrid_dual import SACAgentHybridDualArm
from serl_launcher.utils.timer_utils import Timer
from serl_launcher.utils.train_utils import concat_batches

from agentlace.trainer import TrainerServer, TrainerClient
from agentlace.data.data_store import QueuedDataStore

from serl_launcher.utils.launcher import (
    make_sac_pixel_agent,
    make_sac_pixel_agent_hybrid_single_arm,
    make_sac_pixel_agent_hybrid_dual_arm,
    make_trainer_config,
    make_wandb_logger,
)
from serl_launcher.data.data_store import MemoryEfficientReplayBufferDataStore
from serl_launcher.utils.gripper_action_utils import repair_logged_gripper_action
from serl_launcher.utils.intervention_stats import InterventionRatioTracker

from experiments.mappings import CONFIG_MAPPING
from serl_launcher.utils.rollout_writer import RolloutWriter

FLAGS = flags.FLAGS

flags.DEFINE_string("exp_name", None, "Name of experiment corresponding to folder.")
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_boolean("learner", False, "Whether this is a learner.")
flags.DEFINE_boolean("actor", False, "Whether this is an actor.")
flags.DEFINE_string("ip", "localhost", "IP address of the learner.")
flags.DEFINE_multi_string("demo_path", None, "Path to the demo data.")
flags.DEFINE_string("checkpoint_path", None, "Path to save checkpoints.")
flags.DEFINE_boolean(
    "resume_training",
    True,
    "Whether to resume from an existing checkpoint/buffer directory. "
    "If False and checkpoint_path already exists, a fresh sibling run directory "
    "with a timestamp suffix will be created automatically.",
)
flags.DEFINE_boolean(
    "fresh_run_in_place",
    False,
    "When --noresume_training is set, use checkpoint_path directly even if it "
    "already exists. This is useful when a learner and actor need to share a "
    "new run directory. Existing checkpoints and replay buffers are not loaded.",
)
flags.DEFINE_integer("eval_checkpoint_step", 0, "Step to evaluate the checkpoint.")
flags.DEFINE_integer("eval_n_trajs", 0, "Number of trajectories to evaluate.")
flags.DEFINE_boolean("save_video", False, "Save video.")
flags.DEFINE_string(
    "wandb_project",
    "rema-franka",
    "Weights & Biases project name.",
)
flags.DEFINE_string(
    "wandb_entity",
    None,
    "Weights & Biases team/entity name.",
)

flags.DEFINE_boolean(
    "debug", False, "Debug mode."
)  # debug mode will disable wandb logging

flags.DEFINE_boolean(
    "save_lerobot_format", False,
    "Also save rollout data as CSV+MP4 (lerobot format) alongside .pkl files."
)
flags.DEFINE_integer(
    "time_checkpoint_interval_sec",
    0,
    "If > 0, also save learner checkpoints every N wall-clock seconds "
    "under checkpoint_path/time_checkpoints/.",
)
flags.DEFINE_boolean(
    "debug_spacemouse",
    False,
    "Print SpaceMouse/gripper debug info in the actor terminal.",
)
flags.DEFINE_integer(
    "debug_every",
    50,
    "Print debug info every N actor steps when --debug_spacemouse is enabled.",
)
flags.DEFINE_boolean("use_rema", True, "Enable REMA episode-level reward relabeling.")
flags.DEFINE_string("rema_memory_path", "", "Path to REMA spectral memory pickle.")
flags.DEFINE_float("rema_threshold_margin", 3.0, "REMA threshold margin.")
flags.DEFINE_integer("rema_update_interval", 20, "Successful episodes per REMA memory update.")
flags.DEFINE_float("rema_ema_alpha", 0.4, "REMA memory EMA alpha.")
flags.DEFINE_float("rema_calibrate_value", 0.01, "Negative reward epsilon for off-manifold failures.")
flags.DEFINE_boolean("rema_if_discard", False, "Ablation/debug: discard off-manifold failures.")
flags.DEFINE_boolean("rema_save_memory", True, "Save REMA memory after online EMA updates.")
flags.DEFINE_string("rema_tcp_pose_key", "tcp_pose", "Key for TCP pose in original_state_obs.")
flags.DEFINE_string("rema_gripper_pose_key", "gripper_pose", "Key for gripper pose in original_state_obs.")
flags.DEFINE_enum(
    "rema_quat_order",
    "xyzw",
    ["xyzw", "wxyz"],
    "Quaternion order in HIL-SERL tcp_pose before conversion to REMA's xyzw layout.",
)
flags.DEFINE_enum(
    "rema_prop_mode",
    "auto",
    ["auto", "tcp", "tcp_gripper"],
    "REMA proprioceptive layout. auto drops gripper for fixed-gripper setup modes.",
)
flags.DEFINE_boolean(
    "rema_relabel_intervention_buffer",
    False,
    "Also apply REMA relabeled rewards to intervention/demo buffer transitions.",
)
flags.DEFINE_string(
    "rema_episode_log_path",
    "",
    "JSONL path for per-episode REMA relabel decisions. Defaults to "
    "<checkpoint_path>/rema_episode_log.jsonl.",
)


devices = jax.local_devices()
num_devices = len(devices)
sharding = jax.sharding.PositionalSharding(devices)


def print_green(x):
    return print("\033[92m {}\033[00m".format(x))


def _resolve_checkpoint_path(checkpoint_path: str | None) -> str | None:
    if checkpoint_path is None:
        return None

    resolved = os.path.abspath(checkpoint_path)
    if FLAGS.resume_training:
        return resolved

    if FLAGS.fresh_run_in_place:
        os.makedirs(resolved, exist_ok=True)
        print_green(
            "resume_training=False and fresh_run_in_place=True; "
            f"starting fresh at {resolved} without loading old checkpoint/buffer data"
        )
        return resolved

    if os.path.isdir(resolved) and os.listdir(resolved):
        suffix = datetime.now().strftime("%Y%m%d_%H%M%S")
        fresh_path = f"{resolved}_fresh_{suffix}"
        os.makedirs(fresh_path, exist_ok=True)
        print_green(
            "resume_training=False, starting a fresh run at "
            f"{fresh_path}"
        )
        return fresh_path

    os.makedirs(resolved, exist_ok=True)
    print_green(
        "resume_training=False, checkpoint directory is empty; "
        f"starting fresh at {resolved}"
    )
    return resolved


def _format_array(value):
    return np.array2string(np.asarray(value), precision=4, suppress_small=True)


def _extract_gripper_pose(info, obs):
    original_state = info.get("original_state_obs", {})
    if isinstance(original_state, dict) and "gripper_pose" in original_state:
        return np.asarray(original_state["gripper_pose"])
    if isinstance(obs, dict) and "state" in obs:
        state = np.asarray(obs["state"])
        if state.size > 0:
            return np.asarray([state.reshape(-1)[0]])
    return None


def _unwrap_env(env):
    current = env
    seen = set()
    while hasattr(current, "env") and id(current) not in seen:
        seen.add(id(current))
        current = current.env
    return current


def _maybe_float(value):
    if value is None:
        return None
    try:
        arr = np.asarray(value)
        if arr.size == 0:
            return None
        return float(arr.reshape(-1)[0])
    except (TypeError, ValueError):
        return None


def _atomic_gripper_target(action):
    arr = np.asarray(action).reshape(-1)
    if arr.size == 0:
        return None
    gripper = float(arr[-1])
    if gripper <= -0.5:
        return -1.0
    if gripper >= 0.5:
        return 1.0
    return None


def _zero_arm_for_gripper_action(action):
    action = np.array(action, copy=True)
    arr = action.reshape(-1)
    if arr.size >= 7:
        arr[:6] = 0.0
    return action


def _update_base_robot_state(env):
    base_env = _unwrap_env(env)
    updater = getattr(base_env, "_update_currpos", None)
    if not callable(updater):
        updater = getattr(base_env, "update_currpos", None)
    if callable(updater):
        updater()
    return base_env


def _current_gripper_pos(env):
    base_env = _update_base_robot_state(env)
    return _maybe_float(getattr(base_env, "curr_gripper_pos", None))


def _gripper_target_reached(position, target, close_threshold, open_threshold):
    if position is None:
        return False
    if target <= -0.5:
        return position <= close_threshold
    if target >= 0.5:
        return position >= open_threshold
    return True


def _atomic_gripper_thresholds():
    close_threshold = float(
        getattr(
            config,
            "atomic_gripper_close_threshold",
            getattr(config, "gripper_penalty_closed_threshold", 0.12),
        )
    )
    open_threshold = float(
        getattr(
            config,
            "atomic_gripper_open_threshold",
            getattr(config, "gripper_penalty_open_threshold", 0.95),
        )
    )
    return close_threshold, open_threshold


def _capture_atomic_gripper_video_frame(env):
    base_env = _unwrap_env(env)
    if not bool(getattr(base_env, "save_video", False)):
        return False
    if not bool(getattr(base_env, "_recording_enabled", False)):
        return False
    capture = getattr(base_env, "_capture_recording_frame", None)
    if callable(capture):
        return capture() is not None
    return False


def _refresh_wrapped_observation(env):
    base_env = _update_base_robot_state(env)
    get_obs = getattr(base_env, "_get_obs", None)
    if not callable(get_obs):
        return None
    obs = get_obs()

    wrappers = []
    current = env
    seen = set()
    while hasattr(current, "env") and id(current) not in seen:
        wrappers.append(current)
        seen.add(id(current))
        current = current.env

    for wrapper in reversed(wrappers):
        cls_name = wrapper.__class__.__name__
        if cls_name == "RelativeFrame":
            obs = wrapper.transform_observation(obs)
        elif cls_name in {"Quat2EulerWrapper", "Quat2R2Wrapper", "DualQuat2EulerWrapper", "SERLObsWrapper"}:
            obs = wrapper.observation(obs)
        elif cls_name == "ChunkingWrapper":
            wrapper.current_obs.append(obs)
            obs = {
                key: np.stack([item[key] for item in wrapper.current_obs])
                for key in obs
            }
        elif hasattr(wrapper, "last_gripper_pos") and isinstance(obs, dict):
            gripper = _extract_gripper_pose({}, obs)
            if gripper is not None:
                wrapper.last_gripper_pos = float(np.asarray(gripper).reshape(-1)[0])
    return obs


def _wait_for_atomic_gripper(env, target):
    close_threshold, open_threshold = _atomic_gripper_thresholds()
    timeout_s = float(getattr(config, "atomic_gripper_timeout_s", 4.0))
    poll_s = float(getattr(config, "atomic_gripper_poll_s", 0.05))
    video_period_s = float(getattr(config, "atomic_gripper_video_period_s", 0.1))

    start = time.time()
    last_video_time = 0.0
    frames = 0
    final_pos = None
    success = False
    while True:
        final_pos = _current_gripper_pos(env)
        success = _gripper_target_reached(
            final_pos, target, close_threshold, open_threshold
        )
        if success:
            break

        now = time.time()
        if video_period_s <= 0 or now - last_video_time >= video_period_s:
            frames += int(_capture_atomic_gripper_video_frame(env))
            last_video_time = now

        if now - start >= timeout_s:
            break
        time.sleep(max(0.01, poll_s))

    final_obs = _refresh_wrapped_observation(env)
    return {
        "atomic_gripper_target": float(target),
        "atomic_gripper_wait_success": bool(success),
        "atomic_gripper_wait_s": time.time() - start,
        "atomic_gripper_final_pos": final_pos,
        "atomic_gripper_video_frames": frames,
    }, final_obs


def _reward_scalar(value) -> float:
    arr = np.asarray(value)
    if arr.size == 0:
        return 0.0
    return float(arr.reshape(-1)[0])


def _episode_success(info: dict, reward) -> bool:
    if isinstance(info, dict) and "succeed" in info:
        return bool(info["succeed"])
    return _reward_scalar(reward) > 0.5


def _set_video_outcome(env, info: dict, reward, tag: str | None = None) -> None:
    setter = getattr(_unwrap_env(env), "set_video_outcome", None)
    if callable(setter):
        setter(_episode_success(info, reward), tag=tag)


def _flush_video_recording(env) -> None:
    saver = getattr(_unwrap_env(env), "save_video_recording", None)
    if callable(saver):
        saver()


def _make_rema_components():
    if not FLAGS.use_rema:
        return None, None
    from serl_launcher.rema import (
        HilserlPropExtractor,
        RemaRelabeler,
        TrajectoryEvaluator,
    )

    if not FLAGS.rema_memory_path:
        raise ValueError("--use_rema requires --rema_memory_path")
    if not os.path.exists(FLAGS.rema_memory_path):
        raise FileNotFoundError(f"REMA memory not found: {FLAGS.rema_memory_path}")

    evaluator = TrajectoryEvaluator(
        memory_path=FLAGS.rema_memory_path,
        threshold_margin=FLAGS.rema_threshold_margin,
    )
    save_dir = None
    if FLAGS.rema_save_memory:
        save_dir = os.path.join(FLAGS.checkpoint_path or ".", "rema_memories")
    include_gripper = _rema_include_gripper()
    relabeler = RemaRelabeler(
        evaluator=evaluator,
        update_interval=FLAGS.rema_update_interval,
        ema_alpha=FLAGS.rema_ema_alpha,
        calibrate_value=FLAGS.rema_calibrate_value,
        if_discard=FLAGS.rema_if_discard,
        save_dir=save_dir,
    )
    extractor = HilserlPropExtractor(
        tcp_pose_key=FLAGS.rema_tcp_pose_key,
        gripper_pose_key=FLAGS.rema_gripper_pose_key,
        quat_order=FLAGS.rema_quat_order,
        include_gripper=include_gripper,
    )
    prop_dim = 9 if include_gripper else 7
    print_green(
        "REMA prop extractor: "
        f"quat_order={FLAGS.rema_quat_order}, "
        f"include_gripper={include_gripper}, prop_dim={prop_dim}"
    )
    return relabeler, extractor


def _rema_include_gripper() -> bool:
    if FLAGS.rema_prop_mode == "tcp":
        return False
    if FLAGS.rema_prop_mode == "tcp_gripper":
        return True
    setup_mode = getattr(config, "setup_mode", "")
    return setup_mode not in ("single-arm-fixed-gripper", "dual-arm-fixed-gripper")


def _rema_stats(outcome) -> dict:
    relabeled = outcome.relabel_reward is not None
    return {
        "rema/dct_distance": outcome.distance,
        "rema/is_good": float(outcome.is_good),
        "rema/relabel": float(relabeled),
        "rema/discard": float(outcome.discarded),
        "rema/threshold": outcome.info.get("threshold", float("nan")),
        "rema/memory_updates": outcome.info.get("memory_updates", 0),
        "rema/success_buffer_size": outcome.info.get("success_buffer_size", 0),
    }


def _finite_float_or_none(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(value):
        return None
    return value


def _rema_decision_label(outcome) -> str:
    if outcome.success:
        return "success_keep_original_reward"
    if outcome.discarded:
        return "failure_off_manifold_discarded"
    if outcome.relabel_reward == 0.0:
        return "failure_on_manifold_relabel_zero"
    if outcome.relabel_reward is not None:
        return "failure_off_manifold_negative_reward"
    return "no_relabel"


def _format_rema_float(value, precision: int = 4) -> str:
    value = _finite_float_or_none(value)
    if value is None:
        return "nan"
    return f"{value:.{precision}f}"


def _print_rema_episode_summary(
    *,
    episode_index: int,
    end_step: int,
    episode_return: float,
    transition_count: int,
    prop_count: int,
    written_transition_count: int,
    outcome,
    elapsed_sec: float,
) -> None:
    relabeled = outcome.relabel_reward is not None
    relabel_reward = (
        _format_rema_float(outcome.relabel_reward)
        if outcome.relabel_reward is not None
        else "None"
    )
    print(
        "[REMA] "
        f"episode={episode_index} "
        f"end_step={end_step} "
        f"return={_format_rema_float(episode_return)} "
        f"success={bool(outcome.success)} "
        f"decision={_rema_decision_label(outcome)} "
        f"dct_distance={_format_rema_float(outcome.distance)} "
        f"threshold={_format_rema_float(outcome.info.get('threshold'))} "
        f"is_good={bool(outcome.is_good)} "
        f"relabeled={relabeled} "
        f"relabel_reward={relabel_reward} "
        f"discarded={bool(outcome.discarded)} "
        f"transitions={transition_count} "
        f"props={prop_count} "
        f"written={written_transition_count} "
        f"memory_updates={int(outcome.info.get('memory_updates', 0))} "
        f"success_buffer_size={int(outcome.info.get('success_buffer_size', 0))} "
        f"rema_time_ms={elapsed_sec * 1000.0:.2f}",
        flush=True,
    )


def _rema_video_tag(outcome) -> str | None:
    if outcome.success:
        return None
    if outcome.relabel_reward == 0.0 and outcome.is_good and not outcome.discarded:
        return "REMA-True"
    return None


def _resolve_rema_episode_log_path() -> str | None:
    if not FLAGS.use_rema:
        return None
    if FLAGS.rema_episode_log_path:
        path = os.path.abspath(FLAGS.rema_episode_log_path)
    else:
        if FLAGS.checkpoint_path is None:
            return None
        path = os.path.join(
            os.path.abspath(FLAGS.checkpoint_path),
            "rema_episode_log.jsonl",
        )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _append_jsonl(path: str | None, payload: dict) -> None:
    if path is None:
        return
    with open(path, "a") as f:
        json.dump(payload, f, default=_json_default, sort_keys=True)
        f.write("\n")


def _write_rema_episode_log(
    path: str | None,
    episode_index: int,
    end_step: int,
    episode_return: float,
    intervention_count: int,
    intervention_steps: int,
    transition_count: int,
    prop_count: int,
    written_transition_count: int,
    success: bool,
    outcome,
) -> None:
    relabeled = outcome.relabel_reward is not None
    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "episode_index": int(episode_index),
        "end_step": int(end_step),
        "episode_return": _finite_float_or_none(episode_return),
        "success": bool(success),
        "decision": _rema_decision_label(outcome),
        "relabeled": bool(relabeled),
        "relabel_reward": (
            _finite_float_or_none(outcome.relabel_reward)
            if outcome.relabel_reward is not None
            else None
        ),
        "discarded": bool(outcome.discarded),
        "dct_distance": _finite_float_or_none(outcome.distance),
        "is_good": bool(outcome.is_good),
        "threshold": _finite_float_or_none(outcome.info.get("threshold")),
        "memory_updates": int(outcome.info.get("memory_updates", 0)),
        "success_buffer_size": int(outcome.info.get("success_buffer_size", 0)),
        "transition_count": int(transition_count),
        "prop_count": int(prop_count),
        "written_transition_count": int(written_transition_count),
        "intervention_count": int(intervention_count),
        "intervention_steps": int(intervention_steps),
        "intervention_ratio": (
            float(intervention_steps) / float(transition_count)
            if transition_count > 0
            else 0.0
        ),
        "rema_memory_path": FLAGS.rema_memory_path,
        "rema_threshold_margin": float(FLAGS.rema_threshold_margin),
        "rema_calibrate_value": float(FLAGS.rema_calibrate_value),
        "rema_if_discard": bool(FLAGS.rema_if_discard),
        "rema_quat_order": FLAGS.rema_quat_order,
        "rema_prop_mode": FLAGS.rema_prop_mode,
        "rema_include_gripper": bool(_rema_include_gripper()),
        "rema_relabel_intervention_buffer": bool(
            FLAGS.rema_relabel_intervention_buffer
        ),
    }
    _append_jsonl(path, payload)


def save_time_checkpoint(base_checkpoint_path: str, agent_state, step: int) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = os.path.join(
        os.path.abspath(base_checkpoint_path),
        "time_checkpoints",
        f"{timestamp}_step_{step}",
    )
    os.makedirs(save_dir, exist_ok=True)
    checkpoints.save_checkpoint(
        save_dir,
        agent_state,
        step=step,
        keep=1,
        overwrite=True,
    )
    metadata = {
        "timestamp": timestamp,
        "step": int(step),
    }
    with open(os.path.join(save_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)
    return save_dir


def save_actor_trajectory_buffers(
    checkpoint_path: str,
    episode: int,
    end_step: int,
    transitions: list,
    demo_transitions: list,
) -> None:
    if not transitions:
        return

    buffer_path = os.path.join(checkpoint_path, "buffer")
    demo_buffer_path = os.path.join(checkpoint_path, "demo_buffer")
    os.makedirs(buffer_path, exist_ok=True)
    os.makedirs(demo_buffer_path, exist_ok=True)

    filename = f"trajectory_{episode:06d}_step_{end_step}.pkl"
    with open(os.path.join(buffer_path, filename), "wb") as f:
        pkl.dump(transitions, f)

    if demo_transitions:
        with open(os.path.join(demo_buffer_path, filename), "wb") as f:
            pkl.dump(demo_transitions, f)


def _parse_transition_step(path: str) -> int | None:
    basename = os.path.basename(path)
    if basename.startswith("transitions_") and basename.endswith(".pkl"):
        try:
            return int(basename[len("transitions_"):-len(".pkl")])
        except ValueError:
            return None
    if basename.startswith("trajectory_") and basename.endswith(".pkl"):
        step_text = basename[:-len(".pkl")].rsplit("_step_", 1)[-1]
        try:
            return int(step_text)
        except ValueError:
            return None
    return None


def _latest_buffer_step(checkpoint_path: str) -> int | None:
    if not checkpoint_path:
        return None
    pattern = os.path.join(checkpoint_path, "buffer", "*.pkl")
    steps = [
        step for step in
        (_parse_transition_step(path) for path in glob.glob(pattern))
        if step is not None
    ]
    if not steps:
        return None
    return max(steps)


def _latest_checkpoint_step(checkpoint_path: str) -> int | None:
    if not checkpoint_path:
        return None
    latest_ckpt = checkpoints.latest_checkpoint(os.path.abspath(checkpoint_path))
    if not latest_ckpt:
        return None
    basename = os.path.basename(latest_ckpt)
    if not basename.startswith("checkpoint_"):
        return None
    try:
        return int(basename[len("checkpoint_"):])
    except ValueError:
        return None


def _resume_start_step(checkpoint_path: str, prefer_buffer: bool = False) -> int:
    latest_buffer_step = _latest_buffer_step(checkpoint_path)
    latest_ckpt_step = _latest_checkpoint_step(checkpoint_path)

    if prefer_buffer and latest_buffer_step is not None:
        candidates = [latest_buffer_step]
        if latest_ckpt_step is not None:
            candidates.append(latest_ckpt_step)
        return max(candidates) + 1

    candidates = [step for step in (latest_buffer_step, latest_ckpt_step) if step is not None]
    if not candidates:
        return 0
    return max(candidates) + 1


def _start_step(checkpoint_path: str, prefer_buffer: bool = False) -> int:
    if not FLAGS.resume_training:
        return 0
    return _resume_start_step(checkpoint_path, prefer_buffer=prefer_buffer)


def _parse_trajectory_episode(path: str) -> int | None:
    basename = os.path.basename(path)
    if not (basename.startswith("trajectory_") and basename.endswith(".pkl")):
        return None
    episode_text = basename[len("trajectory_"):].split("_step_", 1)[0]
    try:
        return int(episode_text)
    except ValueError:
        return None


def _parse_lerobot_demo_episode(path: str) -> int | None:
    basename = os.path.basename(path)
    if not basename.startswith("demo_"):
        return None
    try:
        return int(basename[len("demo_"):])
    except ValueError:
        return None


def _latest_rema_log_episode(path: str | None) -> int | None:
    if not path or not os.path.exists(path):
        return None

    latest = None
    with open(path, "r") as f:
        for line in f:
            try:
                episode_index = json.loads(line).get("episode_index")
            except json.JSONDecodeError:
                continue
            if episode_index is None:
                continue
            try:
                episode_index = int(episode_index)
            except (TypeError, ValueError):
                continue
            latest = episode_index if latest is None else max(latest, episode_index)
    return latest


def _resume_actor_episode_count(
    checkpoint_path: str | None,
    rema_episode_log_path: str | None,
) -> int:
    if not FLAGS.resume_training or not checkpoint_path:
        return 0

    episode_indices = []
    for pattern in (
        os.path.join(checkpoint_path, "buffer", "trajectory_*.pkl"),
        os.path.join(checkpoint_path, "demo_buffer", "trajectory_*.pkl"),
    ):
        episode_indices.extend(
            index
            for index in (_parse_trajectory_episode(path) for path in glob.glob(pattern))
            if index is not None
        )

    lerobot_pattern = os.path.join(checkpoint_path, "lerobot_raw", "demo_*")
    episode_indices.extend(
        index
        for index in (
            _parse_lerobot_demo_episode(path) for path in glob.glob(lerobot_pattern)
        )
        if index is not None
    )

    latest_log_episode = _latest_rema_log_episode(rema_episode_log_path)
    if latest_log_episode is not None:
        episode_indices.append(latest_log_episode)

    if not episode_indices:
        return 0
    return max(episode_indices) + 1


##############################################################################


def actor(agent, data_store, intvn_data_store, env, sampling_rng):
    """
    This is the actor loop, which runs when "--actor" is set to True.
    """
    if FLAGS.eval_checkpoint_step:
        success_counter = 0
        time_list = []

        ckpt = checkpoints.restore_checkpoint(
            os.path.abspath(FLAGS.checkpoint_path),
            agent.state,
            step=FLAGS.eval_checkpoint_step,
        )
        agent = agent.replace(state=ckpt)

        for episode in range(FLAGS.eval_n_trajs):
            obs, _ = env.reset()
            done = False
            start_time = time.time()
            while not done:
                sampling_rng, key = jax.random.split(sampling_rng)
                actions = agent.sample_actions(
                    observations=jax.device_put(obs),
                    argmax=False,
                    seed=key
                )
                actions = np.asarray(jax.device_get(actions))

                next_obs, reward, done, truncated, info = env.step(actions)
                obs = next_obs

                if done:
                    _set_video_outcome(env, info, reward)
                    _flush_video_recording(env)
                    if reward:
                        dt = time.time() - start_time
                        time_list.append(dt)
                        print(dt)

                    success_counter += reward
                    print(reward)
                    print(f"{success_counter}/{episode + 1}")

        print(f"success rate: {success_counter / FLAGS.eval_n_trajs}")
        print(f"average time: {np.mean(time_list)}")
        return  # after done eval, return and exit
    
    start_step = _start_step(FLAGS.checkpoint_path)

    datastore_dict = {
        "actor_env": data_store,
        "actor_env_intvn": intvn_data_store,
    }

    client = TrainerClient(
        "actor_env",
        FLAGS.ip,
        make_trainer_config(),
        data_stores=datastore_dict,
        wait_for_server=True,
        timeout_ms=3000,
    )

    # Function to update the agent with new params
    def update_params(params):
        nonlocal agent
        agent = agent.replace(state=agent.state.replace(params=params))

    client.recv_network_callback(update_params)

    transitions = []
    demo_transitions = []
    save_buffer_every_trajectory = bool(
        getattr(config, "save_buffer_every_trajectory", False)
    )
    rema_relabeler, rema_prop_extractor = _make_rema_components()
    if FLAGS.use_rema:
        from serl_launcher.rema import EpisodeBuffer
        episode_buffer = EpisodeBuffer()
    else:
        episode_buffer = None
    rema_episode_log_path = _resolve_rema_episode_log_path()
    if rema_episode_log_path:
        print_green(f"writing REMA episode relabel log to: {rema_episode_log_path}")
    episode_intervention_indices = []

    obs, _ = env.reset()
    if FLAGS.use_rema:
        rema_prop_extractor.reset()
        episode_buffer.reset(obs)
    done = False

    # Optional lerobot-format rollout writer
    rollout_writer = None
    episode_count = _resume_actor_episode_count(
        FLAGS.checkpoint_path,
        rema_episode_log_path,
    )
    if episode_count > 0:
        print_green(f"resuming actor episode index from {episode_count}")
    if FLAGS.save_lerobot_format:
        rollout_writer = RolloutWriter(
            run_dir=os.path.join(FLAGS.checkpoint_path, "lerobot_raw"),
            task_description=getattr(config, "task_description", FLAGS.exp_name),
            save_pkl=False,   # pkl already handled below
            save_lerobot=True,
        )
        rollout_writer.start_episode(episode_count)

    # training loop
    timer = Timer()
    running_return = 0.0
    already_intervened = False
    intervention_count = 0
    intervention_steps = 0
    intervention_ratio_tracker = InterventionRatioTracker()
    episode_step = 0

    pbar = tqdm.tqdm(range(start_step, config.max_steps), dynamic_ncols=True)
    for step in pbar:
        timer.tick("total")

        with timer.context("sample_actions"):
            if step < config.random_steps:
                actions = env.action_space.sample()
            else:
                sampling_rng, key = jax.random.split(sampling_rng)
                actions = agent.sample_actions(
                    observations=jax.device_put(obs),
                    seed=key,
                    argmax=False,
                )
                actions = np.asarray(jax.device_get(actions))

        # Step environment
        with timer.context("step_env"):
            policy_action = np.array(actions, copy=True)
            reset_gripper_suppressed = False
            reset_gripper_suppressed_gripper = None
            reset_gripper_noop_steps = int(
                getattr(config, "reset_gripper_noop_steps", 0) or 0
            )
            if reset_gripper_noop_steps > 0 and episode_step < reset_gripper_noop_steps:
                action_view = np.asarray(actions).reshape(-1)
                if action_view.size > 0 and abs(float(action_view[-1])) > 0.5:
                    reset_gripper_suppressed = True
                    reset_gripper_suppressed_gripper = float(action_view[-1])
                    actions = np.array(actions, copy=True)
                    actions.reshape(-1)[-1] = 0.0
            atomic_gripper_target = None
            atomic_gripper_redundant_suppressed = False
            atomic_gripper_redundant_suppressed_gripper = None
            atomic_gripper_redundant_current_pos = None
            if bool(getattr(config, "atomic_gripper_actions", False)):
                atomic_gripper_target = _atomic_gripper_target(actions)
                if atomic_gripper_target is not None:
                    close_threshold, open_threshold = _atomic_gripper_thresholds()
                    current_gripper_pos = _maybe_float(
                        _extract_gripper_pose({}, obs)
                    )
                    if current_gripper_pos is None:
                        current_gripper_pos = _current_gripper_pos(env)
                    if _gripper_target_reached(
                        current_gripper_pos,
                        atomic_gripper_target,
                        close_threshold,
                        open_threshold,
                    ):
                        actions = np.array(actions, copy=True)
                        actions.reshape(-1)[-1] = 0.0
                        atomic_gripper_redundant_suppressed = True
                        atomic_gripper_redundant_suppressed_gripper = (
                            atomic_gripper_target
                        )
                        atomic_gripper_redundant_current_pos = current_gripper_pos
                        atomic_gripper_target = None
                    else:
                        actions = _zero_arm_for_gripper_action(actions)
            next_obs, reward, done, truncated, info = env.step(actions)
            if reset_gripper_suppressed:
                info["reset_gripper_suppressed"] = True
                info["reset_gripper_suppressed_gripper"] = (
                    reset_gripper_suppressed_gripper
                )
            if atomic_gripper_redundant_suppressed:
                info["atomic_gripper_redundant_suppressed"] = True
                info["atomic_gripper_redundant_suppressed_gripper"] = (
                    atomic_gripper_redundant_suppressed_gripper
                )
                info["atomic_gripper_redundant_current_pos"] = (
                    atomic_gripper_redundant_current_pos
                )
            direct_gripper_command = info.get("direct_gripper_command")
            intervene_action = info.get("intervene_action")
            if direct_gripper_command is not None:
                wait_gripper_target = _maybe_float(direct_gripper_command)
            elif intervene_action is not None:
                wait_gripper_target = _atomic_gripper_target(intervene_action)
                if (
                    atomic_gripper_target is not None
                    and wait_gripper_target != atomic_gripper_target
                ):
                    info["atomic_gripper_policy_target_overridden"] = True
                    info["atomic_gripper_policy_target_overridden_gripper"] = (
                        atomic_gripper_target
                    )
            else:
                wait_gripper_target = atomic_gripper_target
            if (
                bool(getattr(config, "atomic_gripper_actions", False))
                and wait_gripper_target is not None
            ):
                wait_info, final_next_obs = _wait_for_atomic_gripper(
                    env, wait_gripper_target
                )
                info.update(wait_info)
                if wait_info.get("atomic_gripper_final_pos") is not None:
                    original_state_obs = info.setdefault("original_state_obs", {})
                    if isinstance(original_state_obs, dict):
                        original_state_obs["gripper_pose"] = np.asarray(
                            [wait_info["atomic_gripper_final_pos"]],
                            dtype=np.float32,
                        )
                if final_next_obs is not None:
                    next_obs = final_next_obs
            if FLAGS.debug_spacemouse:
                left = bool(info.get("left", False))
                right = bool(info.get("right", False))
                raw_buttons = info.get("spacemouse_buttons")
                intervene_action = info.get("intervene_action")
                gripper_action = info.get("gripper_action")
                direct_gripper_command = info.get("direct_gripper_command")
                gripper_pose = _extract_gripper_pose(info, next_obs)
                override_countdown = info.get("gripper_override_countdown")
                gripper_latched_goal = info.get("gripper_latched_goal")
                suppressed_gripper = info.get("reset_gripper_suppressed_gripper")
                redundant_suppressed = info.get(
                    "atomic_gripper_redundant_suppressed_gripper"
                )
                policy_target_overridden = info.get(
                    "atomic_gripper_policy_target_overridden_gripper"
                )
                atomic_wait_s = info.get("atomic_gripper_wait_s")
                atomic_final_pos = info.get("atomic_gripper_final_pos")
                should_print = (
                    step == start_step
                    or left
                    or right
                    or intervene_action is not None
                    or step % max(1, FLAGS.debug_every) == 0
                )
                if should_print:
                    if intervene_action is not None:
                        intervene_action = np.asarray(intervene_action)
                    policy_gripper = (
                        float(np.asarray(policy_action).reshape(-1)[-1])
                        if np.asarray(policy_action).size > 0
                        else None
                    )
                    intervene_gripper = (
                        float(intervene_action.reshape(-1)[-1])
                        if intervene_action is not None and intervene_action.size > 0
                        else None
                    )
                    print(
                        "[actor debug] "
                        f"step={step} "
                        f"left={left} right={right} "
                        f"buttons={list(raw_buttons) if raw_buttons is not None else None} "
                        f"policy_gripper={policy_gripper} "
                        f"env_gripper_action={gripper_action} "
                        f"direct_gripper_command={direct_gripper_command} "
                        f"reset_gripper_suppressed={suppressed_gripper} "
                        f"redundant_gripper_suppressed={redundant_suppressed} "
                        f"policy_gripper_overridden={policy_target_overridden} "
                        f"atomic_wait_s={atomic_wait_s} "
                        f"atomic_final_pos={atomic_final_pos} "
                        f"intervene_gripper={intervene_gripper} "
                        f"override_countdown={override_countdown} "
                        f"gripper_latched_goal={gripper_latched_goal} "
                        f"gripper_pose={_format_array(gripper_pose) if gripper_pose is not None else 'None'} "
                        f"intervene_action={_format_array(intervene_action) if intervene_action is not None else 'None'}"
                    )
            if "left" in info:
                info.pop("left")
            if "right" in info:
                info.pop("right")

            # override the action with the intervention action
            intervened = "intervene_action" in info
            if "intervene_action" in info:
                actions = info.pop("intervene_action")
                intervention_steps += 1
                if not already_intervened:
                    intervention_count += 1
                already_intervened = True
            else:
                already_intervened = False

            intervention_ratio_tracker.record_step(intervened)

            running_return += reward
            transition = dict(
                observations=obs,
                actions=actions,
                next_observations=next_obs,
                rewards=reward,
                masks=1.0 - done,
                dones=done,
                is_intervention=intervened,
            )
            if 'grasp_penalty' in info:
                transition['grasp_penalty']= info['grasp_penalty']
            if FLAGS.use_rema:
                transition["infos"] = copy.deepcopy(info)
                prop = rema_prop_extractor(info)
                episode_buffer.add_transition_dict(transition, prop=prop)
                if already_intervened:
                    if FLAGS.rema_relabel_intervention_buffer:
                        episode_intervention_indices.append(len(episode_buffer.transitions) - 1)
                    else:
                        intvn_data_store.insert(transition)
                        demo_transitions.append(copy.deepcopy(transition))
            else:
                data_store.insert(transition)
                transitions.append(copy.deepcopy(transition))
                if already_intervened:
                    intvn_data_store.insert(transition)
                    demo_transitions.append(copy.deepcopy(transition))

            if rollout_writer is not None:
                rollout_writer.record_step(obs, actions, reward, done, info)

            obs = next_obs
            episode_step += 1
            if done or truncated:
                info.setdefault("episode", {})
                info["episode"]["intervention_count"] = intervention_count
                info["episode"]["intervention_steps"] = intervention_steps
                stats = {"environment": info}  # send stats to the learner to log
                video_tag = None
                if FLAGS.use_rema:
                    success = _episode_success(info, reward)
                    episode_transition_count = len(episode_buffer.transitions)
                    episode_prop_count = len(episode_buffer.props)
                    rema_start_time = time.perf_counter()
                    outcome = rema_relabeler.process_episode(episode_buffer, success)
                    rema_elapsed_sec = time.perf_counter() - rema_start_time
                    video_tag = _rema_video_tag(outcome)
                    stats.update(_rema_stats(outcome))
                    intervention_index_set = set(episode_intervention_indices)
                    if not outcome.discarded:
                        for idx, relabeled_transition in enumerate(outcome.transitions):
                            data_store.insert(relabeled_transition)
                            transitions.append(copy.deepcopy(relabeled_transition))
                            if (
                                FLAGS.rema_relabel_intervention_buffer
                                and idx in intervention_index_set
                            ):
                                intvn_data_store.insert(relabeled_transition)
                                demo_transitions.append(copy.deepcopy(relabeled_transition))
                    written_transition_count = len(outcome.transitions)
                    _print_rema_episode_summary(
                        episode_index=episode_count,
                        end_step=step,
                        episode_return=running_return,
                        transition_count=episode_transition_count,
                        prop_count=episode_prop_count,
                        written_transition_count=written_transition_count,
                        outcome=outcome,
                        elapsed_sec=rema_elapsed_sec,
                    )
                    _write_rema_episode_log(
                        rema_episode_log_path,
                        episode_index=episode_count,
                        end_step=step,
                        episode_return=running_return,
                        intervention_count=intervention_count,
                        intervention_steps=intervention_steps,
                        transition_count=episode_transition_count,
                        prop_count=episode_prop_count,
                        written_transition_count=written_transition_count,
                        success=success,
                        outcome=outcome,
                    )
                _set_video_outcome(env, info, reward, tag=video_tag)
                _flush_video_recording(env)
                client.request("send-stats", stats)
                pbar.set_description(f"last return: {running_return}")
                running_return = 0.0
                intervention_count = 0
                intervention_steps = 0
                already_intervened = False
                episode_intervention_indices = []
                client.update()
                if rollout_writer is not None:
                    rollout_writer.end_episode(success=(reward > 0.5))
                if save_buffer_every_trajectory:
                    save_actor_trajectory_buffers(
                        FLAGS.checkpoint_path,
                        episode_count,
                        step,
                        transitions,
                        demo_transitions,
                    )
                    transitions = []
                    demo_transitions = []
                episode_count += 1
                if rollout_writer is not None:
                    rollout_writer.start_episode(episode_count)
                obs, _ = env.reset()
                episode_step = 0
                if FLAGS.use_rema:
                    rema_prop_extractor.reset()
                    episode_buffer.reset(obs)

        if (
            not save_buffer_every_trajectory
            and step > 0
            and config.buffer_period > 0
            and step % config.buffer_period == 0
        ):
            # dump to pickle file
            buffer_path = os.path.join(FLAGS.checkpoint_path, "buffer")
            demo_buffer_path = os.path.join(FLAGS.checkpoint_path, "demo_buffer")
            if not os.path.exists(buffer_path):
                os.makedirs(buffer_path)
            if not os.path.exists(demo_buffer_path):
                os.makedirs(demo_buffer_path)
            with open(os.path.join(buffer_path, f"transitions_{step}.pkl"), "wb") as f:
                pkl.dump(transitions, f)
                transitions = []
            with open(
                os.path.join(demo_buffer_path, f"transitions_{step}.pkl"), "wb"
            ) as f:
                pkl.dump(demo_transitions, f)
                demo_transitions = []

        timer.tock("total")

        minute_stats = intervention_ratio_tracker.maybe_build_payload()
        if minute_stats is not None:
            client.request("send-stats", minute_stats)

        if step % config.log_period == 0:
            stats = {"timer": timer.get_average_times()}
            client.request("send-stats", stats)


##############################################################################


def learner(rng, agent, replay_buffer, demo_buffer, wandb_logger=None):
    """
    The learner loop, which runs when "--learner" is set to True.
    """
    start_step = _start_step(FLAGS.checkpoint_path, prefer_buffer=True)
    step = start_step

    def stats_callback(type: str, payload: dict) -> dict:
        """Callback for when server receives stats request."""
        assert type == "send-stats", f"Invalid request type: {type}"
        payload = dict(payload)
        wandb_step = payload.get("environment/intervene_ratio_minute", None)
        if wandb_logger is not None:
            wandb_logger.log(payload, step=wandb_step if wandb_step is not None else step)
        return {}  # not expecting a response

    # Create server
    server = TrainerServer(make_trainer_config(), request_callback=stats_callback)
    server.register_data_store("actor_env", replay_buffer)
    server.register_data_store("actor_env_intvn", demo_buffer)
    server.start(threaded=True)

    # Loop to wait until replay_buffer is filled
    pbar = tqdm.tqdm(
        total=config.training_starts,
        initial=len(replay_buffer),
        desc="Filling up replay buffer",
        position=0,
        leave=True,
    )
    while len(replay_buffer) < config.training_starts:
        pbar.update(len(replay_buffer) - pbar.n)  # Update progress bar
        time.sleep(1)
    pbar.update(len(replay_buffer) - pbar.n)  # Update progress bar
    pbar.close()

    # send the initial network to the actor
    server.publish_network(agent.state.params)
    print_green("sent initial network to actor")

    # 50/50 sampling from RLPD, half from demo and half from online experience
    replay_iterator = replay_buffer.get_iterator(
        sample_args={
            "batch_size": config.batch_size // 2,
            "pack_obs_and_next_obs": True,
        },
        device=sharding.replicate(),
    )
    demo_iterator = demo_buffer.get_iterator(
        sample_args={
            "batch_size": config.batch_size // 2,
            "pack_obs_and_next_obs": True,
        },
        device=sharding.replicate(),
    )

    # wait till the replay buffer is filled with enough data
    timer = Timer()
    last_time_checkpoint_ts = time.monotonic()
    
    if isinstance(agent, SACAgent):
        train_critic_networks_to_update = frozenset({"critic"})
        train_networks_to_update = frozenset({"critic", "actor", "temperature"})
    else:
        train_critic_networks_to_update = frozenset({"critic", "grasp_critic"})
        train_networks_to_update = frozenset({"critic", "grasp_critic", "actor", "temperature"})

    for step in tqdm.tqdm(
        range(start_step, config.max_steps), dynamic_ncols=True, desc="learner"
    ):
        # run n-1 critic updates and 1 critic + actor update.
        # This makes training on GPU faster by reducing the large batch transfer time from CPU to GPU
        for critic_step in range(config.cta_ratio - 1):
            with timer.context("sample_replay_buffer"):
                batch = next(replay_iterator)
                demo_batch = next(demo_iterator)
                batch = concat_batches(batch, demo_batch, axis=0)

            with timer.context("train_critics"):
                agent, critics_info = agent.update(
                    batch,
                    networks_to_update=train_critic_networks_to_update,
                )

        with timer.context("train"):
            batch = next(replay_iterator)
            demo_batch = next(demo_iterator)
            batch = concat_batches(batch, demo_batch, axis=0)
            agent, update_info = agent.update(
                batch,
                networks_to_update=train_networks_to_update,
            )
        # publish the updated network
        if step > 0 and step % (config.steps_per_update) == 0:
            agent = jax.block_until_ready(agent)
            server.publish_network(agent.state.params)

        if step % config.log_period == 0 and wandb_logger:
            wandb_logger.log(update_info, step=step)
            wandb_logger.log({"timer": timer.get_average_times()}, step=step)

        if (
            step > 0
            and config.checkpoint_period
            and step % config.checkpoint_period == 0
        ):
            checkpoints.save_checkpoint(
                os.path.abspath(FLAGS.checkpoint_path), agent.state, step=step, keep=100
            )

        if (
            FLAGS.time_checkpoint_interval_sec > 0
            and time.monotonic() - last_time_checkpoint_ts >= FLAGS.time_checkpoint_interval_sec
        ):
            save_dir = save_time_checkpoint(
                FLAGS.checkpoint_path,
                agent.state,
                step=step,
            )
            print_green(f"saved time checkpoint at step {step}: {save_dir}")
            last_time_checkpoint_ts = time.monotonic()


##############################################################################


def main(_):
    global config
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    FLAGS["checkpoint_path"].value = _resolve_checkpoint_path(FLAGS.checkpoint_path)

    assert config.batch_size % num_devices == 0
    # seed
    rng = jax.random.PRNGKey(FLAGS.seed)
    rng, sampling_rng = jax.random.split(rng)

    assert FLAGS.exp_name in CONFIG_MAPPING, "Experiment folder not found."
    env = config.get_environment(
        fake_env=FLAGS.learner,
        save_video=FLAGS.save_video,
        classifier=True,
    )
    if FLAGS.debug_spacemouse and not FLAGS.learner:
        base_env = _unwrap_env(env)
        if hasattr(base_env, "debug_gripper"):
            base_env.debug_gripper = True
    env = RecordEpisodeStatistics(env)

    rng, sampling_rng = jax.random.split(rng)
    
    if config.setup_mode == 'single-arm-fixed-gripper' or config.setup_mode == 'dual-arm-fixed-gripper':   
        agent: SACAgent = make_sac_pixel_agent(
            seed=FLAGS.seed,
            sample_obs=env.observation_space.sample(),
            sample_action=env.action_space.sample(),
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
        )
        include_grasp_penalty = False
    elif config.setup_mode == 'single-arm-learned-gripper':
        agent: SACAgentHybridSingleArm = make_sac_pixel_agent_hybrid_single_arm(
            seed=FLAGS.seed,
            sample_obs=env.observation_space.sample(),
            sample_action=env.action_space.sample(),
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
        )
        include_grasp_penalty = True
    elif config.setup_mode == 'dual-arm-learned-gripper':
        agent: SACAgentHybridDualArm = make_sac_pixel_agent_hybrid_dual_arm(
            seed=FLAGS.seed,
            sample_obs=env.observation_space.sample(),
            sample_action=env.action_space.sample(),
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
        )
        include_grasp_penalty = True
    else:
        raise NotImplementedError(f"Unknown setup mode: {config.setup_mode}")

    # replicate agent across devices
    # need the jnp.array to avoid a bug where device_put doesn't recognize primitives
    agent = jax.device_put(
        jax.tree.map(jnp.array, agent), sharding.replicate()
    )

    latest_ckpt_path = None
    if (
        FLAGS.resume_training
        and FLAGS.checkpoint_path is not None
        and os.path.exists(FLAGS.checkpoint_path)
    ):
        latest_ckpt_path = checkpoints.latest_checkpoint(os.path.abspath(FLAGS.checkpoint_path))

    if latest_ckpt_path is not None:
        input("Checkpoint path already exists. Press Enter to resume training.")
        ckpt = checkpoints.restore_checkpoint(
            os.path.abspath(FLAGS.checkpoint_path),
            agent.state,
        )
        agent = agent.replace(state=ckpt)
        ckpt_number = os.path.basename(latest_ckpt_path)[11:]
        print_green(f"Loaded previous checkpoint at step {ckpt_number}.")

    def create_replay_buffer_and_wandb_logger():
        replay_buffer = MemoryEfficientReplayBufferDataStore(
            env.observation_space,
            env.action_space,
            capacity=config.replay_buffer_capacity,
            image_keys=config.image_keys,
            include_grasp_penalty=include_grasp_penalty,
        )
        # set up wandb and logging
        wandb_logger = None
        try:
            wandb_logger = make_wandb_logger(
                project=FLAGS.wandb_project,
                entity=FLAGS.wandb_entity,
                description=FLAGS.exp_name,
                debug=FLAGS.debug,
            )
        except Exception as exc:
            print_green(
                "wandb init failed; continuing without wandb logging. "
                f"Reason: {exc}"
            )
        return replay_buffer, wandb_logger

    if FLAGS.learner:
        sampling_rng = jax.device_put(sampling_rng, device=sharding.replicate())
        replay_buffer, wandb_logger = create_replay_buffer_and_wandb_logger()
        demo_buffer = MemoryEfficientReplayBufferDataStore(
            env.observation_space,
            env.action_space,
            capacity=config.replay_buffer_capacity,
            image_keys=config.image_keys,
            include_grasp_penalty=include_grasp_penalty,
        )

        assert FLAGS.demo_path is not None
        repaired_demo_gripper_actions = 0
        for path in FLAGS.demo_path:
            with open(path, "rb") as f:
                transitions = pkl.load(f)
                for transition in transitions:
                    repaired_demo_gripper_actions += int(
                        repair_logged_gripper_action(transition)
                    )
                    demo_buffer.insert(transition)
        print_green(f"demo buffer size: {len(demo_buffer)}")
        if repaired_demo_gripper_actions:
            print_green(
                "repaired demo gripper action labels: "
                f"{repaired_demo_gripper_actions}"
            )
        print_green(f"online buffer size: {len(replay_buffer)}")

        if FLAGS.resume_training and FLAGS.checkpoint_path is not None and os.path.exists(
            os.path.join(FLAGS.checkpoint_path, "buffer")
        ):
            repaired_replay_gripper_actions = 0
            for file in glob.glob(os.path.join(FLAGS.checkpoint_path, "buffer/*.pkl")):
                with open(file, "rb") as f:
                    transitions = pkl.load(f)
                    for transition in transitions:
                        repaired_replay_gripper_actions += int(
                            repair_logged_gripper_action(transition)
                        )
                        replay_buffer.insert(transition)
            print_green(
                f"Loaded previous buffer data. Replay buffer size: {len(replay_buffer)}"
            )
            if repaired_replay_gripper_actions:
                print_green(
                    "repaired replay gripper action labels: "
                    f"{repaired_replay_gripper_actions}"
                )

        if FLAGS.resume_training and FLAGS.checkpoint_path is not None and os.path.exists(
            os.path.join(FLAGS.checkpoint_path, "demo_buffer")
        ):
            repaired_intvn_gripper_actions = 0
            for file in glob.glob(
                os.path.join(FLAGS.checkpoint_path, "demo_buffer/*.pkl")
            ):
                with open(file, "rb") as f:
                    transitions = pkl.load(f)
                    for transition in transitions:
                        repaired_intvn_gripper_actions += int(
                            repair_logged_gripper_action(transition)
                        )
                        demo_buffer.insert(transition)
            print_green(
                f"Loaded previous demo buffer data. Demo buffer size: {len(demo_buffer)}"
            )
            if repaired_intvn_gripper_actions:
                print_green(
                    "repaired intervention gripper action labels: "
                    f"{repaired_intvn_gripper_actions}"
                )

        # learner loop
        print_green("starting learner loop")
        learner(
            sampling_rng,
            agent,
            replay_buffer,
            demo_buffer=demo_buffer,
            wandb_logger=wandb_logger,
        )

    elif FLAGS.actor:
        sampling_rng = jax.device_put(sampling_rng, sharding.replicate())
        data_store = QueuedDataStore(50000)  # the queue size on the actor
        intvn_data_store = QueuedDataStore(50000)

        # actor loop
        print_green("starting actor loop")
        actor(
            agent,
            data_store,
            intvn_data_store,
            env,
            sampling_rng,
        )

    else:
        raise NotImplementedError("Must be either a learner or an actor")


if __name__ == "__main__":
    app.run(main)
