import os
from tqdm import tqdm
import numpy as np
import copy
import pickle as pkl
import datetime
from absl import app, flags
import time
import requests

from experiments.mappings import CONFIG_MAPPING

FLAGS = flags.FLAGS
flags.DEFINE_string("exp_name", None, "Name of experiment corresponding to folder.")
flags.DEFINE_integer("successes_needed", 20, "Number of successful demos to collect.")
flags.DEFINE_integer(
    "success_needed",
    None,
    "Number of complete demo episodes to save. If set, save this many finished episodes "
    "regardless of whether they end in success or another terminal condition.",
)
flags.DEFINE_string(
    "save_dir",
    "./demo_data",
    "Directory where demo files are saved with an auto-generated name.",
)
flags.DEFINE_boolean(
    "debug_spacemouse",
    False,
    "Print SpaceMouse/gripper debug info during demo collection.",
)
flags.DEFINE_integer(
    "debug_every",
    100,
    "Print debug info every N steps when --debug_spacemouse is enabled.",
)
flags.DEFINE_boolean(
    "open_gripper_on_reset",
    False,
    "Override the task config and force an open-gripper command after each reset.",
)


def _format_array(value):
    return np.array2string(np.asarray(value), precision=4, suppress_small=True)


def _extract_gripper_pose(info, obs):
    original_state = info.get("original_state_obs", {})
    if isinstance(original_state, dict) and "gripper_pose" in original_state:
        return np.asarray(original_state["gripper_pose"])
    if isinstance(obs, dict) and "state" in obs:
        state = np.asarray(obs["state"])
        if state.size > 0:
            return np.asarray([state.reshape(-1)[-1]])
    return None


def _unwrap_env(env):
    current = env
    seen = set()
    while hasattr(current, "env") and id(current) not in seen:
        seen.add(id(current))
        current = current.env
    return current


def _maybe_open_gripper(env, config):
    if not FLAGS.open_gripper_on_reset:
        return
    if "learned-gripper" not in config.setup_mode:
        return

    robot_env = _unwrap_env(env)
    server_url = getattr(robot_env, "url", None)
    if server_url is None:
        print("Warning: could not find robot server URL to open gripper after reset.")
        return

    try:
        requests.post(server_url + "open_gripper", timeout=2.0)
        time.sleep(0.8)
        if hasattr(robot_env, "_update_currpos"):
            robot_env._update_currpos()
        gripper_pos = getattr(robot_env, "curr_gripper_pos", None)
        print(
            "Opened gripper after reset. "
            f"current gripper_pos={_format_array(gripper_pos) if gripper_pos is not None else 'unknown'}"
        )
    except Exception as exc:
        print(f"Warning: failed to open gripper after reset ({exc}).")


def _resolve_save_path() -> str:
    save_dir = os.path.abspath(FLAGS.save_dir)

    os.makedirs(save_dir, exist_ok=True)
    date_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    demo_count = (
        FLAGS.success_needed
        if FLAGS.success_needed is not None
        else FLAGS.successes_needed
    )
    file_name = f"{FLAGS.exp_name}_{date_str}_{demo_count}.pkl"
    return os.path.join(save_dir, file_name)

def main(_):
    assert FLAGS.exp_name in CONFIG_MAPPING, 'Experiment folder not found.'
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    save_path = _resolve_save_path()
    collect_complete_episodes = FLAGS.success_needed is not None
    print(f"Experiment: {FLAGS.exp_name}")
    print(f"setup_mode: {config.setup_mode}")
    print(f"save_path: {save_path}")
    if collect_complete_episodes:
        print(f"collection_mode: complete_episodes ({FLAGS.success_needed})")
    else:
        print(f"collection_mode: successful_episodes ({FLAGS.successes_needed})")
    env = config.get_environment(fake_env=False, save_video=False, classifier=True)
    print(f"action_space.shape: {env.action_space.shape}")
    
    obs, info = env.reset()
    _maybe_open_gripper(env, config)
    print("Reset done")
    transitions = []
    success_count = 0
    success_needed = FLAGS.successes_needed
    complete_count = 0
    complete_needed = FLAGS.success_needed if FLAGS.success_needed is not None else 0
    pbar = tqdm(total=success_needed)
    trajectory = []
    returns = 0
    
    if collect_complete_episodes:
        pbar = tqdm(total=complete_needed)
    else:
        pbar = tqdm(total=success_needed)

    while (
        complete_count < complete_needed
        if collect_complete_episodes
        else success_count < success_needed
    ):
        actions = np.zeros(env.action_space.sample().shape) 
        next_obs, rew, done, truncated, info = env.step(actions)
        returns += rew
        if "intervene_action" in info:
            actions = info["intervene_action"]

        if FLAGS.debug_spacemouse:
            step_idx = len(trajectory)
            left = info.get("left", False)
            right = info.get("right", False)
            intervene_action = info.get("intervene_action")
            gripper_pose = _extract_gripper_pose(info, next_obs)
            should_print = (
                step_idx == 0
                or left
                or right
                or intervene_action is not None
                or step_idx % max(1, FLAGS.debug_every) == 0
            )
            if should_print:
                gripper_action = None
                if intervene_action is not None:
                    intervene_action = np.asarray(intervene_action)
                    if intervene_action.size > 0:
                        gripper_action = intervene_action.reshape(-1)[-1]
                if gripper_action is None:
                    gripper_action = info.get("gripper_action")
                print(
                    "[debug] "
                    f"step={step_idx:04d} "
                    f"left={left} right={right} "
                    f"action_shape={np.shape(actions)} "
                    f"gripper_action={gripper_action} "
                    f"gripper_pose={_format_array(gripper_pose) if gripper_pose is not None else 'None'} "
                    f"intervene_action={_format_array(intervene_action) if intervene_action is not None else 'None'}"
                )

        transition = copy.deepcopy(
            dict(
                observations=obs,
                actions=actions,
                next_observations=next_obs,
                rewards=rew,
                masks=1.0 - done,
                dones=done,
                infos=info,
            )
        )
        trajectory.append(transition)
         
        pbar.set_description(f"Return: {returns}")

        obs = next_obs
        if done or truncated:
            episode_succeed = bool(info.get("succeed", False))
            if collect_complete_episodes:
                for transition in trajectory:
                    transitions.append(copy.deepcopy(transition))
                complete_count += 1
                pbar.update(1)
            elif episode_succeed:
                for transition in trajectory:
                    transitions.append(copy.deepcopy(transition))
                success_count += 1
                pbar.update(1)
            trajectory = []
            returns = 0
            if (
                complete_count < complete_needed
                if collect_complete_episodes
                else success_count < success_needed
            ):
                obs, info = env.reset()
                _maybe_open_gripper(env, config)

    with open(save_path, "wb") as f:
        pkl.dump(transitions, f)
        if collect_complete_episodes:
            print(f"saved {complete_count} complete demos to {save_path}")
        else:
            print(f"saved {success_count} successful demos to {save_path}")

if __name__ == "__main__":
    app.run(main)
