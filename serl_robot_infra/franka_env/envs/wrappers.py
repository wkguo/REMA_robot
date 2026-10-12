import time
from gymnasium import Env, spaces
import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box
import copy
from franka_env.spacemouse.spacemouse_expert import SpaceMouseExpert
import requests
from scipy.spatial.transform import Rotation as R
from franka_env.envs.franka_env import FrankaEnv
from typing import List

sigmoid = lambda x: 1 / (1 + np.exp(-x))


def _button_value(buttons, idx):
    if len(buttons) == 0:
        return False
    return bool(buttons[idx])


def _any_button(buttons, indices):
    for idx in indices:
        if -len(buttons) <= idx < len(buttons) and bool(buttons[idx]):
            return True
    return False


def _normalize_single_spacemouse_buttons(buttons):
    if buttons is None:
        return False, False
    buttons = list(buttons)
    if len(buttons) == 0:
        return False, False
    if len(buttons) == 1:
        return _button_value(buttons, 0), False
    if len(buttons) == 2:
        return _button_value(buttons, 0), _button_value(buttons, 1)
    return _button_value(buttons, 0), _button_value(buttons, -1)


def _normalize_dual_spacemouse_buttons(buttons):
    if buttons is None:
        return False, False, False, False
    buttons = list(buttons)
    if len(buttons) == 0:
        return False, False, False, False
    if len(buttons) == 1:
        return _button_value(buttons, 0), False, False, False
    if len(buttons) == 2:
        return _button_value(buttons, 0), _button_value(buttons, 1), False, False
    if len(buttons) == 4:
        return tuple(bool(v) for v in buttons)
    if len(buttons) > 4:
        return (
            _button_value(buttons, 0),
            _button_value(buttons, 1),
            _button_value(buttons, -2),
            _button_value(buttons, -1),
        )
    padded = [bool(v) for v in buttons] + [False] * (4 - len(buttons))
    return tuple(padded[:4])


def _find_gripper_command_env(env):
    current = env
    seen = set()
    while current is not None and id(current) not in seen:
        if hasattr(current, "_send_gripper_command"):
            return current
        seen.add(id(current))
        current = getattr(current, "env", None)
    return None

class HumanClassifierWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
    
    def step(self, action):
        obs, rew, done, truncated, info = self.env.step(action)
        if done:
            while True:
                try:
                    rew = int(input("Success? (1/0)"))
                    assert rew == 0 or rew == 1
                    break
                except:
                    continue
        info['succeed'] = rew
        return obs, rew, done, truncated, info
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return obs, info


class KeyboardSuccessWrapper(gym.Wrapper):
    """
    Mark an episode successful when the user presses the space bar, or
    failed (and done) when the user presses the F key.

    This is useful for tasks that should keep the standard HIL-SERL
    training/evaluation workflow but do not use a learned reward classifier.
    """

    def __init__(self, env, success_key="space", failure_key="f", target_hz=None):
        super().__init__(env)
        self.success_key = success_key
        self.failure_key = failure_key
        self.target_hz = target_hz
        self.success_pressed = False
        self.failure_pressed = False
        self.listener = None

        try:
            from pynput import keyboard
        except ImportError as exc:
            keyboard = None
            print(f"Warning: keyboard success listener unavailable ({exc}).")
        else:
            success_name = self.success_key.lower()
            failure_name = self.failure_key.lower()

            def on_press(key):
                if success_name == "space" and key == keyboard.Key.space:
                    self.success_pressed = True
                elif isinstance(key, keyboard.KeyCode) and key.char is not None \
                        and key.char.lower() == failure_name:
                    self.failure_pressed = True

            self.listener = keyboard.Listener(on_press=on_press)
            self.listener.start()

        print(
            "Manual labeling enabled. "
            f"Press {self.success_key.upper()} for SUCCESS, "
            f"{self.failure_key.upper()} for FAILURE (ends episode early)."
        )

    def step(self, action):
        start_time = time.time()
        obs, rew, done, truncated, info = self.env.step(action)
        if self.success_pressed:
            rew = 1
            done = True
            self.success_pressed = False
            info["manual_success"] = True
        elif self.failure_pressed:
            rew = 0
            done = True
            self.failure_pressed = False
            info["manual_failure"] = True
        info["succeed"] = bool(rew)
        if self.target_hz is not None:
            time.sleep(max(0, 1 / self.target_hz - (time.time() - start_time)))
        return obs, rew, done, truncated, info

    def reset(self, **kwargs):
        self.success_pressed = False
        self.failure_pressed = False
        obs, info = self.env.reset(**kwargs)
        info["succeed"] = False
        return obs, info
    
class MultiCameraBinaryRewardClassifierWrapper(gym.Wrapper):
    """
    This wrapper uses the camera images to compute the reward,
    which is not part of the observation space
    """

    def __init__(self, env: Env, reward_classifier_func, target_hz = None):
        super().__init__(env)
        self.reward_classifier_func = reward_classifier_func
        self.target_hz = target_hz

    def compute_reward(self, obs):
        if self.reward_classifier_func is not None:
            return self.reward_classifier_func(obs)
        return 0

    def step(self, action):
        start_time = time.time()
        obs, rew, done, truncated, info = self.env.step(action)
        rew = self.compute_reward(obs)
        done = done or rew
        info['succeed'] = bool(rew)
        if self.target_hz is not None:
            time.sleep(max(0, 1/self.target_hz - (time.time() - start_time)))
            
        return obs, rew, done, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        info['succeed'] = False
        return obs, info
    
    
class MultiStageBinaryRewardClassifierWrapper(gym.Wrapper):
    def __init__(self, env: Env, reward_classifier_func: List[callable]):
        super().__init__(env)
        self.reward_classifier_func = reward_classifier_func
        self.received = [False] * len(reward_classifier_func)
    
    def compute_reward(self, obs):
        rewards = [0] * len(self.reward_classifier_func)
        for i, classifier_func in enumerate(self.reward_classifier_func):
            if self.received[i]:
                continue

            logit = classifier_func(obs).item()
            if sigmoid(logit) >= 0.75:
                self.received[i] = True
                rewards[i] = 1

        reward = sum(rewards)
        return reward

    def step(self, action):
        obs, rew, done, truncated, info = self.env.step(action)
        rew = self.compute_reward(obs)
        done = (done or all(self.received)) # either environment done or all rewards satisfied
        info['succeed'] = all(self.received)
        return obs, rew, done, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.received = [False] * len(self.reward_classifier_func)
        info['succeed'] = False
        return obs, info


class Quat2EulerWrapper(gym.ObservationWrapper):
    """
    Convert the quaternion representation of the tcp pose to euler angles
    """

    def __init__(self, env: Env):
        super().__init__(env)
        assert env.observation_space["state"]["tcp_pose"].shape == (7,)
        # from xyz + quat to xyz + euler
        self.observation_space["state"]["tcp_pose"] = spaces.Box(
            -np.inf, np.inf, shape=(6,)
        )

    def observation(self, observation):
        # convert tcp pose from quat to euler
        tcp_pose = observation["state"]["tcp_pose"]
        observation["state"]["tcp_pose"] = np.concatenate(
            (tcp_pose[:3], R.from_quat(tcp_pose[3:]).as_euler("xyz"))
        )
        return observation


class Quat2R2Wrapper(gym.ObservationWrapper):
    """
    Convert the quaternion representation of the tcp pose to rotation matrix
    """

    def __init__(self, env: Env):
        super().__init__(env)
        assert env.observation_space["state"]["tcp_pose"].shape == (7,)
        # from xyz + quat to xyz + euler
        self.observation_space["state"]["tcp_pose"] = spaces.Box(
            -np.inf, np.inf, shape=(9,)
        )

    def observation(self, observation):
        tcp_pose = observation["state"]["tcp_pose"]
        r = R.from_quat(tcp_pose[3:]).as_matrix()
        observation["state"]["tcp_pose"] = np.concatenate(
            (tcp_pose[:3], r[..., :2].flatten())
        )
        return observation


class DualQuat2EulerWrapper(gym.ObservationWrapper):
    """
    Convert the quaternion representation of the tcp pose to euler angles
    """

    def __init__(self, env: Env):
        super().__init__(env)
        assert env.observation_space["state"]["left/tcp_pose"].shape == (7,)
        assert env.observation_space["state"]["right/tcp_pose"].shape == (7,)
        # from xyz + quat to xyz + euler
        self.observation_space["state"]["left/tcp_pose"] = spaces.Box(
            -np.inf, np.inf, shape=(6,)
        )
        self.observation_space["state"]["right/tcp_pose"] = spaces.Box(
            -np.inf, np.inf, shape=(6,)
        )

    def observation(self, observation):
        # convert tcp pose from quat to euler
        tcp_pose = observation["state"]["left/tcp_pose"]
        observation["state"]["left/tcp_pose"] = np.concatenate(
            (tcp_pose[:3], R.from_quat(tcp_pose[3:]).as_euler("xyz"))
        )
        tcp_pose = observation["state"]["right/tcp_pose"]
        observation["state"]["right/tcp_pose"] = np.concatenate(
            (tcp_pose[:3], R.from_quat(tcp_pose[3:]).as_euler("xyz"))
        )
        return observation
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self.observation(obs), info

class GripperCloseEnv(gym.ActionWrapper):
    """
    Use this wrapper to task that requires the gripper to be closed
    """

    def __init__(self, env):
        super().__init__(env)
        ub = self.env.action_space
        assert ub.shape == (7,)
        self.action_space = Box(ub.low[:6], ub.high[:6])

    def action(self, action: np.ndarray) -> np.ndarray:
        new_action = np.zeros((7,), dtype=np.float32)
        new_action[:6] = action.copy()
        return new_action

    def step(self, action):
        new_action = self.action(action)
        obs, rew, done, truncated, info = self.env.step(new_action)
        if "intervene_action" in info:
            info["intervene_action"] = info["intervene_action"][:6]
        return obs, rew, done, truncated, info
    
    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

    
class SpacemouseIntervention(gym.ActionWrapper):
    def __init__(self, env, action_indices=None):
        super().__init__(env)

        self.gripper_action_in_action_space = self.action_space.shape != (6,)
        self.gripper_command_env = _find_gripper_command_env(self.env)
        self.gripper_enabled = (
            self.gripper_action_in_action_space or self.gripper_command_env is not None
        )

        self.expert = SpaceMouseExpert()
        self.left, self.right = False, False
        self.prev_left, self.prev_right = False, False
        self.last_buttons = []
        self.last_button_edges = []
        self.action_indices = action_indices
        # Keep a latched manual target until the physical gripper state reaches it.
        self.gripper_override_value = None
        self.gripper_override_countdown = 0
        self.gripper_override_steps = 6
        self.last_direct_gripper_command = None
        self.gripper_latched_goal = None
        self.direct_gripper_label_countdown = 0
        self.last_manual_gripper_issue_ts = 0.0
        gripper_config = getattr(self.gripper_command_env, "config", None)
        self.label_direct_gripper_until_reached = bool(
            getattr(gripper_config, "LABEL_DIRECT_GRIPPER_UNTIL_REACHED", False)
        )
        self.direct_gripper_label_steps = int(
            getattr(gripper_config, "DIRECT_GRIPPER_LABEL_STEPS", 8)
        )
        self.gripper_close_threshold = float(
            getattr(gripper_config, "DIRECT_GRIPPER_CLOSE_THRESHOLD", 0.06)
        )
        self.gripper_open_threshold = float(
            getattr(gripper_config, "DIRECT_GRIPPER_OPEN_THRESHOLD", 0.94)
        )
        # Minimum interval between manual gripper resends: one control step.
        control_hz = float(getattr(self.gripper_command_env, "hz", 10.0) or 10.0)
        self.manual_gripper_resend_sec = max(0.05, 1.0 / control_hz)
        self.block_arm_during_direct_gripper = bool(
            getattr(gripper_config, "BLOCK_ARM_DURING_DIRECT_GRIPPER", False)
        )

    def _current_gripper_pos(self):
        if self.gripper_command_env is None:
            return None
        curr = getattr(self.gripper_command_env, "curr_gripper_pos", None)
        if curr is None:
            return None
        try:
            return float(np.asarray(curr).reshape(-1)[0])
        except Exception:
            return None

    def _gripper_goal_reached(self):
        if self.gripper_latched_goal is None:
            return False
        current = self._current_gripper_pos()
        if current is None:
            return False
        if self.gripper_latched_goal <= -0.5:
            return current <= self.gripper_close_threshold
        if self.gripper_latched_goal >= 0.5:
            return current >= self.gripper_open_threshold
        return True

    def _start_direct_gripper_label(self, goal):
        self.gripper_latched_goal = float(goal)
        self.direct_gripper_label_countdown = max(1, self.direct_gripper_label_steps)

    def _consume_direct_gripper_label(self):
        if not self.label_direct_gripper_until_reached:
            return None
        if self.gripper_latched_goal is None:
            return None
        if self._gripper_goal_reached() or self.direct_gripper_label_countdown <= 0:
            self.gripper_latched_goal = None
            self.direct_gripper_label_countdown = 0
            return None

        self.direct_gripper_label_countdown -= 1
        return self.gripper_latched_goal

    def _issue_manual_gripper_command(self, goal):
        if self.gripper_command_env is None:
            return None
        sender = getattr(
            self.gripper_command_env,
            "send_manual_gripper_command",
            self.gripper_command_env._send_gripper_command,
        )
        sender(goal)
        self.last_direct_gripper_command = goal
        self.last_manual_gripper_issue_ts = time.time()
        return goal

    def _apply_direct_gripper_buttons(self):
        if self.gripper_command_env is None:
            return None
        if self.left:
            self._issue_manual_gripper_command(-1.0)
            return -1.0
        if self.right:
            self._issue_manual_gripper_command(1.0)
            return 1.0
        return None

    def _apply_direct_gripper_button_edges(self):
        if self.gripper_command_env is None:
            return None
        if self.left and not self.prev_left:
            self._issue_manual_gripper_command(-1.0)
            return -1.0
        if self.right and not self.prev_right:
            self._issue_manual_gripper_command(1.0)
            return 1.0
        return None

    def action(self, action: np.ndarray) -> np.ndarray:
        """
        Input:
        - action: policy action
        Output:
        - action: spacemouse action if nonezero; else, policy action
        """
        action = np.array(action, copy=True)
        learning_action = None
        expert_a, buttons, button_edges = self.expert.get_action_with_button_edges()
        buttons = list(buttons)
        button_edges = list(button_edges)
        self.last_buttons = buttons
        self.last_button_edges = button_edges
        self.left, self.right = _normalize_single_spacemouse_buttons(buttons)
        left_event, right_event = _normalize_single_spacemouse_buttons(button_edges)
        self.last_direct_gripper_command = None
        motion_intervened = np.linalg.norm(expert_a) > 0.001
        intervened = motion_intervened
        gripper_action_value = None

        if self.gripper_enabled:
            if self.gripper_command_env is not None:
                if left_event:
                    gripper_action_value = -1.0
                    self._issue_manual_gripper_command(gripper_action_value)
                    if self.label_direct_gripper_until_reached:
                        self._start_direct_gripper_label(gripper_action_value)
                    intervened = True
                elif right_event:
                    gripper_action_value = 1.0
                    self._issue_manual_gripper_command(gripper_action_value)
                    if self.label_direct_gripper_until_reached:
                        self._start_direct_gripper_label(gripper_action_value)
                    intervened = True
                else:
                    gripper_action_value = self._consume_direct_gripper_label()
                    if gripper_action_value is not None:
                        intervened = True

                # The gripper command is sent once on the button edge and left to
                # finish, since resending while it moves can interrupt the goal.
                # LABEL_DIRECT_GRIPPER_UNTIL_REACHED only latches the learning label.
                if not self.label_direct_gripper_until_reached:
                    self.gripper_latched_goal = None
                    self.direct_gripper_label_countdown = 0
                self.gripper_override_countdown = 0
            elif self.gripper_action_in_action_space:
                if left_event:  # close gripper
                    self.gripper_override_value = float(
                        np.random.uniform(-1, -0.9, size=(1,))[0]
                    )
                    self.gripper_override_countdown = self.gripper_override_steps
                elif right_event:  # open gripper
                    self.gripper_override_value = float(
                        np.random.uniform(0.9, 1, size=(1,))[0]
                    )
                    self.gripper_override_countdown = self.gripper_override_steps

                if self.gripper_override_countdown > 0:
                    gripper_action_value = self.gripper_override_value
                    self.gripper_override_countdown -= 1
                    intervened = True

        if motion_intervened:
            if self.action_indices is not None:
                filtered_expert_a = np.zeros_like(expert_a)
                filtered_expert_a[self.action_indices] = expert_a[self.action_indices]
                expert_a = filtered_expert_a
            action[: expert_a.shape[0]] = expert_a
            if self.gripper_action_in_action_space:
                action[-1] = 0.0

        if (
            self.block_arm_during_direct_gripper
            and gripper_action_value is not None
            and self.gripper_action_in_action_space
        ):
            action[:6] = 0.0

        if self.gripper_action_in_action_space and gripper_action_value is not None:
            if self.gripper_command_env is not None:
                # The gripper command was already sent to the server. Zero it here
                # so it is not sent twice, but keep it in the learning action.
                action[-1] = 0.0
                learning_action = np.array(action, copy=True)
                learning_action[-1] = gripper_action_value
            else:
                action[-1] = gripper_action_value

        self.prev_left, self.prev_right = self.left, self.right

        if intervened:
            if learning_action is None:
                learning_action = np.array(action, copy=True)
            return action, True, gripper_action_value, learning_action

        return action, False, gripper_action_value, learning_action

    def step(self, action):

        new_action, replaced, gripper_action, learning_action = self.action(action)

        obs, rew, done, truncated, info = self.env.step(new_action)
        if replaced:
            info["intervene_action"] = learning_action
        info["left"] = self.left
        info["right"] = self.right
        info["spacemouse_buttons"] = list(self.last_buttons)
        if gripper_action is not None:
            info["gripper_action"] = gripper_action
        if self.last_direct_gripper_command is not None:
            info["direct_gripper_command"] = self.last_direct_gripper_command
        if self.last_button_edges:
            info["spacemouse_button_edges"] = list(self.last_button_edges)
        info["gripper_override_countdown"] = self.gripper_override_countdown
        if self.direct_gripper_label_countdown:
            info["direct_gripper_label_countdown"] = self.direct_gripper_label_countdown
        if self.gripper_latched_goal is not None:
            info["gripper_latched_goal"] = self.gripper_latched_goal
        return obs, rew, done, truncated, info

    def reset(self, **kwargs):
        self.gripper_override_value = None
        self.gripper_override_countdown = 0
        self.gripper_latched_goal = None
        self.direct_gripper_label_countdown = 0
        self.last_direct_gripper_command = None
        self.prev_left, self.prev_right = False, False
        return self.env.reset(**kwargs)

class DualSpacemouseIntervention(gym.ActionWrapper):
    def __init__(self, env, action_indices=None, gripper_enabled=True):
        super().__init__(env)

        self.gripper_enabled = gripper_enabled

        self.expert = SpaceMouseExpert()
        self.left1, self.left2, self.right1, self.right2 = False, False, False, False
        self.last_button_edges = []
        self.action_indices = action_indices

    def action(self, action: np.ndarray) -> np.ndarray:
        """
        Input:
        - action: policy action
        Output:
        - action: spacemouse action if nonezero; else, policy action
        """
        intervened = False
        expert_a, buttons, button_edges = self.expert.get_action_with_button_edges()
        self.last_button_edges = list(button_edges)
        self.left1, self.left2, self.right1, self.right2 = _normalize_dual_spacemouse_buttons(buttons)
        left1_event, left2_event, right1_event, right2_event = _normalize_dual_spacemouse_buttons(button_edges)


        if self.gripper_enabled:
            if left1_event:  # close gripper
                left_gripper_action = np.random.uniform(-1, -0.9, size=(1,))
                intervened = True
            elif left2_event:  # open gripper
                left_gripper_action = np.random.uniform(0.9, 1, size=(1,))
                intervened = True
            else:
                left_gripper_action = np.zeros((1,))

            if right1_event:  # close gripper
                right_gripper_action = np.random.uniform(-1, -0.9, size=(1,))
                intervened = True
            elif right2_event:  # open gripper
                right_gripper_action = np.random.uniform(0.9, 1, size=(1,))
                intervened = True
            else:
                right_gripper_action = np.zeros((1,))
            expert_a = np.concatenate(
                (expert_a[:6], left_gripper_action, expert_a[6:], right_gripper_action),
                axis=0,
            )

        if self.action_indices is not None:
            filtered_expert_a = np.zeros_like(expert_a)
            filtered_expert_a[self.action_indices] = expert_a[self.action_indices]
            expert_a = filtered_expert_a

        if np.linalg.norm(expert_a) > 0.001:
            intervened = True

        if intervened:
            return expert_a, True
        return action, False

    def step(self, action):

        new_action, replaced = self.action(action)

        obs, rew, done, truncated, info = self.env.step(new_action)
        if replaced:
            info["intervene_action"] = new_action
        info["left1"] = self.left1
        info["left2"] = self.left2
        info["right1"] = self.right1
        info["right2"] = self.right2
        if self.last_button_edges:
            info["spacemouse_button_edges"] = list(self.last_button_edges)
        return obs, rew, done, truncated, info
    
    def reset(self, **kwargs):
        return self.env.reset(**kwargs)


class GripperPenaltyWrapper(gym.RewardWrapper):
    def __init__(self, env, penalty=0.1):
        super().__init__(env)
        assert env.action_space.shape == (7,)
        self.penalty = penalty
        self.last_gripper_pos = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_gripper_pos = obs["state"][0, 0]
        return obs, info

    def reward(self, reward: float, action) -> float:
        if (action[6] < -0.5 and self.last_gripper_pos > 0.95) or (
            action[6] > 0.5 and self.last_gripper_pos < 0.95
        ):
            return reward - self.penalty
        else:
            return reward

    def step(self, action):
        """Modifies the :attr:`env` :meth:`step` reward using :meth:`self.reward`."""
        observation, reward, terminated, truncated, info = self.env.step(action)
        if "intervene_action" in info:
            action = info["intervene_action"]
        reward = self.reward(reward, action)
        self.last_gripper_pos = observation["state"][0, 0]
        return observation, reward, terminated, truncated, info

class DualGripperPenaltyWrapper(gym.RewardWrapper):
    def __init__(self, env, penalty=0.1):
        super().__init__(env)
        assert env.action_space.shape == (14,)
        self.penalty = penalty
        self.last_gripper_pos_left = 0 #TODO: this assume gripper starts opened
        self.last_gripper_pos_right = 0 #TODO: this assume gripper starts opened
    
    def reward(self, reward: float, action) -> float:
        if (action[6] < -0.5 and self.last_gripper_pos_left==0):
            reward -= self.penalty
            self.last_gripper_pos_left = 1
        elif (action[6] > 0.5 and self.last_gripper_pos_left==1):
            reward -= self.penalty
            self.last_gripper_pos_left = 0
        if (action[13] < -0.5 and self.last_gripper_pos_right==0):
            reward -= self.penalty
            self.last_gripper_pos_right = 1
        elif (action[13] > 0.5 and self.last_gripper_pos_right==1):
            reward -= self.penalty
            self.last_gripper_pos_right = 0
        return reward
    
    def step(self, action):
        """Modifies the :attr:`env` :meth:`step` reward using :meth:`self.reward`."""
        observation, reward, terminated, truncated, info = self.env.step(action)
        if "intervene_action" in info:
            action = info["intervene_action"]
        reward = self.reward(reward, action)
        return observation, reward, terminated, truncated, info
