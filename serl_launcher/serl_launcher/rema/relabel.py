"""Episode-level reward relabeling for REMA.

At episode end, given the success flag and the prop trajectory:
  success              keep rewards; store the trajectory for memory updates.
  failure, on-manifold set every reward to 0.
  failure, off-manifold set every reward to -calibrate_value, or discard.

`RemaRelabeler` EMA-updates the evaluator after every `update_interval`
successful episodes.
"""

from __future__ import annotations

import os
import pickle
import copy
from dataclasses import dataclass, field
from typing import Any, List, Optional

import numpy as np

from serl_launcher.rema.episode_buffer import EpisodeBuffer, Transition
from serl_launcher.rema.memory import TrajectoryEvaluator


@dataclass
class RelabelOutcome:
    """Result of processing one episode."""

    transitions: List[Any]
    relabel_reward: Optional[float]   # None: original rewards kept
    discarded: bool
    distance: float
    is_good: bool
    success: bool
    info: dict = field(default_factory=dict)


class RemaRelabeler:
    def __init__(
        self,
        evaluator: Optional[TrajectoryEvaluator],
        update_interval: int = 20,
        ema_alpha: float = 0.4,
        calibrate_value: float = 0.01,
        if_discard: bool = False,
        save_dir: Optional[str] = None,
    ):
        """
        evaluator: if None, episodes pass through unchanged.
        update_interval: successful episodes between memory EMA updates.
        ema_alpha: EMA weight for memory updates.
        calibrate_value: magnitude of the negative reward for off-manifold
            failures.
        if_discard: drop off-manifold failures instead of relabeling them.
        save_dir: if set, each updated memory is pickled here.
        """
        self.evaluator = evaluator
        self.update_interval = update_interval
        self.ema_alpha = ema_alpha
        self.calibrate_value = float(calibrate_value)
        self.if_discard = bool(if_discard)
        self.save_dir = save_dir
        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)

        self.success_buffer: List[np.ndarray] = []
        self.update_count = 0

    def process_episode(
        self, buffer: EpisodeBuffer, success: bool
    ) -> RelabelOutcome:
        traj = buffer.trajectory()
        relabel_reward: Optional[float] = None
        discarded = False
        distance = float("nan")
        is_good = bool(success)

        if self.evaluator is not None and traj is not None:
            distance, is_good = self.evaluator.evaluate(traj)
            if success:
                is_good = True
                self.success_buffer.append(traj)
            else:
                if is_good:
                    relabel_reward = 0.0
                else:
                    if self.if_discard:
                        discarded = True
                    else:
                        relabel_reward = -self.calibrate_value

            if len(self.success_buffer) >= self.update_interval:
                self._update_memory()

        transitions = list(buffer.transitions)
        if relabel_reward is not None:
            transitions = [
                _replace_transition_reward(t, relabel_reward)
                for t in transitions
            ]

        if discarded:
            transitions = []

        return RelabelOutcome(
            transitions=transitions,
            relabel_reward=relabel_reward,
            discarded=discarded,
            distance=distance,
            is_good=is_good,
            success=success,
            info={
                "success_buffer_size": len(self.success_buffer),
                "memory_updates": self.update_count,
                "threshold": (
                    self.evaluator.threshold if self.evaluator else float("nan")
                ),
            },
        )

    def _update_memory(self) -> None:
        if self.evaluator is None or not self.success_buffer:
            return

        self.evaluator.update_reference(self.success_buffer, ema_alpha=self.ema_alpha)
        self.evaluator.auto_calibrate(self.success_buffer, ema_alpha=self.ema_alpha)
        self.update_count += 1

        if self.save_dir:
            path = os.path.join(self.save_dir, f"memory_update_{self.update_count}.pkl")
            with open(path, "wb") as f:
                pickle.dump(self.evaluator.get_memory_data(), f)

        self.success_buffer = []


def _replace_transition_reward(transition: Any, reward: float) -> Any:
    """Return a copy of transition with only its reward field replaced."""
    if isinstance(transition, dict):
        updated = copy.deepcopy(transition)
        key = "rewards" if "rewards" in updated else "reward"
        if key in updated:
            updated[key] = _reward_like(updated[key], reward)
        return updated

    if isinstance(transition, Transition):
        return Transition(
            obs=transition.obs,
            action=transition.action,
            reward=float(reward),
            terminal=transition.terminal,
            success=transition.success,
            image_obs=transition.image_obs,
        )

    updated = copy.deepcopy(transition)
    if hasattr(updated, "reward"):
        setattr(updated, "reward", float(reward))
    return updated


def _reward_like(original: Any, reward: float) -> Any:
    arr = np.asarray(original)
    if arr.shape:
        return np.full_like(arr, reward, dtype=np.float32)
    if isinstance(original, np.ndarray):
        return np.asarray(reward, dtype=np.float32)
    return float(reward)
