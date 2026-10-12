"""Per-episode buffer used by REMA.

Transitions are held until the episode ends, because the relabeler may change
the rewards of earlier steps. Observations are stored as given; only the prop
sequence is read by the evaluator.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, List, Optional

import numpy as np


@dataclass
class Transition:
    obs: Any
    action: Any
    reward: float
    terminal: bool
    success: bool
    image_obs: Any = None  # optional (e.g. saved frames for video)


@dataclass
class EpisodeBuffer:
    """In-memory buffer for one episode.

    Usage:
        buf = EpisodeBuffer()
        buf.reset(first_obs)
        for step:
            buf.add(obs, action, reward, terminal, success, image_obs, prop)
        # at episode end:
        buf.first_obs, buf.transitions, buf.props
    """

    first_obs: Any = None
    transitions: List[Any] = field(default_factory=list)
    props: List[np.ndarray] = field(default_factory=list)

    def reset(self, first_obs: Any) -> None:
        self.first_obs = copy.deepcopy(first_obs)
        self.transitions = []
        self.props = []

    def add(
        self,
        obs: Any,
        action: Any,
        reward: float,
        terminal: bool,
        success: bool,
        image_obs: Any = None,
        prop: Optional[np.ndarray] = None,
    ) -> None:
        self.transitions.append(
            Transition(
                obs=copy.deepcopy(obs),
                action=action,
                reward=float(reward),
                terminal=bool(terminal),
                success=bool(success),
                image_obs=image_obs,
            )
        )
        if prop is not None:
            self.props.append(np.asarray(prop, dtype=np.float32))

    def add_transition_dict(
        self,
        transition: dict,
        prop: Optional[np.ndarray] = None,
    ) -> None:
        """Append a framework-native transition dict without changing schema."""
        self.transitions.append(copy.deepcopy(transition))
        if prop is not None:
            self.props.append(np.asarray(prop, dtype=np.float32))

    def __len__(self) -> int:
        return len(self.transitions)

    def trajectory(self) -> Optional[np.ndarray]:
        """Stacked prop trajectory, (T, D), or None if no props."""
        if len(self.props) < 2:
            return None
        return np.stack(self.props, axis=0)
