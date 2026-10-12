"""Prop extractors for REMA.

A prop is the per-step vector that the spectral memory is built from:
    [eef_pos(3), eef_quat(4, xyzw), gripper(2)]  9 dims, learned gripper
    [eef_pos(3), eef_quat(4, xyzw)]              7 dims, fixed gripper

Any object with `__call__(obs) -> np.ndarray | None` works as a PropExtractor.
"""

from __future__ import annotations

from typing import Any, Optional, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class PropExtractor(Protocol):
    def __call__(self, obs: Any) -> Optional[np.ndarray]:
        ...


def _to_numpy(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):  # torch tensor
        x = x.detach().cpu().numpy()
    return np.asarray(x).flatten()


class RobomimicPropExtractor:
    """Read a 9-d prop from a Robomimic-style obs dict.

    `obs[prop_key]` holds (pos, quat, gripper), optionally with `prop_stack`
    frames stacked along axis 0. Returns the most recent frame.
    """

    SINGLE_DIM = 9  # 3 + 4 + 2

    def __init__(self, prop_stack: int = 1, prop_key: str = "prop"):
        self.prop_stack = int(prop_stack)
        self.prop_key = prop_key

    def __call__(self, obs: Any) -> Optional[np.ndarray]:
        if not isinstance(obs, dict) or self.prop_key not in obs:
            return None
        prop = _to_numpy(obs[self.prop_key])
        if prop.size == self.SINGLE_DIM * self.prop_stack:
            prop = prop.reshape(self.prop_stack, self.SINGLE_DIM)[-1]
        if prop.size < self.SINGLE_DIM:
            return None
        prop = prop.copy()
        # normalize quaternion to unit length
        n = np.linalg.norm(prop[3:7])
        prop[3:7] = prop[3:7] / (n + 1e-8)
        return prop.astype(np.float32)


class FrankaPropExtractor:
    """Example extractor for an obs dict with separate pos/quat/gripper keys.

    Returns the same 9-d layout as RobomimicPropExtractor.
    """

    def __init__(
        self,
        pos_key: str = "ee_pos",
        quat_key: str = "ee_quat",
        gripper_key: str = "gripper",
    ):
        self.pos_key = pos_key
        self.quat_key = quat_key
        self.gripper_key = gripper_key

    def __call__(self, obs: Any) -> Optional[np.ndarray]:
        if not isinstance(obs, dict):
            return None
        try:
            pos = _to_numpy(obs[self.pos_key])[:3]
            quat = _to_numpy(obs[self.quat_key])[:4]
            grip = _to_numpy(obs[self.gripper_key])
        except KeyError:
            return None
        if grip.size == 1:
            grip = np.array([grip[0], grip[0]], dtype=np.float32)
        else:
            grip = grip[:2]
        n = np.linalg.norm(quat)
        quat = quat / (n + 1e-8)
        return np.concatenate([pos, quat, grip]).astype(np.float32)


class HilserlPropExtractor:
    """Extract REMA props from HIL-SERL infos or demo transitions.

    Accepts an info dict with ``original_state_obs``, a transition dict with
    ``infos["original_state_obs"]``, or the state dict itself. Quaternions are
    converted to xyzw and sign-flipped to stay continuous; call `reset()` at
    episode start.
    """

    def __init__(
        self,
        tcp_pose_key: str = "tcp_pose",
        gripper_pose_key: str = "gripper_pose",
        quat_order: str = "xyzw",
        include_gripper: bool = True,
        warn_missing: bool = True,
    ):
        if quat_order not in ("xyzw", "wxyz"):
            raise ValueError("quat_order must be 'xyzw' or 'wxyz'")
        self.tcp_pose_key = tcp_pose_key
        self.gripper_pose_key = gripper_pose_key
        self.quat_order = quat_order
        self.include_gripper = bool(include_gripper)
        self.warn_missing = warn_missing
        self._prev_quat: Optional[np.ndarray] = None
        self._warned_keysets: set[tuple[str, ...]] = set()

    def reset(self) -> None:
        self._prev_quat = None

    def __call__(self, source: Any) -> Optional[np.ndarray]:
        state = self._extract_original_state(source)
        if state is None:
            return None

        required_keys = [self.tcp_pose_key]
        if self.include_gripper:
            required_keys.append(self.gripper_pose_key)
        missing = [key for key in required_keys if key not in state]
        if missing:
            self._warn_keys(state, missing)
            return None

        tcp_pose = _to_numpy(state[self.tcp_pose_key])
        if tcp_pose.size < 7:
            self._warn_keys(state, [self.tcp_pose_key])
            return None
        pos = tcp_pose[:3]
        quat = tcp_pose[3:7]
        if self.quat_order == "wxyz":
            quat = quat[[1, 2, 3, 0]]
        quat = self._normalize_and_continuize_quat(quat)

        if not self.include_gripper:
            return np.concatenate([pos, quat]).astype(np.float32)

        grip = _to_numpy(state[self.gripper_pose_key])
        if grip.size == 0:
            self._warn_keys(state, [self.gripper_pose_key])
            return None
        if grip.size == 1:
            grip = np.array([grip[0], grip[0]], dtype=np.float32)
        else:
            grip = grip[:2]

        return np.concatenate([pos, quat, grip]).astype(np.float32)

    def _extract_original_state(self, source: Any) -> Optional[dict]:
        if not isinstance(source, dict):
            return None

        if "infos" in source and isinstance(source["infos"], dict):
            info = source["infos"]
            state = info.get("original_state_obs")
            if isinstance(state, dict):
                return state

        state = source.get("original_state_obs")
        if isinstance(state, dict):
            return state

        if self.tcp_pose_key in source and (
            not self.include_gripper or self.gripper_pose_key in source
        ):
            return source

        return None

    def _normalize_and_continuize_quat(self, quat: np.ndarray) -> np.ndarray:
        quat = np.asarray(quat, dtype=np.float32).copy()
        norm = np.linalg.norm(quat)
        if norm < 1e-8:
            quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        else:
            quat = quat / norm

        if self._prev_quat is not None and np.dot(self._prev_quat, quat) < 0:
            quat = -quat
        self._prev_quat = quat.copy()
        return quat

    def _warn_keys(self, state: dict, missing: list[str]) -> None:
        if not self.warn_missing:
            return
        keys = tuple(sorted(str(k) for k in state.keys()))
        if keys in self._warned_keysets:
            return
        self._warned_keysets.add(keys)
        print(
            "[REMA] could not extract HIL-SERL prop; "
            f"missing={missing}, available original_state_obs keys={list(keys)}"
        )
