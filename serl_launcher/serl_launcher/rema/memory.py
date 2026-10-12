"""Spectral trajectory memory used by REMA.

A trajectory is a (T, D) array with columns
    0..2  end-effector position (xyz)
    3..6  end-effector orientation (quaternion, xyzw)
    7..8  gripper state (optional; D=9 with gripper, D=7 without)

Each demo is resampled to a common length N along an informative arclength
(weighted sum of position step, curvature, rotation step and gripper step).
The memory stores the mean and std of the first K DCT coefficients per
dimension; `TrajectoryEvaluator` scores new trajectories against them.
"""

from __future__ import annotations

import os
import pickle
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.fftpack import dct, idct
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp


def _discrete_curvature(trajectory: np.ndarray) -> np.ndarray:
    T = len(trajectory)
    if T <= 2:
        return np.zeros(max(T - 1, 1))
    grads = np.diff(trajectory, axis=0)
    norms = np.linalg.norm(grads, axis=1, keepdims=True) + 1e-8
    tangents = grads / norms
    dot = np.clip(np.sum(tangents[:-1] * tangents[1:], axis=1), -1.0, 1.0)
    angles = np.arccos(dot)
    return np.concatenate(([angles[0]], angles)) if len(angles) else np.zeros(1)


def _rotation_diff(quaternions: np.ndarray) -> np.ndarray:
    if len(quaternions) < 2:
        return np.zeros(max(len(quaternions) - 1, 0))
    rots = Rotation.from_quat(quaternions)
    diffs = []
    for i in range(len(rots) - 1):
        rel = rots[i + 1] * rots[i].inv()
        diffs.append(rel.magnitude())
    return np.array(diffs)


def _normalize_quat(traj: np.ndarray) -> np.ndarray:
    traj = traj.copy()
    if traj.shape[1] >= 7:
        n = np.linalg.norm(traj[:, 3:7], axis=1, keepdims=True)
        traj[:, 3:7] = traj[:, 3:7] / (n + 1e-8)
    return traj


def compute_adaptive_weights(episodes: Sequence[np.ndarray]) -> Dict[str, float]:
    curvatures, rot_diffs, grip_diffs, pos_diffs = [], [], [], []
    for traj in episodes:
        if len(traj) < 2:
            continue
        if traj.shape[1] < 7:
            raise ValueError(f"REMA trajectories need at least 7 dims, got {traj.shape[1]}")
        xyz, quat, grip = traj[:, :3], traj[:, 3:7], traj[:, 7:9]
        xyz_smooth = gaussian_filter1d(xyz, sigma=1.0, axis=0)
        curvatures.extend(_discrete_curvature(xyz_smooth))
        pos_diffs.extend(np.linalg.norm(np.diff(xyz, axis=0), axis=1))
        rot_diffs.extend(_rotation_diff(quat))
        if grip.shape[1] > 0:
            grip_diffs.extend(np.linalg.norm(np.diff(grip, axis=0), axis=1))
        else:
            grip_diffs.extend(np.zeros(len(traj) - 1))
    return {
        "w_base": 1.0 / max(np.percentile(pos_diffs, 95), 1e-6),
        "w_curve": 1.0 / max(np.percentile(curvatures, 95), 1e-6),
        "w_rot": 1.0 / max(np.percentile(rot_diffs, 95), 1e-6),
        "w_gripper": 1.0 / max(np.percentile(grip_diffs, 95), 1e-6),
    }


def resample_adaptive(
    trajectory: np.ndarray, target_N: int, weights: Dict[str, float]
) -> np.ndarray:
    T = len(trajectory)
    if T < 2:
        return trajectory
    if trajectory.shape[1] < 7:
        raise ValueError(f"REMA trajectories need at least 7 dims, got {trajectory.shape[1]}")

    xyz, quat, grip = trajectory[:, :3], trajectory[:, 3:7], trajectory[:, 7:9]

    # replace zero-norm quaternions with the nearest valid one
    quat_norms = np.linalg.norm(quat, axis=1)
    zero = quat_norms < 1e-6
    if np.any(zero):
        valid = np.where(~zero)[0]
        if len(valid) == 0:
            quat[:] = np.array([0, 0, 0, 1.0])
        else:
            for z in np.where(zero)[0]:
                quat[z] = quat[valid[np.argmin(np.abs(valid - z))]]
    quat = quat / (np.linalg.norm(quat, axis=1, keepdims=True) + 1e-8)

    xyz_smooth = gaussian_filter1d(xyz, sigma=1.0, axis=0)
    pos_d = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    curv = _discrete_curvature(xyz_smooth)[: T - 1]
    rot_d = _rotation_diff(quat)
    if grip.shape[1] > 0:
        grip_d = np.linalg.norm(np.diff(grip, axis=0), axis=1)
    else:
        grip_d = np.zeros(T - 1)

    L = min(len(pos_d), len(curv), len(rot_d), len(grip_d))
    w_total = (
        pos_d[:L] * weights["w_base"]
        + curv[:L] * weights["w_curve"]
        + rot_d[:L] * weights["w_rot"]
        + grip_d[:L] * weights["w_gripper"]
    )
    if np.sum(w_total) < 1e-8:
        w_total = np.ones(L)

    cdf = np.concatenate(([0], np.cumsum(w_total)))
    cdf_norm = cdf / cdf[-1]
    target_u = np.linspace(0, 1, target_N)

    xyz_r = interp1d(cdf_norm, xyz[: len(cdf)], axis=0, kind="linear")(target_u)
    rots = Rotation.from_quat(quat[: len(cdf)])
    quat_r = Slerp(cdf_norm, rots)(target_u).as_quat()
    if grip.shape[1] > 0:
        grip_r = interp1d(cdf_norm, grip[: len(cdf)], axis=0, kind="linear")(target_u)
    else:
        grip_r = np.empty((target_N, 0), dtype=xyz_r.dtype)

    return np.concatenate([xyz_r, quat_r, grip_r], axis=1)


def build_spectral_memory(
    episodes: Sequence[np.ndarray], K: int = 5, target_N: Optional[int] = None
) -> Dict:
    if len(episodes) == 0:
        raise ValueError("episodes is empty")

    weights = compute_adaptive_weights(episodes)
    if target_N is None:
        target_N = max(min(len(ep) for ep in episodes) // 2, 64)

    aligned = []
    for traj in episodes:
        if len(traj) < 2:
            continue
        try:
            aligned.append(resample_adaptive(traj, target_N, weights))
        except Exception:
            continue
    if not aligned:
        raise ValueError("No valid trajectories after resampling")
    aligned = np.array(aligned)  # (M, N, D)
    prop_dim = aligned.shape[-1]

    data_min = aligned.reshape(-1, aligned.shape[-1]).min(axis=0)
    data_max = aligned.reshape(-1, aligned.shape[-1]).max(axis=0)
    data_range = np.where((data_max - data_min) < 1e-6, 1.0, data_max - data_min)

    coeffs = dct(aligned, type=2, norm="ortho", axis=1)  # (M, N, D)
    dct_low = coeffs[:, :K, :]
    dct_mean = dct_low.mean(axis=0)
    dct_std = dct_low.std(axis=0) + 1e-6

    coeffs[:, K:, :] = 0
    mu = idct(coeffs.mean(axis=0), type=2, norm="ortho", axis=0)
    reconstructed = idct(coeffs, type=2, norm="ortho", axis=1)
    sigma = np.maximum(reconstructed.std(axis=0), 1e-6)

    ref_dists = []
    for i in range(len(dct_low)):
        diff = (dct_low[i] - dct_mean) / dct_std
        ref_dists.append(float(np.mean(np.abs(diff))))
    ref_dists = np.array(ref_dists)

    return {
        "mu": mu,
        "sigma": sigma,
        "target_N": target_N,
        "K": K,
        "data_range": data_range,
        "data_min": data_min,
        "data_max": data_max,
        "weights": weights,
        "dct_mean": dct_mean,
        "dct_std": dct_std,
        "prop_dim": int(prop_dim),
        "include_gripper": bool(prop_dim >= 9),
        "ref_distances_mean": float(ref_dists.mean()),
        "ref_distances_std": float(ref_dists.std()),
    }


def save_memory(memory: Dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(memory, f)


def load_memory(path: str) -> Dict:
    with open(path, "rb") as f:
        return pickle.load(f)


class TrajectoryEvaluator:
    """Score how close a trajectory is to the demonstrations.

    `evaluate(traj)` returns (distance, is_good), with is_good = distance < threshold.
    The distance is the mean absolute z-score of the low DCT coefficients.
    `update_reference` EMA-updates the statistics and threshold online.
    """

    THRESHOLD_MARGIN_DEFAULT = 3.0

    def __init__(
        self,
        memory_path: Optional[str] = None,
        memory_data: Optional[Dict] = None,
        calibration_trajs: Optional[Sequence[np.ndarray]] = None,
        threshold_margin: float = THRESHOLD_MARGIN_DEFAULT,
    ):
        if memory_data is None:
            if memory_path is None:
                raise ValueError("Provide either memory_path or memory_data")
            memory_data = load_memory(memory_path)

        self.target_N = memory_data["target_N"]
        self.K = memory_data["K"]
        self.weights = memory_data["weights"]
        self.dct_mean = memory_data["dct_mean"]
        self.dct_std = memory_data["dct_std"]
        self.ref_dist_mean = memory_data.get(
            "ref_distances_mean", float(np.mean(self.dct_mean))
        )
        self.ref_dist_std = memory_data.get(
            "ref_distances_std", float(np.mean(self.dct_std))
        )
        self.threshold_margin = threshold_margin
        self.threshold = (self.ref_dist_mean + 3 * self.ref_dist_std) * threshold_margin

        if calibration_trajs:
            self.auto_calibrate(calibration_trajs, ema_alpha=1.0,
                                margin=threshold_margin)

        print(f"[REMA] N={self.target_N}, K={self.K}, "
              f"threshold={self.threshold:.4f}")

    def compute_dct_distance(
        self, trajectory: np.ndarray
    ) -> Tuple[float, Optional[np.ndarray]]:
        traj = _normalize_quat(trajectory)
        try:
            r = resample_adaptive(traj, self.target_N, self.weights)
        except Exception:
            return float("inf"), None
        memory_dim = self.dct_mean.shape[-1]
        if r.shape[-1] != memory_dim:
            raise ValueError(
                "REMA trajectory dimension does not match memory dimension: "
                f"trajectory_dim={r.shape[-1]}, memory_dim={memory_dim}. "
                "Rebuild the REMA memory with the same prop settings used by the actor."
            )
        coeffs = dct(r, type=2, norm="ortho", axis=0)
        low = coeffs[: self.K, :]
        diff = (low - self.dct_mean) / self.dct_std
        return float(np.mean(np.abs(diff))), low

    def evaluate(self, trajectory: np.ndarray) -> Tuple[float, bool]:
        dist, _ = self.compute_dct_distance(trajectory)
        return dist, dist < self.threshold

    def update_reference(
        self,
        new_trajs: Sequence[np.ndarray],
        ema_alpha: float = 0.4,
        margin: Optional[float] = None,
    ) -> None:
        if margin is None:
            margin = self.threshold_margin
        if not new_trajs:
            return

        lows = []
        for traj in new_trajs:
            try:
                r = resample_adaptive(_normalize_quat(traj), self.target_N, self.weights)
                lows.append(dct(r, type=2, norm="ortho", axis=0)[: self.K, :])
            except Exception:
                continue
        if not lows:
            return
        lows = np.array(lows)

        new_mean = lows.mean(axis=0)
        new_std = lows.std(axis=0) + 1e-6
        self.dct_mean = (1 - ema_alpha) * self.dct_mean + ema_alpha * new_mean
        self.dct_std = (1 - ema_alpha) * self.dct_std + ema_alpha * new_std

        ref = []
        for low in lows:
            d = (low - self.dct_mean) / self.dct_std
            ref.append(float(np.mean(np.abs(d))))
        new_ref_mean = float(np.mean(ref))
        new_ref_std = float(np.std(ref))
        self.ref_dist_mean = (1 - ema_alpha) * self.ref_dist_mean + ema_alpha * new_ref_mean
        self.ref_dist_std = (1 - ema_alpha) * self.ref_dist_std + ema_alpha * new_ref_std
        self.threshold = (self.ref_dist_mean + 3 * self.ref_dist_std) * margin

    def auto_calibrate(
        self,
        demo_trajs: Sequence[np.ndarray],
        ema_alpha: float = 0.4,
        margin: Optional[float] = None,
    ) -> None:
        if margin is None:
            margin = self.threshold_margin
        dists = []
        for traj in demo_trajs:
            d, _ = self.compute_dct_distance(traj)
            if d < float("inf"):
                dists.append(d)
        if not dists:
            return
        new_threshold = (self.ref_dist_mean + 3 * self.ref_dist_std) * margin
        self.threshold = (1 - ema_alpha) * self.threshold + ema_alpha * new_threshold

    def get_memory_data(self) -> Dict:
        return {
            "target_N": self.target_N,
            "K": self.K,
            "weights": self.weights,
            "dct_mean": self.dct_mean,
            "dct_std": self.dct_std,
            "ref_distances_mean": self.ref_dist_mean,
            "ref_distances_std": self.ref_dist_std,
        }
