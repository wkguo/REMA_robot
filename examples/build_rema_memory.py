"""Build a REMA spectral memory from successful HIL-SERL demonstrations.

    python examples/build_rema_memory.py \
        --hilserl_demo_pkl demo.pkl \
        --exp_name static_tube_insert \
        --quat_order wxyz \
        --output memory.pkl

Other accepted inputs are a pickled list of (T, 7|9) arrays (`--demo_pkl`) and an
`.npz` file with key `episodes` (`--demo_npz`). Each trajectory row is
`[x, y, z, qx, qy, qz, qw]`, optionally followed by two gripper columns.
"""

from __future__ import annotations

import argparse
import ast
import pickle
from pathlib import Path
from typing import List

import numpy as np

from serl_launcher.rema.memory import build_spectral_memory, save_memory
from serl_launcher.rema.prop_extractor import HilserlPropExtractor


def _setup_mode_from_exp_name(exp_name: str) -> str:
    config_path = Path(__file__).resolve().parent / "experiments" / exp_name / "config.py"
    if not config_path.exists():
        raise ValueError(f"Could not find HIL-SERL config for exp_name={exp_name}: {config_path}")

    tree = ast.parse(config_path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "TrainConfig":
            for stmt in node.body:
                if (
                    isinstance(stmt, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "setup_mode" for t in stmt.targets)
                    and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, str)
                ):
                    return stmt.value.value
    return ""


def _from_pickle(path: str) -> List[np.ndarray]:
    with open(path, "rb") as f:
        data = pickle.load(f)
    if isinstance(data, dict) and "episodes" in data:
        data = data["episodes"]
    return [np.asarray(ep) for ep in data]


def _from_npz(path: str) -> List[np.ndarray]:
    data = np.load(path, allow_pickle=True)
    eps = data["episodes"]
    return [np.asarray(ep) for ep in eps]


def _from_hilserl_demo_pkl(
    path: str,
    tcp_pose_key: str = "tcp_pose",
    gripper_pose_key: str = "gripper_pose",
    quat_order: str = "xyzw",
    include_gripper: bool = True,
) -> List[np.ndarray]:
    with open(path, "rb") as f:
        transitions = pickle.load(f)
    if isinstance(transitions, dict) and "transitions" in transitions:
        transitions = transitions["transitions"]

    episodes = []
    current = []
    for transition in transitions:
        current.append(transition)
        if _transition_done(transition):
            if _episode_success(current):
                traj = _episode_to_props(
                    current,
                    tcp_pose_key=tcp_pose_key,
                    gripper_pose_key=gripper_pose_key,
                    quat_order=quat_order,
                    include_gripper=include_gripper,
                )
                if traj is not None:
                    episodes.append(traj)
            current = []

    if current and _episode_success(current):
        traj = _episode_to_props(
            current,
            tcp_pose_key=tcp_pose_key,
            gripper_pose_key=gripper_pose_key,
            quat_order=quat_order,
            include_gripper=include_gripper,
        )
        if traj is not None:
            episodes.append(traj)

    return episodes


def _episode_to_props(
    episode: list[dict],
    tcp_pose_key: str,
    gripper_pose_key: str,
    quat_order: str,
    include_gripper: bool,
) -> np.ndarray | None:
    extractor = HilserlPropExtractor(
        tcp_pose_key=tcp_pose_key,
        gripper_pose_key=gripper_pose_key,
        quat_order=quat_order,
        include_gripper=include_gripper,
    )
    props = []
    for transition in episode:
        prop = extractor(transition)
        if prop is not None:
            props.append(prop)
    if len(props) < 2:
        return None
    return np.stack(props, axis=0)


def _transition_done(transition: dict) -> bool:
    return bool(np.asarray(transition.get("dones", False)).item())


def _episode_success(episode: list[dict]) -> bool:
    if not episode:
        return False
    terminal = episode[-1]
    info = terminal.get("infos", {})
    if isinstance(info, dict) and "succeed" in info:
        return (
            bool(info["succeed"])
            or _reward_scalar(terminal.get("rewards", 0.0)) > 0.5
        )
    return _reward_scalar(terminal.get("rewards", 0.0)) > 0.5


def _reward_scalar(value) -> float:
    arr = np.asarray(value)
    if arr.size == 0:
        return 0.0
    return float(arr.reshape(-1)[0])


def main():
    parser = argparse.ArgumentParser()
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--demo_pkl", type=str, help="pickled list of (T,9) arrays")
    src.add_argument("--demo_npz", type=str, help=".npz with key 'episodes'")
    src.add_argument("--hilserl_demo_pkl", type=str, help="HIL-SERL demo transition pkl")
    parser.add_argument("--output", required=True, type=str)
    parser.add_argument("--K", type=int, default=5)
    parser.add_argument("--target_N", type=int, default=None)
    parser.add_argument("--tcp_pose_key", default="tcp_pose")
    parser.add_argument("--gripper_pose_key", default="gripper_pose")
    parser.add_argument("--quat_order", choices=["xyzw", "wxyz"], default="xyzw")
    parser.add_argument(
        "--exp_name",
        default="",
        help="Optional task name (examples/experiments/<name>) used to read setup_mode.",
    )
    parser.add_argument(
        "--setup_mode",
        default="",
        help=(
            "HIL-SERL setup mode. Fixed-gripper modes automatically ignore "
            "gripper dimensions unless --include_gripper is explicitly set."
        ),
    )
    gripper_group = parser.add_mutually_exclusive_group()
    gripper_group.add_argument(
        "--include_gripper",
        action="store_true",
        help="Include gripper dimensions in HIL-SERL prop trajectories.",
    )
    gripper_group.add_argument(
        "--ignore_gripper",
        action="store_true",
        help="Drop gripper dimensions from HIL-SERL prop trajectories.",
    )
    args = parser.parse_args()

    setup_mode = args.setup_mode
    if not setup_mode and args.exp_name:
        setup_mode = _setup_mode_from_exp_name(args.exp_name)

    fixed_gripper_setup = setup_mode in (
        "single-arm-fixed-gripper",
        "dual-arm-fixed-gripper",
    )
    include_gripper = True
    if args.ignore_gripper or (fixed_gripper_setup and not args.include_gripper):
        include_gripper = False

    if args.demo_pkl:
        episodes = _from_pickle(args.demo_pkl)
    elif args.demo_npz:
        episodes = _from_npz(args.demo_npz)
    else:
        episodes = _from_hilserl_demo_pkl(
            args.hilserl_demo_pkl,
            tcp_pose_key=args.tcp_pose_key,
            gripper_pose_key=args.gripper_pose_key,
            quat_order=args.quat_order,
            include_gripper=include_gripper,
        )

    if not episodes:
        raise ValueError("No valid demonstration trajectories found")

    print(f"Loaded {len(episodes)} demo trajectories")
    print(f"  shapes: example={episodes[0].shape}, "
          f"min_len={min(len(e) for e in episodes)}, "
          f"max_len={max(len(e) for e in episodes)}")
    if args.exp_name:
        print(f"  exp_name={args.exp_name}")
    if setup_mode:
        print(f"  setup_mode={setup_mode}")
    print(f"  quat_order={args.quat_order}")
    print(f"  include_gripper={include_gripper}")

    memory = build_spectral_memory(episodes, K=args.K, target_N=args.target_N)
    save_memory(memory, args.output)
    print(f"Saved spectral memory to {args.output}")
    print(f"  target_N={memory['target_N']}  K={memory['K']}")
    print(f"  ref_distances_mean={memory['ref_distances_mean']:.4f}")
    print(f"  ref_distances_std ={memory['ref_distances_std']:.4f}")


if __name__ == "__main__":
    main()
