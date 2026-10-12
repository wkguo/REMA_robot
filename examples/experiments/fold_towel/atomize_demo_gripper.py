import argparse
import copy
import os
import pickle
from collections import Counter

import numpy as np


def gripper_action(transition):
    action = np.asarray(transition["actions"]).reshape(-1)
    if action.size == 0:
        return 0.0
    value = float(np.round(action[-1]))
    if value <= -0.5:
        return -1.0
    if value >= 0.5:
        return 1.0
    return 0.0


def gripper_pos(obs):
    if not isinstance(obs, dict) or "state" not in obs:
        return None
    state = np.asarray(obs["state"]).reshape(-1)
    if state.size == 0:
        return None
    return float(state[0])


def atomize(transitions):
    output = []
    runs = []
    i = 0
    while i < len(transitions):
        value = gripper_action(transitions[i])
        if value == 0.0:
            output.append(copy.deepcopy(transitions[i]))
            i += 1
            continue

        start = i
        while i < len(transitions) and gripper_action(transitions[i]) == value:
            i += 1
        end = i - 1

        merged = copy.deepcopy(transitions[start])
        last = transitions[end]
        merged["next_observations"] = copy.deepcopy(last["next_observations"])
        for key in ("rewards", "masks", "dones"):
            if key in last:
                merged[key] = copy.deepcopy(last[key])
        merged["actions"] = copy.deepcopy(transitions[start]["actions"])
        action = np.asarray(merged["actions"]).copy()
        action.reshape(-1)[-1] = value
        merged["actions"] = action
        info = copy.deepcopy(merged.get("infos", {}))
        if not isinstance(info, dict):
            info = {}
        info["atomic_gripper_demo"] = True
        info["atomic_gripper_run_length"] = end - start + 1
        info["atomic_gripper_target"] = value
        merged["infos"] = info
        output.append(merged)

        runs.append(
            {
                "start": start,
                "end": end,
                "target": value,
                "length": end - start + 1,
                "start_gripper": gripper_pos(transitions[start]["observations"]),
                "final_gripper": gripper_pos(last["next_observations"]),
            }
        )
    return output, runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_path")
    parser.add_argument("--output_path", default=None)
    parser.add_argument("--open_threshold", type=float, default=0.95)
    parser.add_argument("--close_threshold", type=float, default=0.12)
    args = parser.parse_args()

    with open(args.input_path, "rb") as f:
        transitions = pickle.load(f)

    output, runs = atomize(transitions)
    output_path = args.output_path
    if output_path is None:
        stem, ext = os.path.splitext(args.input_path)
        output_path = f"{stem}_atomic{ext}"

    with open(output_path, "wb") as f:
        pickle.dump(output, f)

    action_counts = Counter(gripper_action(t) for t in output)
    done_count = sum(bool(t.get("dones", False)) for t in output)
    reward_count = sum(float(np.asarray(t.get("rewards", 0.0)).reshape(-1)[0]) > 0.5 for t in output)
    warnings = []
    for run in runs:
        final = run["final_gripper"]
        if final is None:
            continue
        if run["target"] < 0 and final > args.close_threshold:
            warnings.append(run)
        if run["target"] > 0 and final < args.open_threshold:
            warnings.append(run)

    print(f"input: {args.input_path}")
    print(f"output: {output_path}")
    print(f"transitions: {len(transitions)} -> {len(output)}")
    print(f"episodes/dones: {done_count}, rewards: {reward_count}")
    print(f"actions: {dict(action_counts)}")
    print(f"compressed gripper runs: {len(runs)}")
    print(f"run lengths: {dict(Counter(run['length'] for run in runs))}")
    if warnings:
        print("warning: some atomic open/close transitions do not reach the configured threshold:")
        for run in warnings[:20]:
            print(run)


if __name__ == "__main__":
    main()
