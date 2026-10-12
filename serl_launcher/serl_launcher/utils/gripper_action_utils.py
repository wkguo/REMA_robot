import numpy as np


def repair_logged_gripper_action(transition: dict) -> bool:
    """Copy a manual gripper command from infos into the logged action.

    Also fills a missing `grasp_penalty`. Returns True if the action changed.
    """
    info = transition.get("infos", {})
    if not isinstance(info, dict):
        info = {}

    if "grasp_penalty" in info and "grasp_penalty" not in transition:
        transition["grasp_penalty"] = info["grasp_penalty"]
    elif "grasp_penalty" not in transition:
        transition["grasp_penalty"] = 0.0

    gripper_action = info.get("gripper_action", info.get("direct_gripper_command"))
    if gripper_action is None or "actions" not in transition:
        return False

    try:
        gripper_value = float(np.asarray(gripper_action).reshape(-1)[0])
    except (TypeError, ValueError, IndexError):
        return False

    if abs(gripper_value) < 0.5:
        return False

    action = np.array(transition["actions"], copy=True)
    flat_action = action.reshape(-1)
    repaired_value = -1.0 if gripper_value < 0 else 1.0
    already_correct = abs(float(flat_action[-1]) - repaired_value) < 1e-6
    flat_action[-1] = repaired_value
    transition["actions"] = action
    return not already_correct
