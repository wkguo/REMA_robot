"""FR3 forward kinematics and end-effector tool length.

The published pose (O_T_EE) uses the end-effector profile configured in Desk,
so task poses depend on that profile. tool_length_from_state() measures the
flange-to-EE distance from joint angles and the published EE position, which
identifies the active profile (Franka Hand 0.1034 m, Robotiq 2F-85
0.1469-0.1606 m).
"""

from __future__ import annotations

import math

import numpy as np

# Modified DH parameters (a, d, alpha) for the FR3.
DH = (
    (0.0, 0.333, 0.0),
    (0.0, 0.0, -math.pi / 2),
    (0.0, 0.316, math.pi / 2),
    (0.0825, 0.0, math.pi / 2),
    (-0.0825, 0.384, -math.pi / 2),
    (0.0, 0.0, math.pi / 2),
    (0.088, 0.0, math.pi / 2),
)
FLANGE_D = 0.107

# Known end-effector profiles, metres from the flange along flange +z.
FRANKA_HAND_TIP = 0.10340

# Robotiq 2F-85 with coupler, from robotiq_2f_85_macro.urdf.xacro:
#     tip(theta) = COUPLING + PAD_Z_K + DX*sin(theta) + DZ*cos(theta)
ROBOTIQ_COUPLING = 0.017
_ROBOTIQ_PAD_Z_K = 0.05490452 + 0.03157301
_ROBOTIQ_DX = 0.03152616 + 0.00563134
_ROBOTIQ_DZ = -0.00376347 + 0.04718515
ROBOTIQ_THETA_CLOSED = 0.7929
# Knuckle angle at a 40 mm opening.
ROBOTIQ_THETA_40MM = 0.439638


def robotiq_tool_length(theta: float) -> float:
    """flange -> 2F-85 pad-face centre, metres, as a function of knuckle angle."""
    theta = min(max(float(theta), 0.0), ROBOTIQ_THETA_CLOSED)
    return (
        ROBOTIQ_COUPLING
        + _ROBOTIQ_PAD_Z_K
        + _ROBOTIQ_DX * math.sin(theta)
        + _ROBOTIQ_DZ * math.cos(theta)
    )


ROBOTIQ_TIP_OPEN = robotiq_tool_length(0.0)                    # 0.146899
ROBOTIQ_TIP_40MM = robotiq_tool_length(ROBOTIQ_THETA_40MM)     # 0.158585
ROBOTIQ_TIP_CLOSED = robotiq_tool_length(ROBOTIQ_THETA_CLOSED)  # 0.160421
# Tool length is not monotonic in theta; it peaks before the closed stop.
ROBOTIQ_TIP_MAX = robotiq_tool_length(math.atan2(_ROBOTIQ_DX, _ROBOTIQ_DZ))  # 0.160628


def _dh_link(a: float, d: float, alpha: float, theta: float) -> np.ndarray:
    ca, sa = math.cos(alpha), math.sin(alpha)
    ct, st = math.cos(theta), math.sin(theta)
    return np.array(
        [
            [ct, -st, 0.0, a],
            [st * ca, ct * ca, -sa, -d * sa],
            [st * sa, ct * sa, ca, d * ca],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def flange_pose(q) -> np.ndarray:
    """4x4 base->flange (fr3_link8) transform from the seven joint angles."""
    transform = np.eye(4)
    for (a, d, alpha), theta in zip(DH, np.asarray(q, dtype=float).reshape(-1)[:7]):
        transform = transform @ _dh_link(a, d, alpha, float(theta))
    return transform @ np.array(
        [[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, FLANGE_D], [0, 0, 0, 1.0]]
    )


def tool_length_from_state(q, ee_position) -> tuple[float, float]:
    """Flange-to-EE distance from joint angles and the published EE position.

    Returns ``(length, off_axis_residual)`` in metres. A non-zero residual means
    the Desk profile also has an x/y offset or rotation.

    Raises ValueError for non-finite or all-zero inputs.
    """
    q = np.asarray(q, dtype=float).reshape(-1)
    ee_position = np.asarray(ee_position, dtype=float).reshape(-1)[:3]
    if q.size < 7 or not np.all(np.isfinite(q)):
        raise ValueError(f"need 7 finite joint angles, got {q!r}")
    if ee_position.size < 3 or not np.all(np.isfinite(ee_position)):
        raise ValueError(f"need a finite EE position, got {ee_position!r}")
    # The server reports an all-zero pose before the first telemetry message.
    if not np.any(ee_position):
        raise ValueError("EE position is all zeros; no pose telemetry yet")

    flange = flange_pose(q)
    origin, z_axis = flange[:3, 3], flange[:3, 2]
    delta = ee_position - origin
    length = float(np.dot(delta, z_axis))
    residual = float(np.linalg.norm(delta - length * z_axis))
    return length, residual


def describe_tool_length(length: float, tolerance: float = 0.002) -> str:
    """Human-readable name of the profile a measured tool length matches."""
    if abs(length - FRANKA_HAND_TIP) <= tolerance:
        return "Franka Hand (default Desk profile)"
    if ROBOTIQ_TIP_OPEN - tolerance <= length <= ROBOTIQ_TIP_MAX + tolerance:
        return "Robotiq 2F-85 (+ coupler)"
    return "unrecognised tool"
