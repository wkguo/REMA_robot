from scipy.spatial.transform import Rotation as R
import numpy as np
import warnings


def _rotation_matrix_from_quat(quat):
    """Return a valid rotation matrix even when the input quaternion is invalid."""
    quat = np.asarray(quat, dtype=np.float64)
    if quat.shape != (4,) or not np.all(np.isfinite(quat)):
        warnings.warn(
            f"Invalid quaternion encountered (shape={quat.shape}); using identity rotation.",
            RuntimeWarning,
            stacklevel=2,
        )
        return np.eye(3)

    norm = np.linalg.norm(quat)
    if norm < 1e-8:
        warnings.warn(
            "Zero-norm quaternion encountered; using identity rotation.",
            RuntimeWarning,
            stacklevel=2,
        )
        return np.eye(3)

    return R.from_quat(quat / norm).as_matrix()


def construct_adjoint_matrix(tcp_pose):
    """
    Construct the adjoint matrix for a spatial velocity vector
    Used for the robot controlled by twist.
    :args: tcp_pose: (x, y, z, qx, qy, qz, qw)
    """
    rotation = _rotation_matrix_from_quat(tcp_pose[3:])
    translation = np.array(tcp_pose[:3])
    skew_matrix = np.array(
        [
            [0, -translation[2], translation[1]],
            [translation[2], 0, -translation[0]],
            [-translation[1], translation[0], 0],
        ]
    )
    adjoint_matrix = np.zeros((6, 6))
    adjoint_matrix[:3, :3] = rotation
    adjoint_matrix[3:, 3:] = rotation
    adjoint_matrix[3:, :3] = skew_matrix @ rotation
    return adjoint_matrix

def construct_transform_matrix(tcp_pose):
    """
    Construct the transform matrix from given pose.
    Used for the robot controlled by pose like provided franka delta pose controller.
    :args: tcp_pose: (x, y, z, qx, qy, qz, qw)
    """
    rotation = _rotation_matrix_from_quat(tcp_pose[3:])
    transform_matrix = np.zeros((6, 6))
    transform_matrix[:3, :3] = rotation
    transform_matrix[3:, 3:] = rotation
    return transform_matrix

def construct_homogeneous_matrix(tcp_pose):
    """
    Construct the homogeneous transformation matrix from given pose.
    args: tcp_pose: (x, y, z, qx, qy, qz, qw)
    """
    rotation = _rotation_matrix_from_quat(tcp_pose[3:])
    translation = np.array(tcp_pose[:3])
    T = np.zeros((4, 4))
    T[:3, :3] = rotation
    T[:3, 3] = translation
    T[3, 3] = 1
    return T

def construct_adjoint_matrix_from_euler(tcp_pose):
    """
    Construct the adjoint matrix for a spatial velocity vector
    :args: tcp_pose: (x, y, z, qx, qy, qz, qw)
    """
    rotation = R.from_euler("xyz", tcp_pose[3:]).as_matrix()
    translation = np.array(tcp_pose[:3])
    skew_matrix = np.array(
        [
            [0, -translation[2], translation[1]],
            [translation[2], 0, -translation[0]],
            [-translation[1], translation[0], 0],
        ]
    )
    adjoint_matrix = np.zeros((6, 6))
    adjoint_matrix[:3, :3] = rotation
    adjoint_matrix[3:, 3:] = rotation
    adjoint_matrix[3:, :3] = skew_matrix @ rotation
    return adjoint_matrix


def construct_homogeneous_matrix_from_euler(tcp_pose):
    """
    Construct the homogeneous transformation matrix from given pose.
    args: tcp_pose: (x, y, z, qx, qy, qz, qw)
    """
    rotation = R.from_euler("xyz", tcp_pose[3:]).as_matrix()
    translation = np.array(tcp_pose[:3])
    T = np.zeros((4, 4))
    T[:3, :3] = rotation
    T[:3, 3] = translation
    T[3, 3] = 1
    return T
