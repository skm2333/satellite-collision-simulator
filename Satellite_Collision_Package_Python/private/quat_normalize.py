import numpy as np


def quat_normalize(quaternion: np.ndarray) -> np.ndarray:
    """MATLAB `quat_normalize.m`, scalar-first convention [qw, qx, qy, qz]."""
    quaternion = np.asarray(quaternion, dtype=float).reshape(4)
    magnitude = np.linalg.norm(quaternion)
    return np.array([1.0, 0.0, 0.0, 0.0]) if magnitude < np.finfo(float).eps else quaternion / magnitude
