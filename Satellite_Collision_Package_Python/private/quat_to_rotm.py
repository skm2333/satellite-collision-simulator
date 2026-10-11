import numpy as np

from .quat_normalize import quat_normalize


def quat_to_rotm(quaternion: np.ndarray) -> np.ndarray:
    """MATLAB `quat_to_rotm.m`: body-to-inertial rotation matrix."""
    w, x, y, z = quat_normalize(quaternion)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
