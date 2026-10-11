import numpy as np

from .quat_multiply import quat_multiply
from .quat_normalize import quat_normalize


def quat_derivative_body_rate(quaternion: np.ndarray, body_rate: np.ndarray) -> np.ndarray:
    """MATLAB `quat_derivative_body_rate.m`: qdot = 0.5 q [0, omega]."""
    return 0.5 * quat_multiply(quat_normalize(quaternion), np.r_[0.0, np.asarray(body_rate, dtype=float).reshape(3)])
