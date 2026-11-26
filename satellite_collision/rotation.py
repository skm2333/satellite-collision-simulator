"""Scalar-first quaternion operations shared by the model and replay."""

import numpy as np


def normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm < np.finfo(float).eps:
        raise ValueError("Cannot normalize a zero vector.")
    return vector / norm


def quat_normalize(q: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(q)
    return np.array([1.0, 0.0, 0.0, 0.0]) if norm < np.finfo(float).eps else q / norm


def quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.array([a[0] * b[0] - np.dot(a[1:], b[1:]), *(a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:]))])


def quat_to_rotm(q: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_normalize(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def quat_derivative(q: np.ndarray, w_body: np.ndarray) -> np.ndarray:
    return 0.5 * quat_multiply(quat_normalize(q), np.r_[0.0, w_body])

