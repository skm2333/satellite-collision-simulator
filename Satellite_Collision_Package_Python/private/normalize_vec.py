import numpy as np


def normalize_vec(vector: np.ndarray) -> np.ndarray:
    """MATLAB `normalize_vec.m`: return a unit-length column-equivalent array."""
    vector = np.asarray(vector, dtype=float).reshape(3)
    magnitude = np.linalg.norm(vector)
    if magnitude < np.finfo(float).eps:
        raise ValueError("Cannot normalize a zero vector.")
    return vector / magnitude
