import numpy as np

from .quat_normalize import quat_normalize


def unpack_state(state: np.ndarray) -> dict[str, np.ndarray]:
    """MATLAB `unpack_state.m` using zero-based Python slices.

    MATLAB 1:3 becomes Python 0:3, MATLAB 4:7 becomes Python 3:7, etc.
    The accepted state can contain the 33 mechanical values or the full
    controlled state, whose remaining values are ignored here.
    """
    x = np.asarray(state, dtype=float).reshape(-1)
    if x.size < 33:
        raise ValueError("The MATLAB mechanical state has 33 elements.")
    return {
        "rRobot": x[0:3], "qRobot": quat_normalize(x[3:7]), "vRobot": x[7:10], "wRobot": x[10:13],
        "rTarget": x[13:16], "qTarget": quat_normalize(x[16:20]), "vTarget": x[20:23], "wTarget": x[23:26],
        "xiTangent": x[26:29], "energy": x[29:33],
    }
