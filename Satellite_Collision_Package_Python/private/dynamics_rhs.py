from __future__ import annotations

import numpy as np

from .contact_model import contact_model
from .quat_derivative_body_rate import quat_derivative_body_rate
from .quat_to_rotm import quat_to_rotm
from .unpack_state import unpack_state


def dynamics_rhs(_: float, state: np.ndarray, parameters: dict, attached: bool) -> np.ndarray:
    """MATLAB `dynamics_rhs.m`: 33-state two-rigid-body mechanical RHS."""
    s = unpack_state(state)
    c = contact_model(state, parameters, attached)
    robot, target = parameters["robot"], parameters["target"]
    force_robot = c["forceRobot"]
    tau_robot = np.cross(robot["contactPointBody"], c["Rrobot"].T @ force_robot)
    tau_target = np.cross(target["contactPointBody"], c["Rtarget"].T @ (-force_robot))
    dw_robot = np.linalg.solve(robot["inertia"], tau_robot - np.cross(s["wRobot"], robot["inertia"] @ s["wRobot"]))
    dw_target = np.linalg.solve(target["inertia"], tau_target - np.cross(s["wTarget"], target["inertia"] @ s["wTarget"]))
    if c["contactActive"] and not attached:
        dxi = c["vTangent"]
    elif attached:
        dxi = np.zeros(3)
    else:
        dxi = -s["xiTangent"] / parameters["contact"]["tangentRelaxTime"]
    energy_dot = np.array([c["powerDissTotal"], c["powerDissNormal"], c["powerDissTangent"], c["powerDissDevice"]])
    return np.r_[s["vRobot"], quat_derivative_body_rate(s["qRobot"], s["wRobot"]), force_robot / robot["mass"], dw_robot, s["vTarget"], quat_derivative_body_rate(s["qTarget"], s["wTarget"]), -force_robot / target["mass"], dw_target, dxi, energy_dot]
