from __future__ import annotations

import numpy as np


def combined_geometry(state: dict, contact: dict, parameters: dict) -> dict:
    """MATLAB `combined_geometry.m`: COM offset, inertia, and lever-arm diagnostics."""
    robot, target = parameters["robot"], parameters["target"]
    mass = robot["mass"] + target["mass"]
    com = (robot["mass"] * state["rRobot"] + target["mass"] * state["rTarget"]) / mass
    target_contact = state["rTarget"] + contact["Rtarget"] @ target["contactPointBody"]
    arm_robot, arm_target = state["rRobot"] - com, state["rTarget"] - com
    def parallel_axis(mass_value, arm):
        return mass_value * (arm @ arm * np.eye(3) - np.outer(arm, arm))
    i_robot = contact["Rrobot"] @ robot["inertia"] @ contact["Rrobot"].T
    i_target = contact["Rtarget"] @ target["inertia"] @ contact["Rtarget"].T
    inertia = i_robot + parallel_axis(robot["mass"], arm_robot) + i_target + parallel_axis(target["mass"], arm_target)
    normal = contact["normal"] / np.linalg.norm(contact["normal"])
    return {"comOffset": float(np.linalg.norm(com - target_contact)), "equivalentInertiaNormal": float(normal @ inertia @ normal), "targetLeverArm": float(np.linalg.norm(np.cross(contact["Rtarget"] @ target["contactPointBody"], normal))), "robotLeverArm": float(np.linalg.norm(np.cross(contact["Rrobot"] @ robot["contactPointBody"], normal)))}
