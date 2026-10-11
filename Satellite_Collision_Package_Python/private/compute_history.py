from __future__ import annotations

import numpy as np

from .combined_geometry import combined_geometry
from .contact_model import contact_model
from .unpack_state import unpack_state


def compute_history(time: np.ndarray, states: np.ndarray, parameters: dict, attached_flag: np.ndarray) -> dict:
    """MATLAB `compute_history.m`: re-evaluate all diagnostic time histories."""
    time, states, attached_flag = np.asarray(time), np.asarray(states), np.asarray(attached_flag, dtype=bool)
    fields = {name: np.zeros(len(time)) for name in ("normalForce", "normalForceSigned", "tangentialForceSigned", "tangentialDisplacementNorm", "tangentialForce", "forceNorm", "targetMoment", "robotMoment", "penetration", "gapNormal", "normalDeformationSigned", "vNormal", "vTangent", "vTangentSigned", "tangentialDisplacementSigned", "powerDissTotal", "comOffset", "equivalentInertiaNormal", "targetLeverArm", "robotLeverArm", "loadTangentialToNormal", "loadTangentialToNormalImpact")}
    fields["contactActive"] = np.zeros(len(time), dtype=bool)
    fields["impact"] = np.zeros(len(time), dtype=bool)
    fields["attached"] = attached_flag.copy()
    for k, state in enumerate(states):
        c, s = contact_model(state, parameters, bool(attached_flag[k])), unpack_state(state)
        target_arm, robot_arm = c["Rtarget"] @ parameters["target"]["contactPointBody"], c["Rrobot"] @ parameters["robot"]["contactPointBody"]
        reference = c["Rtarget"] @ np.array([0., 1., 0.])
        tangent_direction = reference - (reference @ c["normal"]) * c["normal"]
        if np.linalg.norm(tangent_direction) < 1e-12:
            reference = c["Rtarget"] @ np.array([0., 0., 1.])
            tangent_direction = reference - (reference @ c["normal"]) * c["normal"]
        tangent_direction /= np.linalg.norm(tangent_direction)
        fields["normalForce"][k], fields["normalForceSigned"][k] = c["normalForce"], c["normalLoadSigned"]
        fields["tangentialForce"][k], fields["forceNorm"][k] = c["tangentForceNorm"], np.linalg.norm(c["forceRobot"])
        fields["targetMoment"][k], fields["robotMoment"][k] = np.linalg.norm(np.cross(target_arm, -c["forceRobot"])), np.linalg.norm(np.cross(robot_arm, c["forceRobot"]))
        fields["penetration"][k], fields["gapNormal"][k], fields["normalDeformationSigned"][k] = c["penetration"], c["gapNormal"], -c["gapNormal"]
        fields["vNormal"][k], fields["vTangent"][k] = c["vNormalScalar"], np.linalg.norm(c["vTangent"])
        fields["vTangentSigned"][k], fields["tangentialForceSigned"][k] = c["vTangent"] @ tangent_direction, c["tangentForce"] @ tangent_direction
        fields["tangentialDisplacementNorm"][k], fields["tangentialDisplacementSigned"][k] = np.linalg.norm(c["pointOffset"] - (c["pointOffset"] @ c["normal"]) * c["normal"]), c["pointOffset"] @ tangent_direction
        fields["powerDissTotal"][k] = c["powerDissTotal"]
        fields["targetLeverArm"][k], fields["robotLeverArm"][k] = np.linalg.norm(np.cross(target_arm, c["normal"])), np.linalg.norm(np.cross(robot_arm, c["normal"]))
        fields["loadTangentialToNormal"][k], fields["contactActive"][k] = c["tangentForceNorm"] / max(c["normalForce"], np.finfo(float).eps), c["contactActive"]
        fields["impact"][k] = c["contactActive"] and not attached_flag[k]
        if fields["impact"][k]:
            fields["loadTangentialToNormalImpact"][k] = fields["loadTangentialToNormal"][k]
        geometry = combined_geometry(s, c, parameters)
        fields["comOffset"][k], fields["equivalentInertiaNormal"][k] = geometry["comOffset"], geometry["equivalentInertiaNormal"]
    return fields
