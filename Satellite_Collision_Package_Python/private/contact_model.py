from __future__ import annotations

import numpy as np

from .normalize_vec import normalize_vec
from .quat_to_rotm import quat_to_rotm
from .unpack_state import unpack_state


def contact_model(state: np.ndarray, parameters: dict, attached: bool) -> dict:
    """Direct Python translation of MATLAB `contact_model.m`.

    The returned dictionary retains MATLAB field names, allowing the history,
    metric, RHS, and event translations to share the same contact evaluation.
    """
    s = unpack_state(state)
    robot, target, contact, device, attachment = parameters["robot"], parameters["target"], parameters["contact"], parameters["device"], parameters["attachment"]
    r_robot, r_target = quat_to_rotm(s["qRobot"]), quat_to_rotm(s["qTarget"])
    arm_robot, arm_target = r_robot @ robot["contactPointBody"], r_target @ target["contactPointBody"]
    normal = r_target @ normalize_vec(contact["normalBodyTarget"])
    offset = s["rRobot"] + arm_robot - s["rTarget"] - arm_target
    gap = float(offset @ normal)
    penetration = max(-gap, 0.0)
    v_robot = s["vRobot"] + np.cross(r_robot @ s["wRobot"], arm_robot)
    v_target = s["vTarget"] + np.cross(r_target @ s["wTarget"], arm_target)
    v_rel = v_robot - v_target
    v_normal = float(v_rel @ normal)
    v_tangent = v_rel - v_normal * normal
    output = {"Rrobot": r_robot, "Rtarget": r_target, "normal": normal, "pointOffset": offset, "gapNormal": gap, "penetration": penetration, "vRel": v_rel, "vNormalScalar": v_normal, "vTangent": v_tangent, "forceRobot": np.zeros(3), "normalLoadSigned": 0.0, "normalForce": 0.0, "tangentForce": np.zeros(3), "tangentForceNorm": 0.0, "contactActive": False, "powerDissNormal": 0.0, "powerDissTangent": 0.0, "powerDissDevice": 0.0, "powerDissTotal": 0.0}
    if attached:
        force = -attachment["stiffness"] * offset - attachment["damping"] * v_rel
        signed = float(force @ normal)
        tangent = force - signed * normal
        output.update(forceRobot=force, normalLoadSigned=signed, normalForce=abs(signed), tangentForce=tangent, tangentForceNorm=float(np.linalg.norm(tangent)), contactActive=True)
        return output
    if penetration <= 0.0:
        return output
    closing = max(-v_normal, 0.0)
    elastic = contact["normalStiffness"] * penetration ** contact["normalExponent"]
    damping = contact["normalDamping"] * penetration ** contact["normalExponent"] * closing
    device_damping = device["damping"] * closing * float(penetration <= device["strokeMax"])
    normal_force = max(elastic + damping + device["stiffness"] * min(penetration, device["strokeMax"]) + device_damping, 0.0)
    xi = s["xiTangent"] - (s["xiTangent"] @ normal) * normal
    tangent = -contact["tangentStiffness"] * xi - contact["tangentDamping"] * v_tangent
    limit = contact["frictionCoefficient"] * normal_force
    trial_norm = np.linalg.norm(tangent)
    sliding = trial_norm > limit and trial_norm > 0
    if sliding:
        tangent *= limit / trial_norm
    tangent_power = max(-tangent @ v_tangent, 0.0) if sliding else contact["tangentDamping"] * (v_tangent @ v_tangent)
    output.update(forceRobot=normal_force * normal + tangent, normalLoadSigned=normal_force, normalForce=normal_force, tangentForce=tangent, tangentForceNorm=float(np.linalg.norm(tangent)), contactActive=True, powerDissNormal=damping * closing, powerDissTangent=tangent_power, powerDissDevice=device_damping * closing)
    output["powerDissTotal"] = output["powerDissNormal"] + output["powerDissTangent"] + output["powerDissDevice"]
    return output
