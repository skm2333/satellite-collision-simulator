from __future__ import annotations

import numpy as np

from .combined_geometry import combined_geometry
from .contact_model import contact_model
from .mechanical_energy import mechanical_energy
from .unpack_state import unpack_state


def _masked_max(values: np.ndarray, mask: np.ndarray) -> float:
    return float(np.max(values[mask])) if np.any(mask) else 0.0


def compute_metrics(time: np.ndarray, states: np.ndarray, parameters: dict, history: dict, attached: bool, capture_time: float) -> dict:
    """MATLAB `compute_metrics.m`, including energy and geometry diagnostics."""
    initial, final = unpack_state(states[0]), unpack_state(states[-1])
    c0, cf = contact_model(states[0], parameters, False), contact_model(states[-1], parameters, attached)
    g0, gf = combined_geometry(initial, c0, parameters), combined_geometry(final, cf, parameters)
    e0, ef = mechanical_energy(initial, parameters), mechanical_energy(final, parameters)
    energy = states[-1, 29:33]
    impact = history["impact"]
    return {"attached": attached, "tAttach": capture_time, "peakNormalForce": _masked_max(history["normalForce"], impact), "peakTangentialForce": _masked_max(history["tangentialForce"], impact), "peakTargetMoment": _masked_max(history["targetMoment"], impact), "peakRobotMoment": _masked_max(history["robotMoment"], impact), "peakTotalContactForce": float(np.max(history["forceNorm"])), "peakAttachedConstraintForce": _masked_max(history["forceNorm"], history["attached"]), "peakAttachedTargetMoment": _masked_max(history["targetMoment"], history["attached"]), "initialMechanicalEnergy": e0, "finalMechanicalEnergy": ef, "kineticEnergyLoss": e0 - ef, "kineticEnergyLossRatio": (e0 - ef) / max(e0, np.finfo(float).eps), "dissipatedEnergyIntegrated": energy[0], "normalDampingEnergy": energy[1], "tangentDissipatedEnergy": energy[2], "deviceDissipatedEnergy": energy[3], "energyDissipationRatio": energy[0] / max(e0, np.finfo(float).eps), "deviceEnergyRatio": energy[3] / max(energy[0], np.finfo(float).eps), "energyBalanceResidual": (e0 - ef - energy[0]) / max(e0, np.finfo(float).eps), "residualTargetOmega": float(np.linalg.norm(final["wTarget"])), "residualRobotOmega": float(np.linalg.norm(final["wRobot"])), "residualRelativeOmega": float(np.linalg.norm(cf["Rrobot"] @ final["wRobot"] - cf["Rtarget"] @ final["wTarget"])), "initialComOffset": g0["comOffset"], "initialEquivalentInertiaNormal": g0["equivalentInertiaNormal"], "initialTargetLeverArm": g0["targetLeverArm"], "initialRobotLeverArm": g0["robotLeverArm"], "finalComOffset": gf["comOffset"], "finalEquivalentInertiaNormal": gf["equivalentInertiaNormal"], "finalTargetLeverArm": gf["targetLeverArm"], "finalRobotLeverArm": gf["robotLeverArm"], "equivalentInertiaNormal": g0["equivalentInertiaNormal"], "targetLeverArm": g0["targetLeverArm"], "robotLeverArm": g0["robotLeverArm"], "loadTangentialToNormal": _masked_max(history["loadTangentialToNormalImpact"], impact), "loadTangentialToNormalAllPhases": float(np.max(history["loadTangentialToNormal"])), "maxPenetration": float(np.max(history["penetration"])), "duration": float(time[-1] - time[0])}
