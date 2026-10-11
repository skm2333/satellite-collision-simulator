from __future__ import annotations

import numpy as np

from satellite_collision import run_case

from .compute_history import compute_history
from .compute_metrics import compute_metrics
from .delivery_parameters import config_from_matlab_case, delivery_parameters


def _case_from_parameters(parameters: dict, control: dict) -> dict:
    """Invert the delivery parameter mapping so this MATLAB-named function is standalone."""
    return {"relativeSpeed_mps": parameters["robot"]["v0"][0] - parameters["target"]["v0"][0], "angle_deg": np.rad2deg(np.arctan2(-parameters["contact"]["normalBodyTarget"][1], -parameters["contact"]["normalBodyTarget"][0])), "deviceStiffness_Npm": parameters["device"]["stiffness"], "deviceDamping_Nspm": parameters["device"]["damping"], "targetMass_kg": parameters["target"]["mass"], "robotMass_kg": parameters["robot"]["mass"], "targetPoint_m": parameters["target"]["contactPointBody"], "robotPoint_m": parameters["robot"]["contactPointBody"], "targetVelocity_mps": parameters["target"]["v0"], "targetRate_degps": np.rad2deg(parameters["target"]["w0"]), "robotRate_degps": np.rad2deg(parameters["robot"]["w0"]), "initialGap_m": -parameters["robot"]["r0"][0] + parameters["target"]["r0"][0] + parameters["target"]["contactPointBody"][0] - parameters["robot"]["contactPointBody"][0], "inertiaMode": "manual", "targetInertia_kgm2": parameters["target"]["inertia"], "robotInertia_kgm2": parameters["robot"]["inertia"], "attitudeBandwidth_radps": control["attitudeKp"][0, 0] / control["rateKd"][0, 0], "rateBandwidth_radps": control["rateKd"][0, 0] / parameters["target"]["inertia"][0, 0], "currentBandwidth_radps": control["currentLoopKi"] / control["motorResistanceOhm"], "wheelMaxTorque_Nm": control["maxTorqueNm"], "wheelMaxCurrent_A": control["motorMaxCurrentA"], "wheelMaxSpeed_rpm": control["maxSpeedRadPerSec"] * 60 / (2 * np.pi), "contactEnd_s": parameters["sim"]["tf"], "totalEnd_s": parameters["sim"]["tf"] + parameters["rigid"]["duration"], "normalStiffness": parameters["contact"]["normalStiffness"], "normalExponent": parameters["contact"]["normalExponent"], "normalDamping": parameters["contact"]["normalDamping"], "tangentStiffness_Npm": parameters["contact"]["tangentStiffness"], "tangentDamping_Nspm": parameters["contact"]["tangentDamping"], "frictionCoefficient": parameters["contact"]["frictionCoefficient"], "deviceStroke_m": parameters["device"]["strokeMax"], "capturePenetration_m": parameters["contact"]["capturePenetration"], "captureSpeed_mps": parameters["contact"]["captureVelocity"], "captureOffset_m": parameters["contact"]["captureTangentialOffset"], "maxStep_s": parameters["sim"]["maxStep"], "relativeTolerance": parameters["sim"]["relTol"], "absoluteTolerance": parameters["sim"]["absTol"]}


def simulate_controlled_rigid_attachment_case(parameters: dict, control: dict) -> dict:
    """MATLAB `simulate_controlled_rigid_attachment_case.m` public equivalent.

    SciPy's BDF solver replaces MATLAB `ode15s`; the three physical phases and
    capture event are implemented by the shared Python simulator.
    """
    result = run_case(config_from_matlab_case(_case_from_parameters(parameters, control)))
    contact_x = np.column_stack([result.contact_state, np.zeros((len(result.contact_state), 4))])
    history = compute_history(result.contact_time, contact_x, parameters, result.attached)
    metrics = compute_metrics(result.contact_time, contact_x, parameters, history, result.captured, result.capture_s if result.capture_s is not None else np.nan)
    output = {"params": parameters, "control": control, "attached": result.captured, "tAttach": result.capture_s if result.capture_s is not None else np.nan, "tRigid": result.rigidization_s if result.rigidization_s is not None else np.nan, "contact": {"t": result.contact_time, "x": contact_x, "history": history}, "attitude": {"tGlobal": result.attitude_time, "quaternion": result.attitude_quaternion, "bodyRateRadPerSec": result.attitude_rate, "bodyRateDegPerSec": np.rad2deg(result.attitude_rate)}, "wheel": {"time": result.attitude_time, "speedRadPerSec": result.wheel_speed, "speedRpm": result.wheel_speed * 60 / (2 * np.pi), "motorCurrentA": result.wheel_current}, "metrics": metrics, "pythonResult": result}
    return output
