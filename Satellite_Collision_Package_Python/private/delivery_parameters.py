from __future__ import annotations

from dataclasses import asdict

import numpy as np

from satellite_collision.config import CollisionConfig, build_parameters


_KEY_MAP = {
    "angle_deg": "angle_deg",
    "relativeSpeed_mps": "relative_speed_mps", "deviceStiffness_Npm": "device_stiffness_npm", "deviceDamping_Nspm": "device_damping_nspm",
    "targetMass_kg": "target_mass_kg", "robotMass_kg": "robot_mass_kg", "targetPoint_m": "target_point_m", "robotPoint_m": "robot_point_m",
    "targetVelocity_mps": "target_velocity_mps", "targetRate_degps": "target_rate_degps", "robotRate_degps": "robot_rate_degps",
    "initialGap_m": "initial_gap_m", "inertiaMode": "inertia_mode", "targetInertia_kgm2": "target_inertia_kgm2", "robotInertia_kgm2": "robot_inertia_kgm2",
    "attitudeBandwidth_radps": "attitude_bandwidth_radps", "rateBandwidth_radps": "rate_bandwidth_radps", "currentBandwidth_radps": "current_bandwidth_radps",
    "wheelMaxTorque_Nm": "wheel_max_torque_nm", "wheelMaxCurrent_A": "wheel_max_current_a", "wheelMaxSpeed_rpm": "wheel_max_speed_rpm",
    "contactEnd_s": "contact_end_s", "totalEnd_s": "total_end_s", "normalStiffness": "normal_stiffness", "normalExponent": "normal_exponent", "normalDamping": "normal_damping",
    "tangentStiffness_Npm": "tangent_stiffness_npm", "tangentDamping_Nspm": "tangent_damping_nspm", "frictionCoefficient": "friction_coefficient",
    "deviceStroke_m": "device_stroke_m", "capturePenetration_m": "capture_penetration_m", "captureSpeed_mps": "capture_speed_mps", "captureOffset_m": "capture_offset_m",
    "maxStep_s": "max_step_s", "relativeTolerance": "relative_tolerance", "absoluteTolerance": "absolute_tolerance",
}


def config_from_matlab_case(case: dict) -> CollisionConfig:
    """Translate MATLAB cfg field names to immutable Python public inputs."""
    defaults = asdict(CollisionConfig())
    for matlab_key, python_key in _KEY_MAP.items():
        if matlab_key in case:
            value = case[matlab_key]
            defaults[python_key] = tuple(value) if python_key.endswith(("_m", "_mps", "_degps")) and np.asarray(value).ndim == 1 else value
    return CollisionConfig(**defaults)


def _parameter_dict(p) -> dict:
    return {"robot": {"mass": p.robot_mass, "inertia": p.robot_inertia, "r0": p.robot_r0, "q0": np.array([1., 0., 0., 0.]), "v0": p.robot_v0, "w0": p.robot_w0, "contactPointBody": p.robot_point}, "target": {"mass": p.target_mass, "inertia": p.target_inertia, "r0": p.target_r0, "q0": np.array([1., 0., 0., 0.]), "v0": p.target_v0, "w0": p.target_w0, "contactPointBody": p.target_point}, "contact": {"normalBodyTarget": p.normal_body_target, "normalStiffness": p.normal_stiffness, "normalExponent": p.normal_exponent, "normalDamping": p.normal_damping, "tangentStiffness": p.tangent_stiffness, "tangentDamping": p.tangent_damping, "frictionCoefficient": p.friction, "tangentRelaxTime": .03, "enableAttachment": True, "capturePenetration": p.capture_penetration, "captureVelocity": p.capture_velocity, "captureTangentialOffset": p.capture_offset}, "device": {"stiffness": p.device_stiffness, "damping": p.device_damping, "strokeMax": p.device_stroke}, "attachment": {"stiffness": p.device_stiffness, "damping": p.device_damping}, "sim": {"t0": 0., "tf": p.contact_end, "maxStep": p.max_step, "relTol": p.rtol, "absTol": p.atol}, "rigid": {"duration": p.total_end - p.contact_end}}


def _control_dict(c) -> dict:
    return {"axisMatrix": np.eye(3), "rotorInertiaKgm2": c.rotor_inertia, "maxTorqueNm": c.max_torque, "maxSpeedRadPerSec": c.max_speed, "initialWheelSpeedRadPerSec": np.zeros(3), "torqueConstantNmPerA": c.torque_constant, "backEmfConstantVPerRadPerSec": c.back_emf_constant, "motorResistanceOhm": c.resistance, "motorInductanceH": c.inductance, "motorMaxVoltageV": c.max_voltage, "motorMaxCurrentA": c.max_current, "currentLoopBandwidthRadPerSec": c.current_bandwidth, "currentLoopKp": c.current_kp, "currentLoopKi": c.current_ki, "attitudeKp": c.attitude_kp, "rateKd": c.rate_kd, "desiredRateRadPerSec": np.zeros(3)}


def delivery_parameters(case: dict) -> tuple[dict, dict]:
    """MATLAB `delivery_parameters.m`; return MATLAB-shaped parameter dictionaries."""
    p, control = build_parameters(config_from_matlab_case(case))
    return _parameter_dict(p), _control_dict(control)
