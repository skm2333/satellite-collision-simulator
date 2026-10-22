"""Numerically efficient contact, capture, and post-capture simulation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

from .config import CollisionConfig, Control, Parameters, build_parameters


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


@dataclass
class Contact:
    force_robot: np.ndarray
    normal: np.ndarray
    normal_force_signed: float
    normal_force: float
    tangent_force: np.ndarray
    tangent_force_norm: float
    penetration: float
    gap: float
    v_rel: np.ndarray
    v_normal: float
    v_tangent: np.ndarray
    active: bool


@dataclass
class SimulationResult:
    config: CollisionConfig
    captured: bool
    first_contact_s: float | None
    capture_s: float | None
    rigidization_s: float | None
    contact_time: np.ndarray
    contact_state: np.ndarray
    attached: np.ndarray
    attitude_time: np.ndarray
    attitude_quaternion: np.ndarray
    attitude_rate: np.ndarray
    wheel_speed: np.ndarray
    wheel_current: np.ndarray
    wheel_integrator: np.ndarray
    control: Control
    params: Parameters

    def history(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        return _to_dataframes(self)

    def summary(self) -> pd.Series:
        contact, attitude, wheel = self.history()
        impact = contact["Impact"]
        active = contact["ContactActive"]
        first = self.first_contact_s
        peak_n = contact.loc[impact, "NormalForceMagnitude_N"].max() if impact.any() else np.nan
        peak_t = contact.loc[impact, "TangentForceMagnitude_N"].max() if impact.any() else np.nan
        return pd.Series({
            "Captured": self.captured,
            "FirstContactGlobal_s": first,
            "CaptureGlobal_s": self.capture_s,
            "CaptureDelay_s": (self.capture_s - first) if self.capture_s is not None and first is not None else np.nan,
            "RigidizationGlobal_s": self.rigidization_s,
            "ContactDataEndGlobal_s": self.contact_time[-1],
            "AttitudeDataEndGlobal_s": self.attitude_time[-1],
            "PeakImpactNormal_N": peak_n,
            "PeakImpactTangent_N": peak_t,
            "MaxCompression_mm": contact.loc[active, "NormalDeformation_mm"].clip(lower=0).max() if active.any() else np.nan,
            "MaxAbsTangentDisplacement_mm": contact.loc[active, "TangentDisplacement_mm"].abs().max() if active.any() else np.nan,
            "MaxAbsRoll_deg": attitude["Roll_deg"].abs().max(),
            "MaxAbsPitch_deg": attitude["Pitch_deg"].abs().max(),
            "MaxAbsYaw_deg": attitude["Yaw_deg"].abs().max(),
            "MaxAbsWheelTorque_Nm": wheel[["WheelTorqueX_Nm", "WheelTorqueY_Nm", "WheelTorqueZ_Nm"]].abs().to_numpy().max(),
            "MaxAbsWheelSpeed_rpm": wheel[["WheelSpeedX_rpm", "WheelSpeedY_rpm", "WheelSpeedZ_rpm"]].abs().to_numpy().max(),
        })


def _unpack(x: np.ndarray) -> tuple[np.ndarray, ...]:
    return x[0:3], quat_normalize(x[3:7]), x[7:10], x[10:13], x[13:16], quat_normalize(x[16:20]), x[20:23], x[23:26], x[26:29]


def _contact(x: np.ndarray, p: Parameters, attached: bool) -> Contact:
    rr, qr, vr, wr, rt, qt, vt, wt, xi = _unpack(x[:29])
    r_robot, r_target = quat_to_rotm(qr), quat_to_rotm(qt)
    arm_robot, arm_target = r_robot @ p.robot_point, r_target @ p.target_point
    normal = r_target @ normalize(p.normal_body_target)
    offset = rr + arm_robot - rt - arm_target
    gap = float(offset @ normal)
    penetration = max(-gap, 0.0)
    v_robot = vr + np.cross(r_robot @ wr, arm_robot)
    v_target = vt + np.cross(r_target @ wt, arm_target)
    v_rel = v_robot - v_target
    v_normal = float(v_rel @ normal)
    v_tangent = v_rel - v_normal * normal
    if attached:
        force = -p.device_stiffness * offset - p.device_damping * v_rel
        signed = float(force @ normal)
        tangent = force - signed * normal
        return Contact(force, normal, signed, abs(signed), tangent, np.linalg.norm(tangent), penetration, gap, v_rel, v_normal, v_tangent, True)
    outside = p.contact_radius is not None and np.linalg.norm(offset - gap * normal) > p.contact_radius
    if penetration <= 0 or outside:
        return Contact(np.zeros(3), normal, 0.0, 0.0, np.zeros(3), 0.0, penetration, gap, v_rel, v_normal, v_tangent, False)
    closing = max(-v_normal, 0.0)
    elastic = p.normal_stiffness * penetration ** p.normal_exponent
    damping = p.normal_damping * penetration ** p.normal_exponent * closing
    device = p.device_stiffness * min(penetration, p.device_stroke)
    device += p.device_damping * closing * float(penetration <= p.device_stroke)
    normal_force = max(elastic + damping + device, 0.0)
    xi = xi - (xi @ normal) * normal
    tangent = -p.tangent_stiffness * xi - p.tangent_damping * v_tangent
    limit = p.friction * normal_force
    tangent_norm = np.linalg.norm(tangent)
    if tangent_norm > limit and tangent_norm > 0:
        tangent *= limit / tangent_norm
    force = normal_force * normal + tangent
    return Contact(force, normal, normal_force, normal_force, tangent, np.linalg.norm(tangent), penetration, gap, v_rel, v_normal, v_tangent, True)


def _wheel_dynamics(q: np.ndarray, omega: np.ndarray, speed: np.ndarray, current: np.ndarray, integrator: np.ndarray, c: Control) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    q = quat_normalize(q)
    attitude_error = 2 * (1.0 if q[0] >= 0 else -1.0) * q[1:]
    body_command = -c.attitude_kp @ attitude_error - c.rate_kd @ omega
    raw_command = -body_command
    command = np.clip(raw_command, -c.max_torque, c.max_torque)
    command = np.where(((speed >= c.max_speed) & (command > 0)) | ((speed <= -c.max_speed) & (command < 0)), 0.0, command)
    current_command = np.clip(command / c.torque_constant, -c.max_current, c.max_current)
    current_error = current_command - current
    voltage_raw = c.resistance * current_command + c.back_emf_constant * speed + c.current_kp * current_error + c.current_ki * integrator
    voltage = np.clip(voltage_raw, -c.max_voltage, c.max_voltage)
    integrator_dot = current_error.copy()
    integrator_dot[((voltage >= c.max_voltage) & (current_error > 0)) | ((voltage <= -c.max_voltage) & (current_error < 0))] = 0.0
    current_dot = (voltage - c.resistance * current - c.back_emf_constant * speed) / c.inductance
    current_dot[((current >= c.max_current) & (current_dot > 0)) | ((current <= -c.max_current) & (current_dot < 0))] = 0.0
    torque = c.torque_constant * np.clip(current, -c.max_current, c.max_current)
    speed_dot = torque / c.rotor_inertia
    speed_dot[((speed >= c.max_speed) & (speed_dot > 0)) | ((speed <= -c.max_speed) & (speed_dot < 0))] = 0.0
    torque[speed_dot == 0] = 0.0
    return speed_dot, current_dot, integrator_dot, {"torque": torque, "command": command, "reaction": -torque, "voltage": voltage}


def _two_body_rhs(_: float, x: np.ndarray, p: Parameters, c: Control, attached: bool) -> np.ndarray:
    mechanical = x[:29]
    rr, qr, vr, wr, rt, qt, vt, wt, xi = _unpack(mechanical)
    contact = _contact(mechanical, p, attached)
    force_robot = contact.force_robot
    tau_robot = np.cross(p.robot_point, quat_to_rotm(qr).T @ force_robot)
    tau_target = np.cross(p.target_point, quat_to_rotm(qt).T @ (-force_robot))
    dw_robot = np.linalg.solve(p.robot_inertia, tau_robot - np.cross(wr, p.robot_inertia @ wr))
    dw_target = np.linalg.solve(p.target_inertia, tau_target - np.cross(wt, p.target_inertia @ wt))
    speed_dot, current_dot, integrator_dot, d = _wheel_dynamics(qt, wt, x[29:32], x[32:35], x[35:38], c)
    wheel_momentum = c.rotor_inertia * x[29:32]
    dw_target += np.linalg.solve(p.target_inertia, d["reaction"] - np.cross(wt, wheel_momentum))
    xi_dot = np.zeros(3) if attached else (contact.v_tangent if contact.active else -xi / 0.03)
    return np.r_[vr, quat_derivative(qr, wr), force_robot / p.robot_mass, dw_robot, vt, quat_derivative(qt, wt), -force_robot / p.target_mass, dw_target, xi_dot, speed_dot, current_dot, integrator_dot]


def _capture_event(_: float, x: np.ndarray, p: Parameters) -> float:
    contact = _contact(x[:29], p, False)
    tangential_offset = np.linalg.norm((x[:3] + quat_to_rotm(x[3:7]) @ p.robot_point) - (x[13:16] + quat_to_rotm(x[16:20]) @ p.target_point) - contact.gap * contact.normal)
    return max(np.linalg.norm(contact.v_rel) - p.capture_velocity, p.capture_penetration - contact.penetration, tangential_offset - p.capture_offset)


ENGINE_VERSION = "scheduled-contact-patch-2026-10-21"


def _validate_composite_inertia(inertia: np.ndarray) -> np.ndarray:
    """Validate the constant inertia used by the rigid composite stage."""
    inertia = np.asarray(inertia, dtype=float)
    if inertia.shape != (3, 3):
        raise ValueError(f"Composite inertia must have shape (3, 3), got {inertia.shape}.")
    if not np.all(np.isfinite(inertia)):
        raise ValueError("Composite inertia contains non-finite values.")
    if not np.allclose(inertia, inertia.T):
        raise ValueError("Composite inertia must be symmetric.")
    if np.any(np.linalg.eigvalsh(inertia) <= 0.0):
        raise ValueError("Composite inertia must be positive definite.")
    return inertia


def _merge_state(x: np.ndarray, p: Parameters, c: Control) -> tuple[np.ndarray, np.ndarray]:
    rr, qr, vr, wr, rt, qt, vt, wt, _ = _unpack(x[:29])
    total_mass = p.robot_mass + p.target_mass
    com = (p.robot_mass * rr + p.target_mass * rt) / total_mass
    vcom = (p.robot_mass * vr + p.target_mass * vt) / total_mass
    r_robot, r_target = quat_to_rotm(qr), quat_to_rotm(qt)
    arm_r, arm_t = rr - com, rt - com
    def parallel_axis(mass: float, arm: np.ndarray) -> np.ndarray:
        return mass * (np.dot(arm, arm) * np.eye(3) - np.outer(arm, arm))
    i_inertial = r_robot @ p.robot_inertia @ r_robot.T + parallel_axis(p.robot_mass, arm_r) + r_target @ p.target_inertia @ r_target.T + parallel_axis(p.target_mass, arm_t)
    i_body = _validate_composite_inertia(r_target.T @ i_inertial @ r_target)
    wheel_momentum = c.rotor_inertia * x[29:32]
    angular = r_robot @ p.robot_inertia @ wr + np.cross(arm_r, p.robot_mass * (vr - vcom)) + r_target @ (p.target_inertia @ wt + wheel_momentum) + np.cross(arm_t, p.target_mass * (vt - vcom))
    omega = np.linalg.solve(i_body, r_target.T @ angular - wheel_momentum)
    # Translation is decoupled from the attitude/wheel subsystem and is not
    # exposed by SimulationResult after rigidization, so only the 16 dynamic
    # attitude and actuator states are integrated in the composite stage.
    composite_state = np.r_[qt, omega, x[29:38]]
    return composite_state, i_body


def _composite_rhs(t: float, x: np.ndarray, c: Control, inertia: np.ndarray) -> np.ndarray:
    if x.shape != (16,):
        raise ValueError(f"Composite attitude state must have 16 elements, got shape {x.shape}.")
    layout = "quaternion[0:4], angular_velocity[4:7], wheel_speed[7:10], current[10:13], integrator[13:16]"
    if not np.all(np.isfinite(x)):
        bad = np.flatnonzero(~np.isfinite(x)).tolist()
        raise FloatingPointError(f"Non-finite composite attitude state at t={t:.17g}; indices={bad}; layout={layout}.")
    q, omega, speed, current, integrator = quat_normalize(x[0:4]), x[4:7], x[7:10], x[10:13], x[13:16]
    speed_dot, current_dot, integrator_dot, d = _wheel_dynamics(q, omega, speed, current, integrator, c)
    momentum = inertia @ omega + c.rotor_inertia * speed
    omega_dot = np.linalg.solve(inertia, d["reaction"] - np.cross(omega, momentum))
    derivative = np.r_[quat_derivative(q, omega), omega_dot, speed_dot, current_dot, integrator_dot]
    if not np.all(np.isfinite(derivative)):
        bad = np.flatnonzero(~np.isfinite(derivative)).tolist()
        raise FloatingPointError(f"Non-finite composite attitude derivative at t={t:.17g}; indices={bad}; layout={layout}.")
    return derivative


def _normalize_quaternions(states: np.ndarray, start: int) -> np.ndarray:
    states = states.copy()
    for row in states:
        row[start:start + 4] = quat_normalize(row[start:start + 4])
    return states


def run_case(config: CollisionConfig) -> SimulationResult:
    """Run one configuration using stiff adaptive integration and capture events."""
    p, c = build_parameters(config)
    x0 = np.r_[p.robot_r0, [1.0, 0.0, 0.0, 0.0], p.robot_v0, p.robot_w0, p.target_r0, [1.0, 0.0, 0.0, 0.0], p.target_v0, p.target_w0, np.zeros(3), np.zeros(9)]
    max_step = min(p.max_step, 1.0 / c.current_bandwidth)
    event = lambda t, x: _capture_event(t, x, p)
    event.terminal = True
    event.direction = -1
    impact = solve_ivp(lambda t, x: _two_body_rhs(t, x, p, c, False), (0.0, p.contact_end), x0, method="BDF", rtol=p.rtol, atol=p.atol, max_step=max_step, events=event)
    if not impact.success:
        raise RuntimeError(f"碰撞阶段积分失败：{impact.message}")
    captured = len(impact.t_events[0]) > 0
    first_contact = _first_contact_time(impact.t, impact.y.T, p)
    if not captured:
        states = _normalize_quaternions(impact.y.T, 3)
        states = _normalize_quaternions(states, 16)
        return SimulationResult(config, False, first_contact, None, None, impact.t, states[:, :29], np.zeros(len(impact.t), dtype=bool), impact.t, states[:, 16:20], states[:, 23:26], states[:, 29:32], states[:, 32:35], states[:, 35:38], c, p)
    capture_time = float(impact.t_events[0][-1])
    attached = solve_ivp(lambda t, x: _two_body_rhs(t, x, p, c, True), (capture_time, p.contact_end), impact.y_events[0][-1], method="BDF", rtol=p.rtol, atol=p.atol, max_step=max_step)
    if not attached.success:
        raise RuntimeError(f"柔性附着阶段积分失败：{attached.message}")
    transition_t = np.r_[impact.t, attached.t[1:]]
    transition_x = np.vstack([impact.y.T, attached.y.T[1:]])
    transition_x = _normalize_quaternions(_normalize_quaternions(transition_x, 3), 16)
    attached_flags = np.r_[np.zeros(len(impact.t), dtype=bool), np.ones(len(attached.t) - 1, dtype=bool)]
    rigid_t = transition_t[-1]
    composite_state, composite_inertia = _merge_state(transition_x[-1], p, c)
    composite = solve_ivp(lambda t, x: _composite_rhs(t, x, c, composite_inertia), (rigid_t, config.total_end_s), composite_state, method="BDF", rtol=p.rtol, atol=p.atol, max_step=max_step)
    if not composite.success:
        raise RuntimeError(f"刚性控制阶段积分失败：{composite.message}")
    composite_x = _normalize_quaternions(composite.y.T, 0)
    global_t = np.r_[transition_t, composite.t[1:]]
    return SimulationResult(config, True, first_contact, capture_time, rigid_t, transition_t, transition_x[:, :29], attached_flags, global_t, np.vstack([transition_x[:, 16:20], composite_x[1:, 0:4]]), np.vstack([transition_x[:, 23:26], composite_x[1:, 4:7]]), np.vstack([transition_x[:, 29:32], composite_x[1:, 7:10]]), np.vstack([transition_x[:, 32:35], composite_x[1:, 10:13]]), np.vstack([transition_x[:, 35:38], composite_x[1:, 13:16]]), c, p)


def _first_contact_time(time: np.ndarray, states: np.ndarray, p: Parameters) -> float | None:
    for t, state in zip(time, states):
        if _contact(state[:29], p, False).active:
            return float(t)
    return None


def _relative_euler(quaternions: np.ndarray) -> np.ndarray:
    reference = quat_to_rotm(quaternions[0]).T
    eulers: list[np.ndarray] = []
    for q in quaternions:
        r = reference @ quat_to_rotm(q)
        pitch = np.arcsin(np.clip(-r[2, 0], -1.0, 1.0))
        roll = np.arctan2(r[2, 1], r[2, 2])
        yaw = np.arctan2(r[1, 0], r[0, 0])
        eulers.append(np.array([roll, pitch, yaw]))
    return np.rad2deg(np.unwrap(np.asarray(eulers), axis=0))


def _to_dataframes(result: SimulationResult) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n = len(result.contact_time)
    rows: list[dict[str, Any]] = []
    for time, state, attached in zip(result.contact_time, result.contact_state, result.attached):
        contact = _contact(state, result.params, bool(attached))
        target_y = quat_to_rotm(state[16:20]) @ np.array([0.0, 1.0, 0.0])
        tangent = normalize(target_y - (target_y @ contact.normal) * contact.normal)
        offset = state[:3] + quat_to_rotm(state[3:7]) @ result.params.robot_point - state[13:16] - quat_to_rotm(state[16:20]) @ result.params.target_point
        rows.append({"TimeGlobal_s": time, "ContactActive": contact.active, "Attached": attached, "Impact": contact.active and not attached, "NormalForceSigned_N": contact.normal_force_signed, "NormalForceMagnitude_N": contact.normal_force, "Tangent1ForceSigned_N": contact.tangent_force @ tangent, "TangentForceMagnitude_N": contact.tangent_force_norm, "NormalDeformation_mm": -1000 * contact.gap, "TangentDisplacement_mm": 1000 * (offset @ tangent), "NormalRelativeVelocity_mps": contact.v_normal, "Tangent1Velocity_mps": contact.v_tangent @ tangent, "TangentSpeedMagnitude_mps": np.linalg.norm(contact.v_tangent)})
    contact_df = pd.DataFrame(rows)
    # Preserve the full tangential offset, not just its first projection.
    slip = []
    for state in result.contact_state:
        rotation = quat_to_rotm(state[16:20])
        normal = rotation @ normalize(result.params.normal_body_target)
        offset = state[:3] + quat_to_rotm(state[3:7]) @ result.params.robot_point - state[13:16] - rotation @ result.params.target_point
        slip.append(1000 * np.linalg.norm(offset - np.dot(offset, normal) * normal))
    contact_df["TangentDisplacementMagnitude_mm"] = slip
    euler = _relative_euler(result.attitude_quaternion)
    attitude_df = pd.DataFrame({"TimeGlobal_s": result.attitude_time, "Roll_deg": euler[:, 0], "Pitch_deg": euler[:, 1], "Yaw_deg": euler[:, 2], "BodyRateX_degps": np.rad2deg(result.attitude_rate[:, 0]), "BodyRateY_degps": np.rad2deg(result.attitude_rate[:, 1]), "BodyRateZ_degps": np.rad2deg(result.attitude_rate[:, 2])})
    attitude_df[["Qw", "Qx", "Qy", "Qz"]] = result.attitude_quaternion
    torques = np.empty_like(result.wheel_speed)
    voltages = np.empty_like(result.wheel_speed)
    for i, (q, w, speed, current, integ) in enumerate(zip(result.attitude_quaternion, result.attitude_rate, result.wheel_speed, result.wheel_current, result.wheel_integrator)):
        _, _, _, diagnostics = _wheel_dynamics(q, w, speed, current, integ, result.control)
        torques[i], voltages[i] = diagnostics["torque"], diagnostics["voltage"]
    wheel_df = pd.DataFrame({"TimeGlobal_s": result.attitude_time, "WheelTorqueX_Nm": torques[:, 0], "WheelTorqueY_Nm": torques[:, 1], "WheelTorqueZ_Nm": torques[:, 2], "WheelSpeedX_rpm": result.wheel_speed[:, 0] * 60 / (2 * np.pi), "WheelSpeedY_rpm": result.wheel_speed[:, 1] * 60 / (2 * np.pi), "WheelSpeedZ_rpm": result.wheel_speed[:, 2] * 60 / (2 * np.pi), "MotorCurrentX_A": result.wheel_current[:, 0], "MotorCurrentY_A": result.wheel_current[:, 1], "MotorCurrentZ_A": result.wheel_current[:, 2], "MotorVoltageX_V": voltages[:, 0], "MotorVoltageY_V": voltages[:, 1], "MotorVoltageZ_V": voltages[:, 2]})
    return contact_df, attitude_df, wheel_df


def run_sweep(parameter: str, values: list[float], base: CollisionConfig | None = None) -> list[SimulationResult]:
    """Run a one-dimensional parameter sweep without mutable global state."""
    base = base or CollisionConfig()
    if parameter not in CollisionConfig.__dataclass_fields__:
        raise ValueError(f"Unknown CollisionConfig parameter: {parameter}")
    return [run_case(replace(base, **{parameter: value})) for value in values]
