"""Independent six-DOF reference solution for the thesis contact model."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from .reference_config import MODEL_REVISION, ReferenceConfig
from .rotation import normalize, quat_derivative, quat_normalize, quat_to_rotm


R_POS, R_QUAT, R_VEL, R_OMEGA = slice(0, 3), slice(3, 7), slice(7, 10), slice(10, 13)
T_POS, T_QUAT, T_VEL, T_OMEGA = slice(13, 16), slice(16, 20), slice(20, 23), slice(23, 26)
STROKE, XI = 26, slice(27, 30)
DISSIPATION, IMPULSE = 30, slice(31, 34)
STATE_SIZE = 34
GATE_TOL = 1e-10  # Dimensionless margin for equality in gate comparisons.


@dataclass(frozen=True)
class ReferenceEvent:
    name: str
    time: float


@dataclass
class ReferenceResult:
    config: ReferenceConfig
    history: pd.DataFrame
    events: tuple[ReferenceEvent, ...]
    status: str
    handoff_energy_j: float | None


@dataclass
class Geometry:
    robot_rotation: np.ndarray
    target_rotation: np.ndarray
    robot_arm: np.ndarray
    target_arm: np.ndarray
    axis: np.ndarray
    normal: np.ndarray
    target_spin: np.ndarray
    displacement: np.ndarray
    base_velocity: np.ndarray  # Interface relative velocity at zero slider rate.
    gap: float
    projection: float

    def tangent(self, vector):
        return vector - np.dot(self.normal, vector) * self.normal


@dataclass
class Contact:
    force: np.ndarray
    tangential_force: np.ndarray
    normal_force: float
    relative_velocity: np.ndarray
    tangential_velocity: np.ndarray
    deformation_rate: np.ndarray
    slip_velocity: np.ndarray
    closing_speed: float
    stroke_rate: float
    stop_force: float = 0.0
    lower_stop_force: float = 0.0


@dataclass
class Connection:
    force: np.ndarray
    moment: np.ndarray
    position: np.ndarray
    angle: np.ndarray
    velocity: np.ndarray
    spin: np.ndarray


@dataclass
class Capture:
    time: float
    force_in_target_frame: np.ndarray
    rest_position: np.ndarray
    rest_rotation: np.ndarray


@dataclass(frozen=True)
class Phase:
    name: str
    stop: str = "free"
    handoff: bool = False


class DissipationPower(NamedTuple):
    normal_dissipation_w: float = 0.0
    tangent_damping_dissipation_w: float = 0.0
    slip_dissipation_w: float = 0.0
    buffer_dissipation_w: float = 0.0
    tangent_decay_dissipation_w: float = 0.0
    weighted_connection_dissipation_w: float = 0.0


class EnergyTerms(NamedTuple):
    kinetic_energy_j: float
    tangent_elastic_energy_j: float
    buffer_elastic_energy_j: float
    weighted_contact_energy_j: float
    weighted_connection_energy_j: float


def _body_moments(g, force, couple):
    """Resolve COM moments, including the target-side anchor correction."""
    return (
        g.robot_rotation.T @ (np.cross(g.robot_arm, force) + couple),
        g.target_rotation.T @ (-np.cross(g.target_arm + g.displacement, force) - couple),
    )


class Model:
    def __init__(self, config: ReferenceConfig):
        self.c = config
        self.axis_body = normalize(np.asarray(config.guide_axis))
        self.normal_body = normalize(np.asarray(config.target_normal))
        self.jr = np.asarray(config.robot_inertia)
        self.jt = np.asarray(config.target_inertia)
        self.capture: Capture | None = None

    def initial_state(self):
        c = self.c
        x = np.zeros(STATE_SIZE)
        x[R_QUAT] = quat_normalize(np.asarray(c.robot_quaternion))
        x[T_QUAT] = quat_normalize(np.asarray(c.target_quaternion))
        rr, rt = quat_to_rotm(x[R_QUAT]), quat_to_rotm(x[T_QUAT])
        normal = rt @ self.normal_body
        x[T_POS] = c.target_position
        if c.robot_position is None:
            offset = np.asarray(c.initial_offset)
            x[R_POS] = (
                x[T_POS] + rt @ c.target_contact - rr @ c.robot_contact
                - c.initial_stroke * (rr @ self.axis_body)
                + c.initial_gap * normal + offset - np.dot(offset, normal) * normal
            )
        else:
            x[R_POS] = c.robot_position
        deformation = np.asarray(c.initial_tangent_deformation)
        normal_component = float(normal @ deformation)
        if abs(normal_component) > 1e-12:
            raise ValueError("初始切向可恢复变形必须位于初始目标切平面内。")
        x[XI] = deformation - normal_component * normal
        x[R_VEL], x[T_VEL] = c.robot_velocity, c.target_velocity
        x[R_OMEGA], x[T_OMEGA] = c.robot_omega, c.target_omega
        x[STROKE] = c.initial_stroke
        return x

    def geometry(self, x):
        c = self.c
        rr, rt = quat_to_rotm(x[R_QUAT]), quat_to_rotm(x[T_QUAT])
        axis, normal = rr @ self.axis_body, rt @ self.normal_body
        robot_arm = rr @ (c.robot_contact + x[STROKE] * self.axis_body)
        target_arm = rt @ c.target_contact
        displacement = x[R_POS] - x[T_POS] + robot_arm - target_arm
        wr, wt = rr @ x[R_OMEGA], rt @ x[T_OMEGA]
        base_velocity = (
            x[R_VEL] - x[T_VEL] + np.cross(wr, robot_arm)
            - np.cross(wt, target_arm + displacement)
        )
        return Geometry(
            rr, rt, robot_arm, target_arm, axis, normal, wt,
            displacement, base_velocity, float(normal @ displacement), float(normal @ axis),
        )

    def contact(self, x, g: Geometry, phase: Phase):
        c = self.c
        depth_power = max(-g.gap, 0.0) ** c.normal_exponent if phase.name == "C" else 0.0
        elastic_force = c.normal_stiffness * depth_power
        xi = g.tangent(x[XI])
        base_tangent = g.tangent(g.base_velocity)
        axis_tangent = g.tangent(g.axis)
        base_normal_speed = float(g.normal @ g.base_velocity)

        def evaluate(rate):
            closing = max(-base_normal_speed - g.projection * rate, 0.0)
            normal_force = elastic_force + c.normal_damping * depth_power * closing
            tangent_speed = base_tangent + rate * axis_tangent
            trial = -c.tangent_stiffness * xi - c.tangent_damping * tangent_speed
            tangential = trial
            magnitude = np.linalg.norm(trial)
            limit = c.friction * normal_force
            if magnitude > limit:
                tangential = trial * (limit / magnitude)
            slip = (tangential - trial) / c.tangent_damping
            return Contact(
                normal_force * g.normal + tangential, tangential, normal_force,
                g.base_velocity + rate * g.axis, tangent_speed,
                tangent_speed - slip, slip, closing, rate,
            )

        if depth_power > 0 and g.projection <= 0:
            raise ValueError("Active contact requires a positive guide-to-normal projection.")
        spring_force = c.buffer_stiffness * x[STROKE]
        if phase.stop != "free":
            contact = evaluate(0.0)
            drive = float(g.axis @ contact.force) - spring_force
            if phase.stop == "upper":
                contact.stop_force = max(drive, 0.0)
            else:
                contact.lower_stop_force = max(-drive, 0.0)
            return contact
        if depth_power == 0:
            return evaluate(-spring_force / c.buffer_damping)

        # The normal load changes the friction limit. Bound that contribution
        # before using a single bracketed root as the continuous slider branch.
        friction_coupling = c.friction * np.linalg.norm(axis_tangent) - g.projection
        adverse_slope = max(friction_coupling, 0.0) * c.normal_damping * depth_power * g.projection
        lower_slope = c.buffer_damping - adverse_slope
        if lower_slope <= 0:
            raise ValueError("A unique slider rate cannot be certified for this contact state.")

        def residual(rate):
            return float(g.axis @ evaluate(rate).force) - spring_force - c.buffer_damping * rate

        at_zero = residual(0.0)
        if abs(at_zero) <= c.root_force_tol:
            return evaluate(0.0)
        bound = 2.0 * at_zero / lower_slope
        rate = brentq(residual, min(0.0, bound), max(0.0, bound), xtol=1e-15)
        if abs(residual(rate)) > c.root_force_tol:
            raise RuntimeError("Slider force balance did not reach the configured tolerance.")
        return evaluate(rate)

    def contact_start_phase(self, x):
        stroke, c = x[STROKE], self.c
        if 0.0 < stroke < c.max_stroke:
            return Phase("C")
        g = self.geometry(x)
        stop = "lower" if stroke <= 0.0 else "upper"
        held = self.contact(x, g, Phase("C", stop=stop))
        drive = float(g.axis @ held.force) - c.buffer_stiffness * stroke
        releases = drive > c.root_force_tol if stop == "lower" else drive < 0.0
        return Phase("C", "free" if releases else stop)

    def capture_gate(self, x, phase):
        g = self.geometry(x)
        contact = self.contact(x, g, phase)
        c = self.c
        return max(
            np.linalg.norm(contact.relative_velocity) / c.capture_speed - 1.0,
            1.0 - max(-g.gap, 0.0) / c.capture_depth,
            np.linalg.norm(g.tangent(g.displacement)) / c.capture_offset - 1.0,
        ) - GATE_TOL

    def connection(self, x, g: Geometry):
        c, cap = self.c, self.capture
        rt = g.target_rotation
        local_position = rt.T @ g.displacement
        position = local_position - cap.rest_position
        # Eq. (2-45): g.base_velocity already uses the rotating target velocity
        # field at the locked robot anchor, including the transport term.
        velocity = rt.T @ g.base_velocity
        spin = rt.T @ (g.robot_rotation @ x[R_OMEGA]) - x[T_OMEGA]
        angle = Rotation.from_matrix(rt.T @ g.robot_rotation @ cap.rest_rotation.T).as_rotvec()
        return Connection(
            -rt @ (c.translation_stiffness * position + c.translation_damping * velocity),
            -rt @ (c.rotation_stiffness * angle + c.rotation_damping * spin),
            position, angle, velocity, spin,
        )

    def stability_gate(self, x):
        a, c = self.connection(x, self.geometry(x)), self.c
        return max(
            np.linalg.norm(a.position) / c.stable_position,
            np.linalg.norm(a.angle) / c.stable_angle,
            np.linalg.norm(a.velocity) / c.stable_speed,
            np.linalg.norm(a.spin) / c.stable_spin,
        ) - 1.0 - GATE_TOL

    def loads(self, t, x, g, phase):
        if phase.name in ("A", "C"):
            contact = self.contact(x, g, phase)
            return contact.force, np.zeros(3), 0.0, contact, None
        connection = self.connection(x, g)
        if phase.handoff:
            weight = float(np.clip((t - self.capture.time) / self.c.handoff_time, 0.0, 1.0))
            frozen = g.target_rotation @ self.capture.force_in_target_frame
            return (1.0 - weight) * frozen, weight * connection.force, weight, None, connection
        return np.zeros(3), connection.force, 1.0, None, connection

    def rhs(self, t, x, phase):
        c = self.c
        g = self.geometry(x)
        fc, fa, weight, contact, connection = self.loads(t, x, g, phase)
        force = fc + fa
        couple = weight * connection.moment if connection is not None else np.zeros(3)
        tr, tt = _body_moments(g, force, couple)
        dx = np.zeros_like(x)
        dx[R_POS], dx[T_POS] = x[R_VEL], x[T_VEL]
        dx[R_VEL], dx[T_VEL] = force / c.robot_mass, -force / c.target_mass
        dx[R_QUAT] = quat_derivative(x[R_QUAT], x[R_OMEGA])
        dx[T_QUAT] = quat_derivative(x[T_QUAT], x[T_OMEGA])
        dx[R_OMEGA] = (tr - np.cross(x[R_OMEGA], self.jr * x[R_OMEGA])) / self.jr
        dx[T_OMEGA] = (tt - np.cross(x[T_OMEGA], self.jt * x[T_OMEGA])) / self.jt
        dx[IMPULSE] = fc
        xi = g.tangent(x[XI])
        dx[XI] = np.cross(g.target_spin, xi)

        if contact is not None:
            dx[STROKE] = contact.stroke_rate
            if phase.name == "C":
                dx[XI] += contact.deformation_rate
            else:
                dx[XI] -= xi / c.tangent_decay
        dx[DISSIPATION] = sum(self.dissipation_power(g, phase, xi, weight, contact, connection))
        return dx

    def dissipation_power(self, g, phase, xi, weight, contact, connection):
        c = self.c
        if connection is not None:
            return DissipationPower(weighted_connection_dissipation_w=weight * (
                c.translation_damping * (connection.velocity @ connection.velocity)
                + c.rotation_damping * (connection.spin @ connection.spin)
            ))
        buffer = c.buffer_damping * contact.stroke_rate ** 2
        if phase.name == "A":
            return DissipationPower(
                buffer_dissipation_w=buffer,
                tangent_decay_dissipation_w=c.tangent_stiffness * (xi @ xi) / c.tangent_decay,
            )
        return DissipationPower(
            normal_dissipation_w=(
                c.normal_damping * max(-g.gap, 0.0) ** c.normal_exponent * contact.closing_speed ** 2
            ),
            tangent_damping_dissipation_w=c.tangent_damping * (contact.deformation_rate @ contact.deformation_rate),
            slip_dissipation_w=c.friction * contact.normal_force * np.linalg.norm(contact.slip_velocity),
            buffer_dissipation_w=buffer,
        )

    def energy_terms(self, x, g, phase, weight, connection):
        c = self.c
        kinetic = (
            c.robot_mass * (x[R_VEL] @ x[R_VEL])
            + c.target_mass * (x[T_VEL] @ x[T_VEL])
            + self.jr @ x[R_OMEGA] ** 2 + self.jt @ x[T_OMEGA] ** 2
        ) / 2
        contact_energy = connection_energy = 0.0
        if phase.name == "C" or phase.handoff:
            contact_energy = (1.0 - weight) * c.normal_stiffness * max(-g.gap, 0.0) ** (
                c.normal_exponent + 1.0
            ) / (c.normal_exponent + 1.0)
        if connection is not None:
            connection_energy = weight * (
                c.translation_stiffness * (connection.position @ connection.position)
                + c.rotation_stiffness * (connection.angle @ connection.angle)
            ) / 2
        return EnergyTerms(
            kinetic, 0.5 * c.tangent_stiffness * (x[XI] @ x[XI]),
            0.5 * c.buffer_stiffness * x[STROKE] ** 2, contact_energy, connection_energy,
        )

    def energy(self, t, x, phase):
        g = self.geometry(x)
        _, _, weight, _, connection = self.loads(t, x, g, phase)
        return sum(self.energy_terms(x, g, phase, weight, connection))

    def diagnostics(self, t, x, phase):
        c = self.c
        g = self.geometry(x)
        fc, fa, weight, contact, connection = self.loads(t, x, g, phase)
        zero = np.zeros(3)
        couple = weight * connection.moment if connection is not None else zero
        contact_moment_r, contact_moment_t = _body_moments(g, fc, zero)
        connection_moment_r, connection_moment_t = _body_moments(g, fa, couple)
        xi = g.tangent(x[XI])
        power = self.dissipation_power(g, phase, xi, weight, contact, connection)
        energy = self.energy_terms(x, g, phase, weight, connection)
        contact_velocity = contact.relative_velocity if contact is not None else g.base_velocity
        tangent_force = g.tangent(fc)
        position_error_rate = np.linalg.norm(connection.velocity) if connection else np.nan
        momentum_r, momentum_t = c.robot_mass * x[R_VEL], c.target_mass * x[T_VEL]
        angular_momentum = (
            np.cross(x[R_POS], momentum_r) + np.cross(x[T_POS], momentum_t)
            + g.robot_rotation @ (self.jr * x[R_OMEGA])
            + g.target_rotation @ (self.jt * x[T_OMEGA])
        )
        row = {
            "time_s": t, "phase": phase.name, "in_handoff": phase.handoff,
            "slider_state": "locked" if phase.name in ("H", "S") else phase.stop,
            "contact_weight": (
                1.0 - weight if phase.name != "A" else 0.0
            ),
            "connection_weight": weight, "gap_m": g.gap, "penetration_m": max(-g.gap, 0.0),
            "zero_stroke_gap_m": g.gap - g.projection * x[STROKE],
            "stroke_m": x[STROKE], "stroke_remaining_m": c.max_stroke - x[STROKE],
            "guide_projection": g.projection,
            "stroke_rate_mps": contact.stroke_rate if contact else 0.0,
            "stop_force_n": contact.stop_force if contact else 0.0,
            "lower_stop_force_n": contact.lower_stop_force if contact else 0.0,
            "normal_force_n": float(g.normal @ fc),
            "tangent_force_magnitude_n": np.linalg.norm(tangent_force),
            "contact_force_n": np.linalg.norm(fc), "connection_force_n": np.linalg.norm(fa),
            "connection_moment_nm": weight * np.linalg.norm(connection.moment) if connection else 0.0,
            "tangent_offset_m": np.linalg.norm(g.tangent(g.displacement)),
            "normal_relative_velocity_mps": float(g.normal @ contact_velocity),
            "tangent_speed_mps": np.linalg.norm(contact.tangential_velocity) if contact else np.nan,
            "tangent_dissipation_w": power.tangent_damping_dissipation_w + power.slip_dissipation_w,
            "position_error_m": np.linalg.norm(connection.position) if connection else np.nan,
            "angle_error_rad": np.linalg.norm(connection.angle) if connection else np.nan,
            "relative_velocity_mps": position_error_rate,  # Existing CSV name for the same quantity.
            "position_error_rate_mps": position_error_rate,
            "relative_spin_radps": np.linalg.norm(connection.spin) if connection else np.nan,
            "mechanical_energy_j": sum(energy),
            "dissipated_energy_j": x[DISSIPATION],
            **energy._asdict(),
            **power._asdict(),
        }
        for name, vector in (
            ("robot_position_m", x[R_POS]), ("target_position_m", x[T_POS]),
            ("robot_velocity_mps", x[R_VEL]), ("target_velocity_mps", x[T_VEL]),
            ("robot_spin_radps", x[R_OMEGA]), ("target_spin_radps", x[T_OMEGA]),
            ("contact_force_n", fc), ("connection_force_n", fa),
            ("robot_contact_moment_nm", contact_moment_r), ("target_contact_moment_nm", contact_moment_t),
            ("robot_connection_moment_nm", connection_moment_r),
            ("target_connection_moment_nm", connection_moment_t),
            ("contact_point_m", x[R_POS] + g.robot_arm),
            ("target_surface_m", x[T_POS] + g.target_arm),
            ("contact_normal", g.normal),
            ("contact_relative_velocity_mps", contact_velocity),
            ("tangent_force_n", tangent_force),
            ("tangent_deformation_m", xi),
            ("deformation_rate_mps", contact.deformation_rate if phase.name == "C" else zero),
            ("slip_velocity_mps", contact.slip_velocity if phase.name == "C" else zero),
            ("contact_impulse_ns", x[IMPULSE]),
            ("momentum_kgmps", momentum_r + momentum_t),
            ("angular_momentum_kgm2ps", angular_momentum),
        ):
            row.update((f"{name}_{axis}", value) for axis, value in zip("xyz", vector))
        for name, q in (("robot", x[R_QUAT]), ("target", x[T_QUAT])):
            row.update((f"{name}_q{axis}", value) for axis, value in zip("wxyz", quat_normalize(q)))
        return row


def _event(signal, direction, start):
    def event(t, x):
        value = signal(x)
        if t == start and abs(value) <= 1e-14:
            return -direction * 1e-14
        return value

    event.direction = direction
    event.terminal = True
    return event


def run_reference(config: ReferenceConfig | None = None) -> ReferenceResult:
    """Solve one configurable case and return event-resolved time histories."""
    c = config if config is not None else ReferenceConfig()
    model = Model(c)
    x = model.initial_state()
    t = 0.0
    initial = model.geometry(x)
    free_rate = -c.buffer_stiffness / c.buffer_damping * x[STROKE]
    gap_rate = initial.normal @ initial.base_velocity + initial.projection * free_rate
    in_contact = initial.gap < -1e-14 or (initial.gap <= 1e-14 and gap_rate < 0)
    if in_contact:
        phase = model.contact_start_phase(x)
    else:
        phase = Phase("A", stop="lower" if c.initial_stroke == 0.0 else "free")
    events = [ReferenceEvent("contact_start", t)] if in_contact else []
    rows = []
    gate_since = None
    if in_contact and model.capture_gate(x, phase) <= 0.0:
        gate_since = t
    handoff_energy = None
    energy_at_capture = dissipation_at_capture = None
    same_time_transitions = 0

    while t < c.duration:
        rules = {}
        endpoint = c.duration
        deadline = None
        if phase.name in ("A", "C"):
            side = 1 if phase.name == "A" else -1

            def gap(state):
                value = model.geometry(state).gap
                return side * 1e-15 if abs(value) <= 1e-15 else value

            rules["contact_start" if side > 0 else "contact_end"] = (gap, -side)
            if phase.name == "C":
                if phase.stop == "free":
                    rules["upper_limit"] = (lambda y: c.max_stroke - y[STROKE], -1)
                    rules["lower_limit"] = (lambda y: y[STROKE], -1)
                else:
                    def stop_drive(y):
                        g = model.geometry(y)
                        force = model.contact(y, g, phase).force
                        return float(g.axis @ force) - c.buffer_stiffness * y[STROKE]

                    if phase.stop == "upper":
                        rules["upper_release"] = (stop_drive, -1)
                    else:
                        rules["lower_release"] = (
                            lambda y: stop_drive(y) - c.root_force_tol, 1
                        )
                rules["capture_gate"] = (
                    lambda y: model.capture_gate(y, phase), 1 if gate_since is not None else -1
                )
                if gate_since is not None:
                    deadline = ("capture", gate_since + c.capture_hold)
        elif phase.handoff:
            deadline = ("handoff_complete", model.capture.time + c.handoff_time)
        else:
            if phase.name == "S":
                rules["stability_lost"] = (model.stability_gate, 1)
            else:
                rules["stability_gate"] = (
                    model.stability_gate, 1 if gate_since is not None else -1
                )
                if gate_since is not None:
                    deadline = ("stable", gate_since + c.stable_hold)
        if deadline and deadline[1] <= endpoint:
            endpoint = max(t, deadline[1])

        if endpoint > t:
            start_time = t
            sol = solve_ivp(
                lambda time, state: model.rhs(time, state, phase), (t, endpoint), x,
                method=c.method, max_step=c.max_step, rtol=c.rtol, atol=c.atol,
                events=[_event(signal, direction, t) for signal, direction in rules.values()],
            )
            if not sol.success:
                raise RuntimeError(f"{c.method} failed in phase {phase.name}: {sol.message}")
            for sample_time, state in zip(sol.t[:-1], sol.y.T[:-1]):
                rows.append(model.diagnostics(sample_time, state, phase))
            t, x = float(sol.t[-1]), sol.y[:, -1].copy()
            reason = next((name for name, times in zip(rules, sol.t_events) if len(times)), None)
        else:
            start_time = t
            reason = None
        if reason is None and deadline and t == endpoint == deadline[1]:
            reason = deadline[0]
        if reason is None:
            break
        x[R_QUAT], x[T_QUAT] = quat_normalize(x[R_QUAT]), quat_normalize(x[T_QUAT])
        same_time_transitions = same_time_transitions + 1 if t - start_time <= c.event_time_tol else 0
        if same_time_transitions > 6:
            raise RuntimeError(f"Repeated phase transitions at t={t:.12g} s.")
        event_name = reason
        if reason in ("capture_gate", "stability_gate"):
            event_name += "_enter" if gate_since is None else "_exit"
        events.append(ReferenceEvent(event_name, t))
        if reason == "contact_start":
            phase = model.contact_start_phase(x)
            gate_since = t if model.capture_gate(x, phase) <= 0.0 else None
        elif reason == "contact_end":
            if phase.stop == "upper":
                events.append(ReferenceEvent("upper_release", t))
            phase = Phase("A", stop="lower" if x[STROKE] == 0.0 else "free")
            gate_since = None
        elif reason in ("upper_limit", "lower_limit"):
            upper = reason == "upper_limit"
            x[STROKE] = c.max_stroke if upper else 0.0
            phase = replace(phase, stop="upper" if upper else "lower")
            if model.capture_gate(x, phase) > 0:
                gate_since = None
            elif gate_since is None:
                gate_since = t
        elif reason in ("upper_release", "lower_release"):
            phase = replace(phase, stop="free")
        elif reason in ("capture_gate", "stability_gate"):
            gate_since = t if gate_since is None else None
        elif reason == "capture":
            g = model.geometry(x)
            force = model.contact(x, g, phase).force
            x[XI] = g.tangent(x[XI])
            energy_at_capture = model.energy(t, x, phase)
            dissipation_at_capture = x[DISSIPATION]
            model.capture = Capture(
                t, g.target_rotation.T @ force, g.target_rotation.T @ g.displacement,
                g.target_rotation.T @ g.robot_rotation,
            )
            phase, gate_since = Phase("H", handoff=True), None
        elif reason == "handoff_complete":
            x[XI] = 0.0
            phase = Phase("H")
            handoff_energy = (
                model.energy(t, x, phase) - energy_at_capture + x[DISSIPATION] - dissipation_at_capture
            )
            gate_since = t if model.stability_gate(x) <= 0.0 else None
        elif reason == "stable":
            phase, gate_since = Phase("S"), None
        elif reason == "stability_lost":
            phase, gate_since = Phase("H"), None

    rows.append(model.diagnostics(t, x, phase))
    history = pd.DataFrame(rows)
    balance = (
        history.mechanical_energy_j - history.mechanical_energy_j.iloc[0]
        + history.dissipated_energy_j
    )
    if handoff_energy is not None:
        completed = history.time_s >= model.capture.time + c.handoff_time
        balance.loc[completed] -= handoff_energy
    history["energy_balance_j"] = balance.mask(history.in_handoff)
    linear = history[[f"momentum_kgmps_{axis}" for axis in "xyz"]].to_numpy()
    history["linear_balance_kgmps"] = np.linalg.norm(linear - linear[0], axis=1)
    angular = history[[f"angular_momentum_kgm2ps_{axis}" for axis in "xyz"]].to_numpy()
    history["angular_balance_nms"] = np.linalg.norm(angular - angular[0], axis=1)
    status = {
        "A": "not_captured",
        "C": "not_captured",
        "H": "captured_not_stable",
        "S": "stable_safety_unverified",
    }[phase.name]
    return ReferenceResult(c, history, tuple(events), status, handoff_energy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Configuration JSON or exported case.json.")
    parser.add_argument("--method", choices=("BDF", "Radau"))
    parser.add_argument("--duration", type=float)
    parser.add_argument("--angle-deg", type=float, help="Target normal angle about body z.")
    parser.add_argument("--csv", type=Path, help="Optional time-history CSV.")
    args = parser.parse_args()
    try:
        data = json.loads(args.config.read_text(encoding="utf-8-sig")) if args.config else {}
        if not isinstance(data, dict):
            raise ValueError("Expected an object containing configuration fields.")
        values = dict(data.get("config", data))
        values.update({name: getattr(args, name) for name in ("method", "duration")
                       if getattr(args, name) is not None})
        if args.angle_deg is not None:
            angle = np.deg2rad(args.angle_deg)
            values["target_normal"] = (-np.cos(angle), -np.sin(angle), 0.0)
        config = ReferenceConfig(**values)
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    result = run_reference(config)
    if args.csv:
        result.history.to_csv(args.csv, index=False)
    print(json.dumps({
        "model_revision": MODEL_REVISION,
        "status": result.status,
        "events": [vars(event) for event in result.events],
        "max_contact_force_n": result.history.contact_force_n.max(),
        "max_stroke_m": result.history.stroke_m.max(),
        "handoff_energy_j": result.handoff_energy_j,
    }, indent=2))


if __name__ == "__main__":
    main()
