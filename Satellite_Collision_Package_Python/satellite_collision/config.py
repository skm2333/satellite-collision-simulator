"""Typed public inputs and derived simulation parameters."""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Real

import numpy as np


Array = np.ndarray


def _vector(value: tuple[float, float, float]) -> Array:
    return np.asarray(value, dtype=float)


@dataclass(frozen=True)
class CollisionConfig:
    """Public inputs corresponding to the editable MATLAB input section."""

    relative_speed_mps: float = 0.10
    angle_deg: float = 0.0
    device_stiffness_npm: float = 40.0
    device_damping_nspm: float = 35.0
    target_mass_kg: float = 1000.0
    robot_mass_kg: float = 10.0
    target_point_m: tuple[float, float, float] = (-0.48, 0.40, 0.0)
    robot_point_m: tuple[float, float, float] = (0.62, 0.0, 0.0)
    target_velocity_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    target_rate_degps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    robot_rate_degps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    initial_gap_m: float = 0.05
    inertia_mode: str = "scale"
    target_inertia_kgm2: Array = field(default_factory=lambda: np.diag([159.0909, 190.9091, 172.7273]))
    robot_inertia_kgm2: Array = field(default_factory=lambda: np.diag([1.5, 1.9167, 1.6667]))
    attitude_bandwidth_radps: float = 0.10
    rate_bandwidth_radps: float = 50.0
    current_bandwidth_radps: float = 500.0
    wheel_max_torque_nm: float = 0.20
    wheel_max_current_a: float = 4.0
    wheel_max_speed_rpm: float = 3600.0
    contact_end_s: float = 12.0
    total_end_s: float = 60.0
    normal_stiffness: float = 5000.0
    normal_exponent: float = 1.35
    normal_damping: float = 80.0
    tangent_stiffness_npm: float = 30000.0
    tangent_damping_nspm: float = 850.0
    friction_coefficient: float = 0.35
    device_stroke_m: float = 0.15
    # A local circular contact patch, not a complete satellite hull model.
    # None retains the original infinite tangent-plane approximation.
    contact_radius_m: float | None = None
    # Preserve the original prescribed merge time. Conditional locking is a
    # deferred proposal, not a supported runtime mode.
    rigidization_mode: str = "scheduled"
    capture_penetration_m: float = 0.002
    capture_speed_mps: float = 0.045
    capture_offset_m: float = 0.008
    max_step_s: float = 0.002
    relative_tolerance: float = 1e-7
    absolute_tolerance: float = 1e-9

    def validate(self) -> None:
        def finite(value):
            return isinstance(value, Real) and np.isfinite(value)

        positive = (
            self.relative_speed_mps, self.target_mass_kg, self.robot_mass_kg,
            self.initial_gap_m, self.contact_end_s, self.total_end_s,
            self.normal_stiffness, self.normal_exponent, self.device_stroke_m,
            self.capture_penetration_m, self.capture_speed_mps, self.capture_offset_m,
            self.max_step_s, self.relative_tolerance, self.absolute_tolerance,
            self.current_bandwidth_radps, self.wheel_max_current_a,
            self.wheel_max_speed_rpm,
        )
        if any(not finite(value) or value <= 0 for value in positive):
            raise ValueError("All physical durations, masses, and thresholds must be positive.")
        nonnegative = (self.device_stiffness_npm, self.device_damping_nspm,
                       self.normal_damping, self.tangent_stiffness_npm,
                       self.tangent_damping_nspm, self.friction_coefficient,
                       self.attitude_bandwidth_radps, self.rate_bandwidth_radps,
                       self.wheel_max_torque_nm)
        if any(not finite(v) or v < 0 for v in nonnegative):
            raise ValueError("Stiffness, damping, friction and control gains must be finite and nonnegative.")
        for name in ("target_point_m", "robot_point_m", "target_velocity_mps",
                     "target_rate_degps", "robot_rate_degps"):
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError(f"{name} must contain three finite components.")
        if self.rigidization_mode != "scheduled":
            raise ValueError("Only rigidization_mode='scheduled' is supported; conditional locking is deferred.")
        if self.contact_radius_m is not None:
            if not finite(self.contact_radius_m) or self.contact_radius_m <= 0:
                raise ValueError("contact_radius_m must be positive or None.")
            if self.capture_offset_m > self.contact_radius_m:
                raise ValueError("Capture offset must fit inside the contact patch.")
        if self.total_end_s <= self.contact_end_s:
            raise ValueError("total_end_s must be greater than contact_end_s.")
        if not finite(self.angle_deg) or abs(self.angle_deg) >= 90:
            raise ValueError("angle_deg must be between -90 and 90 degrees.")
        if self.inertia_mode not in {"scale", "manual"}:
            raise ValueError("inertia_mode must be 'scale' or 'manual'.")


@dataclass(frozen=True)
class Parameters:
    robot_mass: float
    target_mass: float
    robot_inertia: Array
    target_inertia: Array
    robot_point: Array
    target_point: Array
    robot_r0: Array
    target_r0: Array
    robot_v0: Array
    target_v0: Array
    robot_w0: Array
    target_w0: Array
    normal_body_target: Array
    device_stiffness: float
    device_damping: float
    device_stroke: float
    contact_radius: float | None
    normal_stiffness: float
    normal_exponent: float
    normal_damping: float
    tangent_stiffness: float
    tangent_damping: float
    friction: float
    capture_penetration: float
    capture_velocity: float
    capture_offset: float
    contact_end: float
    total_end: float
    max_step: float
    rtol: float
    atol: float


@dataclass(frozen=True)
class Control:
    rotor_inertia: float
    max_torque: float
    max_speed: float
    torque_constant: float
    back_emf_constant: float
    resistance: float
    inductance: float
    max_voltage: float
    max_current: float
    attitude_kp: Array
    rate_kd: Array
    current_kp: float
    current_ki: float
    current_bandwidth: float

# 把输入的惯量数据标准化，按需基于质量缩放，然后强制要求矩阵为3*3对称正定。
def build_parameters(config: CollisionConfig) -> tuple[Parameters, Control]:
    """Validate public inputs and derive physical and controller parameters."""
    config.validate()
    robot_inertia = np.asarray(config.robot_inertia_kgm2, dtype=float)
    target_inertia = np.asarray(config.target_inertia_kgm2, dtype=float)
    if config.inertia_mode == "scale":
        robot_inertia = robot_inertia * (config.robot_mass_kg / 10.0)
        target_inertia = target_inertia * (config.target_mass_kg / 1000.0)
    for inertia in (robot_inertia, target_inertia):
        if inertia.shape != (3, 3) or not np.isfinite(inertia).all() or not np.allclose(inertia, inertia.T):
            raise ValueError("Inertia matrices must be symmetric 3 by 3 matrices.")
        if np.any(np.linalg.eigvalsh(inertia) <= 0):
            raise ValueError("Inertia matrices must be positive definite.")
    #把参数的输入转换为用于仿真的数字参数
    target_point = _vector(config.target_point_m)
    robot_point = _vector(config.robot_point_m)
    target_r0 = np.zeros(3)
    target_v0 = _vector(config.target_velocity_mps)
    target_w0 = np.deg2rad(_vector(config.target_rate_degps))
    params = Parameters(
        robot_mass=config.robot_mass_kg,
        target_mass=config.target_mass_kg,
        robot_inertia=robot_inertia,
        target_inertia=target_inertia,
        robot_point=robot_point,
        target_point=target_point,
        robot_r0=target_r0 + target_point - robot_point + np.array([-config.initial_gap_m, 0.0, 0.0]),
        target_r0=target_r0,
        robot_v0=target_v0 + np.array([config.relative_speed_mps, 0.0, 0.0]),
        target_v0=target_v0,
        robot_w0=np.deg2rad(_vector(config.robot_rate_degps)),
        target_w0=target_w0,
        normal_body_target=np.array([-np.cos(np.deg2rad(config.angle_deg)), -np.sin(np.deg2rad(config.angle_deg)), 0.0]),
        device_stiffness=config.device_stiffness_npm,
        device_damping=config.device_damping_nspm,
        device_stroke=config.device_stroke_m,
        contact_radius=config.contact_radius_m,
        normal_stiffness=config.normal_stiffness,
        normal_exponent=config.normal_exponent,
        normal_damping=config.normal_damping,
        tangent_stiffness=config.tangent_stiffness_npm,
        tangent_damping=config.tangent_damping_nspm,
        friction=config.friction_coefficient,
        capture_penetration=config.capture_penetration_m,
        capture_velocity=config.capture_speed_mps,
        capture_offset=config.capture_offset_m,
        contact_end=config.contact_end_s,
        total_end=config.total_end_s,
        max_step=config.max_step_s,
        rtol=config.relative_tolerance,
        atol=config.absolute_tolerance,
    )
    rate_kd = np.diag(np.diag(target_inertia) * config.rate_bandwidth_radps)
    control = Control(
        rotor_inertia=0.03183,
        max_torque=config.wheel_max_torque_nm,
        max_speed=config.wheel_max_speed_rpm * 2 * np.pi / 60,
        torque_constant=0.05,
        back_emf_constant=0.05,
        resistance=1.0,
        inductance=0.02,
        max_voltage=28.0,
        max_current=config.wheel_max_current_a,
        attitude_kp=rate_kd * config.attitude_bandwidth_radps,
        rate_kd=rate_kd,
        current_kp=0.02 * config.current_bandwidth_radps,
        current_ki=config.current_bandwidth_radps,
        current_bandwidth=config.current_bandwidth_radps,
    )
    return params, control
