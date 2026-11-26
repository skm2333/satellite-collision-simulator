"""Configuration for the independent Chapter 2 reference solution (SI units)."""

from dataclasses import dataclass

import numpy as np


MODEL_REVISION = "20261126"


@dataclass(frozen=True)
class ReferenceConfig:
    robot_mass: float = 10.0
    target_mass: float = 1000.0
    robot_inertia: tuple = (1.5, 1.9167, 1.6667)
    target_inertia: tuple = (159.0909, 190.9091, 172.7273)
    robot_contact: tuple = (0.62, 0.0, 0.0)
    target_contact: tuple = (-0.48, 0.0, 0.0)
    guide_axis: tuple = (-1.0, 0.0, 0.0)
    target_normal: tuple = (-1.0, 0.0, 0.0)
    initial_gap: float = 0.05
    initial_stroke: float = 0.0
    initial_offset: tuple = (0.0, 0.0, 0.0)  # Projected onto the initial tangent plane.
    robot_velocity: tuple = (0.10, 0.0, 0.0)
    target_velocity: tuple = (0.0, 0.0, 0.0)
    robot_quaternion: tuple = (1.0, 0.0, 0.0, 0.0)
    target_quaternion: tuple = (1.0, 0.0, 0.0, 0.0)
    robot_omega: tuple = (0.0, 0.0, 0.0)
    target_omega: tuple = (0.0, 0.0, 0.0)
    normal_stiffness: float = 5000.0
    normal_exponent: float = 1.35
    normal_damping: float = 80.0
    tangent_stiffness: float = 30000.0
    tangent_damping: float = 850.0
    friction: float = 0.35
    tangent_decay: float = 0.03
    buffer_stiffness: float = 40.0
    buffer_damping: float = 35.0
    max_stroke: float = 0.15
    capture_speed: float = 0.045
    capture_depth: float = 0.002
    capture_offset: float = 0.008
    capture_hold: float = 0.05
    handoff_time: float = 0.05
    translation_stiffness: float = 80.0
    translation_damping: float = 20.0
    rotation_stiffness: float = 18.432
    rotation_damping: float = 4.608
    stable_position: float = 0.002
    stable_angle: float = 0.01
    stable_speed: float = 0.005
    stable_spin: float = 0.005
    stable_hold: float = 0.50
    duration: float = 5.0
    method: str = "BDF"
    max_step: float = 0.002
    rtol: float = 1e-7
    atol: float = 1e-9
    root_force_tol: float = 1e-10
    event_time_tol: float = 1e-9
    target_position: tuple = (0.0, 0.0, 0.0)
    robot_position: tuple | None = None  # None places the robot from the gap and offset.
    initial_tangent_deformation: tuple = (0.0, 0.0, 0.0)  # Inertial coordinates.

    def __post_init__(self):
        positive = (
            "robot_mass", "target_mass", "normal_stiffness", "normal_exponent",
            "tangent_stiffness", "tangent_damping", "tangent_decay",
            "buffer_stiffness", "buffer_damping", "max_stroke", "capture_speed",
            "capture_depth", "capture_offset", "capture_hold", "handoff_time",
            "translation_stiffness", "rotation_stiffness",
            "stable_position", "stable_angle", "stable_speed", "stable_spin",
            "stable_hold", "duration", "max_step", "rtol", "atol", "root_force_tol",
            "event_time_tol",
        )
        nonnegative = (
            "initial_gap", "initial_stroke", "normal_damping",
            "friction", "translation_damping", "rotation_damping",
        )
        for name in positive + nonnegative:
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0 or (value == 0 and name in positive):
                raise ValueError(f"Invalid {name}: {value}")
        for name in (
            "robot_inertia", "target_inertia", "robot_contact", "target_contact",
            "guide_axis", "target_normal", "initial_offset", "robot_velocity",
            "target_velocity", "robot_quaternion", "target_quaternion",
            "robot_omega", "target_omega", "target_position", "robot_position",
            "initial_tangent_deformation",
        ):
            value = getattr(self, name)
            if name == "robot_position" and value is None:
                continue
            values = np.asarray(value, dtype=float)
            size = 4 if name.endswith("quaternion") else 3
            if values.shape != (size,) or not np.isfinite(values).all():
                raise ValueError(f"{name} must contain {size} finite components.")
            if name.endswith("inertia") and np.any(values <= 0):
                raise ValueError(f"{name} must contain positive principal moments.")
            if name.endswith(("quaternion", "axis", "normal")) and np.linalg.norm(values) <= 1e-15:
                raise ValueError(f"{name} must be nonzero.")
            object.__setattr__(self, name, tuple(values))
        if self.method not in ("BDF", "Radau"):
            raise ValueError("method must be BDF or Radau.")
        if self.initial_stroke > self.max_stroke:
            raise ValueError("Initial stroke cannot exceed the maximum stroke.")
