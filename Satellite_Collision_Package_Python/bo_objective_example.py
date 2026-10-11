"""A minimal black-box objective wrapper for Bayesian optimization."""

from satellite_collision import CollisionConfig, run_case


KEY_INPUTS = {
    "speed": "relative_speed_mps",
    "angle": "angle_deg",
    "stiffness": "device_stiffness_npm",
    "damping": "device_damping_nspm",
}
KEY_OUTPUTS = {
    "objective_peak_normal_force": ("峰值法向碰撞力目标值", "N"),
    "max_tangent_displacement_mm": ("最大切向位移", "mm"),
    "max_yaw_deg": ("最大偏航角", "°"),
    "captured": ("是否成功捕获", "0 / 1"),
}


def objective_outputs(metric, captured):
    """Single definition shared by the optimizer, web UI and Excel library."""
    return {
        "objective_peak_normal_force": float(metric["PeakImpactNormal_N"] if captured else 1e6),
        "max_tangent_displacement_mm": float(metric["MaxAbsTangentDisplacement_mm"]),
        "max_yaw_deg": float(metric["MaxAbsYaw_deg"]),
        "captured": float(captured),
    }


def evaluate(speed: float, angle: float, stiffness: float, damping: float) -> dict[str, float]:
    result = run_case(CollisionConfig(
        relative_speed_mps=speed,
        angle_deg=angle,
        device_stiffness_npm=stiffness,
        device_damping_nspm=damping,
    ))
    metric = result.summary()
    # A large finite penalty lets optimizers rank infeasible trials safely.
    return objective_outputs(metric, result.captured)


if __name__ == "__main__":
    print(evaluate(0.10, 0.0, 40.0, 35.0))
