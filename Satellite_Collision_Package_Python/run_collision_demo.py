"""Python counterpart of MATLAB `run_collision_demo.m`.

Edit only the cfg dictionary below. The `private/` directory contains the
matching translated subroutines and should not need direct modification.
"""

from __future__ import annotations

from pathlib import Path

from private.delivery_run import delivery_run


def run_collision_demo(overrides: dict | None = None) -> Path:
    cfg = {
        "relativeSpeed_mps": .10, "angle_deg": 0., "deviceStiffness_Npm": 40., "deviceDamping_Nspm": 35.,
        "targetMass_kg": 1000., "robotMass_kg": 10., "targetPoint_m": [-.48, .40, 0.], "robotPoint_m": [.62, 0., 0.],
        "attitudeBandwidth_radps": .10, "rateBandwidth_radps": 50., "currentBandwidth_radps": 500., "wheelMaxTorque_Nm": .20, "wheelMaxCurrent_A": 4., "wheelMaxSpeed_rpm": 3600.,
        "targetVelocity_mps": [0., 0., 0.], "targetRate_degps": [0., 0., 0.], "robotRate_degps": [0., 0., 0.], "initialGap_m": .05,
        "inertiaMode": "scale", "targetInertia_kgm2": [[159.0909, 0, 0], [0, 190.9091, 0], [0, 0, 172.7273]], "robotInertia_kgm2": [[1.5, 0, 0], [0, 1.9167, 0], [0, 0, 1.6667]],
        "runMode": "single", "sweepParameter": "angle_deg", "sweepValues": [0., 5., 10.], "contactEnd_s": 12., "totalEnd_s": 60., "timeOrigin": "contact",
        "normalStiffness": 5000., "normalExponent": 1.35, "normalDamping": 80., "tangentStiffness_Npm": 30000., "tangentDamping_Nspm": 850., "frictionCoefficient": .35, "deviceStroke_m": .12, "capturePenetration_m": .002, "captureSpeed_mps": .045, "captureOffset_m": .008, "maxStep_s": .002, "relativeTolerance": 1e-7, "absoluteTolerance": 1e-9,
    }
    cfg.update(overrides or {})
    return delivery_run(cfg, Path(__file__).parent)


if __name__ == "__main__":
    print(run_collision_demo())
