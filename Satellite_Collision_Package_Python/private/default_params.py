import numpy as np


def default_params() -> dict:
    """MATLAB `default_params.m` represented as nested Python dictionaries."""
    return {
        "sim": {"t0": 0.0, "tf": 12.0, "maxStep": .002, "relTol": 1e-7, "absTol": 1e-9},
        "robot": {"mass": 10.0, "inertia": np.diag([1.5, 1.9167, 1.6667]), "r0": np.array([-1.15, .12, 0.]), "q0": np.array([1., 0., 0., 0.]), "v0": np.array([.1, 0., 0.]), "w0": np.zeros(3), "contactPointBody": np.array([.62, 0., 0.])},
        "target": {"mass": 1000.0, "inertia": np.diag([159.0909, 190.9091, 172.7273]), "r0": np.zeros(3), "q0": np.array([1., 0., 0., 0.]), "v0": np.zeros(3), "w0": np.zeros(3), "contactPointBody": np.array([-.48, .12, 0.])},
        "contact": {"normalBodyTarget": np.array([-1., 0., 0.]), "normalStiffness": 5e3, "normalExponent": 1.35, "normalDamping": 80., "tangentStiffness": 3e4, "tangentDamping": 850., "frictionCoefficient": .35, "tangentRelaxTime": .03, "enableAttachment": True, "capturePenetration": .002, "captureVelocity": .045, "captureTangentialOffset": .008},
        "device": {"stiffness": 40., "damping": 35., "strokeMax": .12},
        "attachment": {"stiffness": 80., "damping": 20.},
        "sweep": {"targetAttachY": np.linspace(-.22, .22, 7), "targetAttachZ": np.linspace(-.18, .18, 7), "normalYawDeg": np.array([-18., -9., 0., 9., 18.])},
    }
