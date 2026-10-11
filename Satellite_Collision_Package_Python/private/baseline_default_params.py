import numpy as np


def baseline_default_params() -> dict:
    """Line-for-line data counterpart of MATLAB `baseline_default_params.m`."""
    inertia = np.array([[528.171089, 3.614109, -5.885396], [3.614109, 461.921426, 3.576802], [-5.885396, 3.576802, 318.293228]])
    max_speed = 3600.0 * 2 * np.pi / 60
    return {
        "spacecraft": {"massKg": 1010.0, "inertiaKgm2": inertia},
        "wheel": {"axisMatrix": np.eye(3), "rotorInertiaKgm2": 0.03183, "maxTorqueNm": 0.20, "maxSpeedRpm": 3600.0, "maxSpeedRadPerSec": max_speed, "maxMomentumNms": 0.03183 * max_speed, "initialSpeedRpm": np.zeros(3), "initialSpeedRadPerSec": np.zeros(3), "motor": {"torqueConstantNmPerA": 0.05, "backEmfConstantVPerRadPerSec": 0.05, "resistanceOhm": 1.0, "inductanceH": 0.02, "maxVoltageV": 28.0, "maxCurrentA": 4.0}, "currentLoop": {"bandwidthRadPerSec": 20.0, "Kp": 0.4, "Ki": 20.0}},
        "controller": {"naturalFrequencyRadPerSec": 0.05, "dampingRatio": 0.90, "Kp": np.diag(np.diag(inertia) * 0.05**2), "Kd": np.diag(2 * 0.90 * np.diag(inertia) * 0.05), "desiredQuaternion": np.array([1.0, 0.0, 0.0, 0.0]), "desiredRateRadPerSec": np.zeros(3)},
        "dist": {"frequencyHz": np.array([0.01, 0.02, 0.03, 0.05]), "relativeAmplitude": np.array([[1.0, .65, .40, .25], [.55, 1.0, .50, .30], [.40, .60, 1.0, .35]]), "phaseRad": np.array([[0., .70, 1.30, 2.10], [.40, 1.10, 2.20, 2.80], [.90, 1.70, 2.50, 3.20]]), "initialScaleNm": 1e-5, "maxCalibrationIterations": 5, "calibrationTolerance": 5e-4},
        "excitation": {"enabled": False, "amplitudeN": .20, "frequencyHz": 10.0, "phaseRad": 0.0, "startTime": 100.0, "rampDuration": 5.0, "directionBody": np.array([1., 0., 0.]), "positionFromCompositeComM": np.array([-.622327, .470337, -.762406])},
        "sim": {"duration": 600.0, "dt": .01, "metricStartTime": 200.0, "initialQuaternion": np.array([1., 0., 0., 0.]), "initialRateRadPerSec": np.zeros(3)},
        "metric": {"targetW1ArcsecPerSec": .05, "radToArcsec": 180 / np.pi * 3600},
        "plot": {"showFigures": True, "saveFigures": False},
    }
