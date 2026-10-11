from __future__ import annotations

import numpy as np
import pandas as pd


def delivery_extract(result: dict, case: dict, index: int, label: str) -> tuple[dict, pd.DataFrame]:
    """MATLAB `delivery_extract.m`: convert a MATLAB-shaped result to tables."""
    h, t, attitude, wheel = result["contact"]["history"], result["contact"]["t"], result["attitude"], result["wheel"]
    first = next((float(value) for value, active in zip(t, h["contactActive"]) if active), np.nan)
    offset = first if case.get("timeOrigin", "contact") == "contact" and np.isfinite(first) else 0.0
    contact = pd.DataFrame({"TimeGlobal_s": t, "TimePlot_s": t - offset, "ContactActive": h["contactActive"], "Attached": h["attached"], "NormalForceSigned_N": h["normalForceSigned"], "NormalForceMagnitude_N": h["normalForce"], "Tangent1ForceSigned_N": h["tangentialForceSigned"], "TangentForceMagnitude_N": h["tangentialForce"], "NormalDeformation_mm": 1000 * h["normalDeformationSigned"], "Tangent1Displacement_mm": 1000 * h["tangentialDisplacementSigned"], "TangentDisplacementMagnitude_mm": 1000 * h["tangentialDisplacementNorm"], "NormalRelativeVelocity_mps": h["vNormal"], "Tangent1Velocity_mps": h["vTangentSigned"], "TangentSpeedMagnitude_mps": h["vTangent"]})
    quaternion = attitude["quaternion"]
    table_attitude = pd.DataFrame({"TimeGlobal_s": attitude["tGlobal"], "TimePlot_s": attitude["tGlobal"] - offset, "BodyRateX_degps": attitude["bodyRateDegPerSec"][:, 0], "BodyRateY_degps": attitude["bodyRateDegPerSec"][:, 1], "BodyRateZ_degps": attitude["bodyRateDegPerSec"][:, 2], "Qw": quaternion[:, 0], "Qx": quaternion[:, 1], "Qy": quaternion[:, 2], "Qz": quaternion[:, 3]})
    table_wheel = pd.DataFrame({"TimeGlobal_s": wheel["time"], "TimePlot_s": wheel["time"] - offset, "WheelSpeedX_rpm": wheel["speedRpm"][:, 0], "WheelSpeedY_rpm": wheel["speedRpm"][:, 1], "WheelSpeedZ_rpm": wheel["speedRpm"][:, 2], "MotorCurrentX_A": wheel["motorCurrentA"][:, 0], "MotorCurrentY_A": wheel["motorCurrentA"][:, 1], "MotorCurrentZ_A": wheel["motorCurrentA"][:, 2]})
    metrics = result.get("metrics", {})
    row = pd.DataFrame([{"Case": index, "Label": label, "Captured": result["attached"], "FirstContactGlobal_s": first, "CaptureGlobal_s": result["tAttach"], "CaptureDelay_s": result["tAttach"] - first if np.isfinite(result["tAttach"]) and np.isfinite(first) else np.nan, "RigidizationGlobal_s": result["tRigid"], "PeakImpactNormal_N": metrics.get("peakNormalForce", np.nan), "PeakImpactTangent_N": metrics.get("peakTangentialForce", np.nan), "MaxCompression_mm": 1000 * metrics.get("maxPenetration", np.nan)}])
    return {"offset": offset, "firstContact": first, "captured": result["attached"], "contact": contact, "attitude": table_attitude, "wheel": table_wheel}, row
