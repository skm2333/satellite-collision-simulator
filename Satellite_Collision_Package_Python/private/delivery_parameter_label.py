_LABELS = {
    "relativeSpeed_mps": ("相对速度", "m/s", False), "angle_deg": ("倾角", "°", False),
    "deviceStiffness_Npm": ("机构刚度", "N/m", False), "deviceDamping_Nspm": ("机构阻尼", "N·s/m", False),
    "targetMass_kg": ("目标星质量", "kg", False), "robotMass_kg": ("机器人质量", "kg", False),
    "targetPoint_m": ("目标接触点", "m", True), "robotPoint_m": ("机器人接触点", "m", True),
    "attitudeBandwidth_radps": ("姿态环带宽", "rad/s", False), "rateBandwidth_radps": ("角速度环带宽", "rad/s", False),
    "currentBandwidth_radps": ("电流环带宽", "rad/s", False), "wheelMaxTorque_Nm": ("单轮力矩上限", "N·m", False),
    "wheelMaxCurrent_A": ("单轮电流上限", "A", False),
}


def delivery_parameter_label(key: str) -> tuple[str, str, bool]:
    """MATLAB `delivery_parameter_label.m`."""
    if key not in _LABELS:
        raise ValueError(f"不支持的扫描变量：{key}。")
    return _LABELS[key]
