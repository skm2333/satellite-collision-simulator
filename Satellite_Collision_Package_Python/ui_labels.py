"""Chinese descriptions of public configuration and result fields."""

from evaluation import INPUTS

MODEL_INPUT_LABELS = {
    **{key: label for key, (_, label) in INPUTS.items()},
    "target_velocity_mps": "目标星初始平动速度（m/s）",
    "target_rate_degps": "目标星初始角速度（°/s）",
    "robot_rate_degps": "机器人初始角速度（°/s）",
    "initial_gap_m": "初始接近方向间距（m）",
    "inertia_mode": "转动惯量设置方式（scale：随质量缩放；manual：手动指定）",
    "target_inertia_kgm2": "目标星转动惯量矩阵（kg·m²；缩放模式下为基准值）",
    "robot_inertia_kgm2": "机器人转动惯量矩阵（kg·m²；缩放模式下为基准值）",
    "attitude_bandwidth_radps": "姿态环带宽（rad/s）",
    "rate_bandwidth_radps": "角速度环带宽（rad/s）",
    "current_bandwidth_radps": "电流环带宽（rad/s）",
    "wheel_max_torque_nm": "飞轮最大力矩（N·m）",
    "wheel_max_current_a": "飞轮最大电流（A）",
    "wheel_max_speed_rpm": "飞轮最大转速（rpm）",
    "contact_end_s": "捕获后定时合并时刻（s）",
    "total_end_s": "仿真总时长（s）",
    "normal_stiffness": "非线性法向接触刚度系数",
    "normal_exponent": "法向接触变形指数",
    "normal_damping": "非线性法向接触阻尼系数",
    "tangent_stiffness_npm": "切向接触刚度（N/m）",
    "tangent_damping_nspm": "切向接触阻尼（N·s/m）",
    "friction_coefficient": "摩擦系数",
    "device_stroke_m": "机构最大行程（m）",
    "capture_penetration_m": "捕获所需最小压入量（m）",
    "capture_speed_mps": "捕获相对速度阈值（m/s）",
    "capture_offset_m": "捕获切向偏移阈值（m）",
    "max_step_s": "积分最大步长（s）",
    "relative_tolerance": "积分相对误差容限",
    "absolute_tolerance": "积分绝对误差容限",
    "contact_radius_m": "局部接触区域半径（m；空值为无限平面）",
    "rigidization_mode": "刚体合并方式（scheduled：按设定时刻合并）",
}

SUMMARY_LABELS = {
    "Case": "工况编号",
    "Captured": "是否成功捕获",
    "FirstContactGlobal_s": "首次接触时刻（s）",
    "CaptureGlobal_s": "捕获时刻（s）",
    "CaptureDelay_s": "首次接触至捕获耗时（s）",
    "RigidizationGlobal_s": "刚性化时刻（s）",
    "ContactDataEndGlobal_s": "接触数据结束时刻（s）",
    "AttitudeDataEndGlobal_s": "姿态数据结束时刻（s）",
    "PeakImpactNormal_N": "碰撞阶段峰值法向力（N）",
    "PeakImpactTangent_N": "碰撞阶段峰值切向力（N）",
    "MaxCompression_mm": "最大压缩量（mm）",
    "MaxAbsTangentDisplacement_mm": "第一切向投影位移最大绝对值（mm）",
    "MaxAbsRoll_deg": "滚转角最大绝对值（°）",
    "MaxAbsPitch_deg": "俯仰角最大绝对值（°）",
    "MaxAbsYaw_deg": "偏航角最大绝对值（°）",
    "MaxAbsWheelTorque_Nm": "三轴飞轮力矩最大绝对值（N·m）",
    "MaxAbsWheelSpeed_rpm": "三轴飞轮转速最大绝对值（rpm）",
}

# These metrics are calculated in evaluation.extract_record, rather than all
# being direct aliases for SimulationResult.summary() fields.
METRIC_SOURCES = {
    "normal": "NormalForceMagnitude_N（碰撞阶段最大值）",
    "tangent": "TangentForceMagnitude_N（碰撞阶段最大值）",
    "compression": "NormalDeformation_mm（接触期间非负部分最大值）",
    "slip": "TangentDisplacementMagnitude_mm（接触期间最大值）",
    "attitude": "Qw, Qx, Qy, Qz（相对初始四元数计算）",
    "rate": "BodyRateX_degps, BodyRateY_degps, BodyRateZ_degps（末端模长）",
    "speed": "WheelSpeedX_rpm, WheelSpeedY_rpm, WheelSpeedZ_rpm（三轴最大绝对值）",
    "current": "MotorCurrentX_A, MotorCurrentY_A, MotorCurrentZ_A（三轴最大绝对值）",
    "delay": "CaptureGlobal_s - FirstContactGlobal_s",
}
