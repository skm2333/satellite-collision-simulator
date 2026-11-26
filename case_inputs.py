"""Parameter labels and conversions shared by all case-entry modes."""

from dataclasses import asdict
from math import cos, isfinite, radians, sin
import re

from satellite_collision.reference_config import ReferenceConfig


GROUPS = {
    "质量与惯量": (
        ("robot_mass", "机器人质量", "kg"),
        ("target_mass", "目标星质量", "kg"),
        ("robot_inertia", "机器人主惯量", "kg·m²"),
        ("target_inertia", "目标星主惯量", "kg·m²"),
    ),
    "初始位置与运动": (
        ("target_position", "目标星初始质心（惯性系）", "m"),
        ("robot_position", "机器人卫星初始质心（惯性系）", "m"),
        ("initial_gap", "初始法向间隙", "m"),
        ("initial_offset", "初始切向偏差（惯性系）", "m"),
        ("initial_tangent_deformation", "初始切向可恢复变形（惯性系）", "m"),
        ("robot_velocity", "机器人初始速度（惯性系）", "m/s"),
        ("target_velocity", "目标星初始速度（惯性系）", "m/s"),
        ("robot_quaternion", "机器人初始姿态四元数", ""),
        ("target_quaternion", "目标星初始姿态四元数", ""),
        ("robot_omega", "机器人初始角速度（本体系）", "rad/s"),
        ("target_omega", "目标星初始角速度（本体系）", "rad/s"),
    ),
    "接触几何": (
        ("contact_yaw", "接触法线倾角（绕目标本体 z 轴）", "°"),
        ("contact_elevation", "接触法线仰角", "°"),
        ("robot_contact", "接触头零行程坐标（机器人本体系）", "m"),
        ("target_contact", "目标接触面参考点（目标本体系）", "m"),
        ("guide_axis", "固定缓冲轴线（机器人本体系）", ""),
    ),
    "接触与摩擦": (
        ("normal_stiffness", "法向接触刚度", "N/m^α"),
        ("normal_exponent", "法向接触指数 α", ""),
        ("normal_damping", "法向接触阻尼", "N·s/m^(1+α)"),
        ("tangent_stiffness", "切向刚度", "N/m"),
        ("tangent_damping", "切向阻尼", "N·s/m"),
        ("friction", "库仑摩擦系数", ""),
        ("tangent_decay", "分离后切向变形衰减时间常数", "s"),
    ),
    "缓冲与止挡": (
        ("buffer_stiffness", "缓冲刚度", "N/m"),
        ("buffer_damping", "缓冲阻尼", "N·s/m"),
        ("max_stroke", "最大缓冲行程", "m"),
        ("initial_stroke", "初始缓冲行程", "m"),
    ),
    "捕获与连接": (
        ("capture_speed", "捕获相对速度上限", "m/s"),
        ("capture_depth", "捕获最小压入量", "m"),
        ("capture_offset", "捕获切向偏差上限", "m"),
        ("capture_hold", "捕获保持时间", "s"),
        ("handoff_time", "载荷交接时间", "s"),
        ("translation_stiffness", "平动连接刚度", "N/m"),
        ("translation_damping", "平动连接阻尼", "N·s/m"),
        ("rotation_stiffness", "转动连接刚度", "N·m/rad"),
        ("rotation_damping", "转动连接阻尼", "N·m·s/rad"),
    ),
    "稳定判据与求解": (
        ("stable_position", "稳定位置误差上限", "m"),
        ("stable_angle", "稳定姿态误差上限", "rad"),
        ("stable_speed", "稳定位置误差变化率上限", "m/s"),
        ("stable_spin", "稳定相对角速度上限", "rad/s"),
        ("stable_hold", "稳定保持时间", "s"),
        ("duration", "仿真时长", "s"),
        ("max_step", "积分最大步长", "s"),
        ("rtol", "积分相对容差", ""),
        ("atol", "积分绝对容差", ""),
        ("event_time_tol", "连续切换识别时间容差", "s"),
        ("root_force_tol", "滑块力平衡容差", "N"),
        ("method", "积分算法", ""),
    ),
}

BASELINE = asdict(ReferenceConfig())
BASELINE.pop("target_normal")
# The direct-coordinate preset describes the same center-impact geometry.
BASELINE.update(contact_yaw=0.0, contact_elevation=0.0, robot_position=(-1.15, 0.0, 0.0))


def active_groups(direct_positions):
    hidden = {"initial_gap", "initial_offset"} if direct_positions else {"robot_position"}
    return {
        group: tuple(field for field in fields if field[0] not in hidden)
        for group, fields in GROUPS.items()
    }


def field_label(label, unit):
    return f"{label} [{unit}]" if unit else label


def component_names(value):
    return "wxyz" if len(value) == 4 else "xyz"


def parameter_options(groups=GROUPS):
    options = {}
    for fields in groups.values():
        for key, label, unit in fields:
            default = BASELINE[key]
            if isinstance(default, tuple):
                for axis in component_names(default):
                    options[f"{key}.{axis}"] = field_label(f"{label} · {axis}", unit)
            elif key != "method":
                options[key] = field_label(label, unit)
    return options


def numeric_values(raw):
    values = [float(part) for part in re.split(r"[,，\s]+", raw.strip()) if part]
    if not values or not all(map(isfinite, values)):
        raise ValueError("请输入有限数值，可用逗号或空格分隔。")
    return values


def build_config(common, overrides):
    values = common.copy()
    for key, override in overrides.items():
        field, _, axis = key.partition(".")
        if axis:
            components = list(values[field])
            components[component_names(components).index(axis)] = override
            values[field] = tuple(components)
        else:
            values[field] = override
    yaw = radians(values.pop("contact_yaw"))
    elevation = values.pop("contact_elevation")
    if not -90 <= elevation <= 90:
        raise ValueError("接触法线仰角必须在 −90° 至 90° 之间。")
    elevation = radians(elevation)
    values["target_normal"] = (
        -cos(elevation) * cos(yaw), -cos(elevation) * sin(yaw), sin(elevation),
    )
    return ReferenceConfig(**values)
