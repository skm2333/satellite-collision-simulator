"""Shared case definitions for the v3.5 workbench."""

from dataclasses import asdict
import re
import numpy as np
from satellite_collision.reference_config import ReferenceConfig

BASELINE = asdict(ReferenceConfig())
LABEL = {
    "robot_mass": "机器人质量 kg",
    "target_mass": "目标星质量 kg",
    "robot_inertia": "机器人惯量 kg·m²",
    "target_inertia": "目标星惯量 kg·m²",
    "robot_position": "机器人质心 m",
    "target_position": "目标星质心 m",
    "initial_gap": "初始间隙 m",
    "initial_offset": "初始切向偏差 m",
    "robot_velocity": "机器人速度 m/s",
    "target_velocity": "目标星速度 m/s",
    "robot_quaternion": "机器人姿态",
    "target_quaternion": "目标星姿态",
    "robot_omega": "机器人角速度 rad/s",
    "target_omega": "目标星角速度 rad/s",
    "robot_contact": "机器人表面参考点 m",
    "target_contact": "目标面参考中心 m",
    "guide_axis": "导轨方向",
    "target_normal": "目标面法线",
    "normal_stiffness": "表面刚度 k_e N/m^α",
    "normal_damping": "表面阻尼 c_e N·s/m^(α+1)",
    "tangent_stiffness": "切向刚度 k_t N/m",
    "tangent_damping": "切向阻尼 c_t N·s/m",
    "friction": "摩擦系数 μ",
    "tangent_decay": "衰减时间 τ_r s",
    "initial_tangent_deformation": "初始切向变形 m",
    "pad_stiffness": "缓冲垫刚度 k_q N/m^γ",
    "pad_base": "基础阻尼 η_q0 N·s/m",
    "pad_damping": "变阻尼 c_q N·s/m^(γ+1)",
    "max_pad": "压缩上限 q_max m",
    "initial_pad": "初始压缩 q₀ m",
    "buffer_stiffness": "机构刚度 k_s N/m",
    "buffer_damping": "机构阻尼 c_s N·s/m",
    "max_stroke": "行程上限 s_max m",
    "initial_stroke": "初始行程 s₀ m",
    "valve_time": "回程过渡 T_v s",
    "enable_capture": "启用捕获",
    "capture_speed": "总相对速度上限 m/s",
    "capture_depth": "实际压入下限 m",
    "capture_offset": "切向偏差上限 m",
    "capture_hold": "保持时间 T_h s",
    "robot_anchor": "机器人锚点 m",
    "target_anchor": "目标星锚点 m",
    "translation_stiffness": "连接刚度 k_a N/m",
    "translation_damping": "连接阻尼 c_a N·s/m",
    "attachment_time": "接入时长 T_a s",
    "start": "起始时刻 s",
    "end": "终止时刻 s",
    "method": "积分器",
    "max_step": "最大步长 s",
    "rtol": "相对容差",
    "atol": "绝对容差",
    "constraint_tol": "行程检查容差 m",
    "event_time_tol": "共时容差 s",
    "root_tol": "求根绝对容差 m/s",
    "residual_tol": "速率残差容差 m/s",
    "output_step": "统一输出间隔 s",
    "replay_step": "回放采样间隔 s",
    "stable_normal": "法向误差 m",
    "stable_tangent": "切向误差 m",
    "stable_speed": "相对速度 m/s",
    "stable_spin": "相对角速度 rad/s",
    "stable_hold": "持续达标 s",
    "window": "末段窗口 s",
    "normal_exponent": "表面幂次 α",
    "pad_exponent": "缓冲垫幂次 γ",
    "mobility": "限速幂次",
    "component_atol": "分量绝对容差",
}
GROUPS = {
    "robot_mass": "质量与惯量",
    "robot_position": "初始位置与运动",
    "robot_contact": "接触几何",
    "normal_stiffness": "表面接触与摩擦",
    "pad_stiffness": "黏附缓冲垫",
    "buffer_stiffness": "缓冲机构",
    "enable_capture": "捕获判据",
    "robot_anchor": "固定装置",
    "start": "数值积分与输出",
    "stable_normal": "稳定评价",
    "normal_exponent": "高级 · 模型幂次与分量容差",
}
CAP = {"capture_depth": 1e-5, "capture_hold": 0.001, "capture_speed": 0.35}
PRESETS = {
    "基础基准": {
        "中心正碰": {},
        "无接触": {"robot_velocity.x": -0.1},
        "正碰回弹": {"enable_capture": 0},
    },
    "斜碰与偏心": {
        "中心正碰": {},
        "斜碰 10°": {"yaw": 10},
        "川大偏心 0.5 m": {"robot_position.y": 0.5, "target_contact.y": 0.5, "target_anchor.y": 0.5},
        "横向错位 5 mm": {"robot_position.y": 0.005},
    },
    "缓冲与限位": {
        "基准": {},
        "增刚": {"buffer_stiffness": 200},
        "增阻尼": {"buffer_damping": 40},
        "短行程": {"max_stroke": 0.01},
        "薄垫": {"max_pad": 0.002},
    },
    "附着与连接": {
        "默认门限": {},
        "捕获验证": CAP,
        "保持中断": {**CAP, "capture_hold": 1.0},
        "低连接刚度": {**CAP, "translation_stiffness": 2000},
    },
    "扰动工况": {
        "基准": {},
        "初始自旋": {"target_omega.z": 0.002},
        "初始姿态": {"robot_quaternion.z": 0.005},
        "速度扰动": {"robot_velocity.x": 0.31},
        "阻尼扰动": {"buffer_damping": 21},
    },
}


def axes(v):
    return {3: "xyz", 4: "wxyz", 6: ("xx", "yy", "zz", "xy", "xz", "yz")}[len(v)]


def options(direct):
    keys = {}
    for k, v in BASELINE.items():
        if k in ("method", "component_atol", "target_normal") or k in (
            ("initial_gap", "initial_offset") if direct else ("robot_position",)
        ):
            continue
        if isinstance(v, tuple):
            for a in axes(v):
                keys[k + "." + a] = LABEL[k] + " · " + a
        else:
            keys[k] = LABEL[k]
    return dict(keys, yaw="法线偏航 °", elevation="法线仰角 °")


def numbers(s):
    return tuple(float(i) for i in re.split(r"[,，\s]+", s.strip()) if i)


def build_config(common, overrides):
    p = common.copy()
    for key, val in overrides.items():
        k, _, axis = key.partition(".")
        if axis:
            arr = list(p[k])
            arr[axes(arr).index(axis)] = val
            p[k] = tuple(arr)
        elif k == "enable_capture":
            if val not in (0, 1):
                raise ValueError("捕获开关只能为 0 或 1")
            p[k] = bool(val)
        else:
            p[k] = val
    yaw, el = np.deg2rad([p.pop("yaw", 0.0), p.pop("elevation", 0.0)])
    if abs(el) > np.pi / 2:
        raise ValueError("仰角超出 ±90°")
    if "target_normal" not in p or "yaw" in overrides or "elevation" in overrides:
        p["target_normal"] = (-np.cos(yaw) * np.cos(el), -np.sin(yaw) * np.cos(el), np.sin(el))
    return ReferenceConfig(**p)
