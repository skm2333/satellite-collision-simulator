"""Formal design v1. Absolute inputs in SI except angles explicitly in degrees."""

from itertools import product
import math
import numpy as np

from case_inputs import build_config

Y, Z, V = "target_contact.y", "target_contact.z", "robot_velocity.x"
K, D = "buffer_stiffness", "buffer_damping"
II = {Y: 0.5}
TILT = {"yaw": 10}
SINGLES = {
    "A1 自由运动": {V: -0.1},
    "A2 中心回弹": {"enable_capture": 0},
    "A3 中心捕获": {},
    "A4 偏心正碰": II,
    "A5 斜碰": TILT,
    "A6 短行程": {"max_stroke": 0.01},
    "B1 中心正碰": {},
    "B2 偏心正碰": II,
    "B3 中心斜碰": TILT,
    "B4 偏心斜碰": {**II, **TILT},
    "B5 高速偏心": {**II, V: 0.5},
}
ANGLES = [-10, -5, 0, 5, 10]
POS = [-2, -1, -0.5, 0, 0.5, 1, 2]
FACTORS = [0.5, 0.75, 1, 1.5, 2]
GRID = {
    "C1-1 接近速度": (V, [0.1, 0.2, 0.3, 0.4, 0.5]),
    "C1-2 偏航": ("yaw", ANGLES),
    "C1-3 仰角": ("elevation", ANGLES),
    "C1-4 横向位置": (Y, POS),
    "C1-5 纵向位置": (Z, POS),
    "C1-6 横向错位": ("initial_offset.y", [-0.01, -0.005, 0, 0.005, 0.01]),
    "C2-1 机构刚度": (K, [10, 30, 60, 100, 150, 200, 300, 400, 600, 800, 1600]),
    "C2-2 机构阻尼": (D, [5, 10, 15, 20, 25, 30, 40, 60, 100, 200, 400, 800]),
    "C2-3 行程": ("max_stroke", [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08]),
    "C2-4 川大刚度对照": (K, [10, 30, 60, 100, 200, 400, 800, 1600]),
    "C2-5 川大阻尼对照": (D, [5, 10, 20, 40, 100, 200, 400, 800]),
    "C3-1 垫刚度": ("pad_stiffness", [120 * f for f in FACTORS]),
    "C3-2 垫基础阻尼": ("pad_base", [5 * f for f in FACTORS]),
    "C3-3 垫变阻尼": ("pad_damping", [30 * f for f in FACTORS]),
    "C3-4 垫行程": ("max_pad", [0.001, 0.002, 0.003, 0.005, 0.008, 0.01]),
    "C4-1 连接刚度": ("translation_stiffness", [1000, 2000, 4000, 8000, 16000]),
    "C4-2 连接阻尼": ("translation_damping", [250, 500, 1000, 2000, 4000]),
    "C4-3 接入时间": ("attachment_time", [0.1, 0.5, 1, 2, 3, 5]),
    "C4-4 回程过渡": ("valve_time", [0.001, 0.005, 0.01, 0.05, 0.1]),
}
COMBOS = {
    "D1 速度与倾角": {V: [0.1, 0.3, 0.5], "yaw": ANGLES, Y: [0, 0.5]},
    "D2 位置与倾角": {Y: [-2, -1, 0, 1, 2], Z: [-2, -1, 0, 1, 2], "yaw": [-10, 0, 10]},
}
PERTURB = ["D3a 单项扰动", "D3b 独立检验"]
EXTRA = {
    "spin_deg": "目标星 Z 自旋 °/s",
    "att_deg": "机器人 Z 姿态 °",
    "dv": "速度偏差 %",
    "dk": "刚度偏差 %",
    "dc": "阻尼偏差 %",
}
PLANS = ["A 全组", "B 全组", *SINGLES, *GRID, *COMBOS, *PERTURB, "自定义组合"]


def dimensions(name):
    if name in GRID:
        key, values = GRID[name]
        axes = {key: values}
        if name.startswith(("C1-1", "C1-2", "C1-3")):
            axes[Y] = [0, 0.5]
        return axes
    return COMBOS.get(name, {})


def sequence(mode, start, end, step):
    if not np.isfinite([start, end, step]).all() or step <= 0 or end <= start:
        raise ValueError("需要递增区间及正步长或点数")
    if mode == "对数":
        if start <= 0 or not 2 <= step <= 10000 or step != int(step):
            raise ValueError("对数扫描起点须为正，点数须为 2～10000 的整数")
        return np.geomspace(start, end, int(step)).tolist()
    n = (end - start) / step
    if not 1 <= n + 1e-10 <= 10000:
        raise ValueError("请调整步长，单轴需要 2～10000 个点")
    return [min(start + i * step, end) for i in range(math.floor(n + 1e-10) + 1)]


def plan(name, axes=None):
    if name in SINGLES:
        return [(name, SINGLES[name])]
    if name in ("A 全组", "B 全组"):
        return [(k, v) for k, v in SINGLES.items() if k.startswith(name[0])]
    if name == PERTURB[0]:
        return [
            (f"D3a {key} {s*v:+}", {**II, key: s * v})
            for key, values in zip(EXTRA, [[0.1, 0.5, 1], [1, 3, 5], [5, 10], [5, 10], [5, 10]])
            for v in values
            for s in (-1, 1)
        ]
    if name == PERTURB[1]:
        bg = [(0.15, 0.25, 2.5), (0.25, -0.75, 7.5), (0.35, 0.75, -7.5), (0.45, -0.25, -2.5)]
        offsets = [
            (0.1, 1, 5, 5, -5),
            (-0.1, -1, -5, -5, 5),
            (0.5, -3, 10, -10, 10),
            (-0.5, 3, -10, 10, -10),
            (1, 5, 10, 10, 10),
            (-1, -5, -10, -10, -10),
        ]
        return [
            (f"D3b {i}-{j}", {V: v, Y: y, "yaw": a, **dict(zip(EXTRA, o))})
            for i, (v, y, a) in enumerate(bg, 1)
            for j, o in enumerate(offsets, 1)
        ]
    if axes is None:
        axes = dimensions(name)
    if not axes or math.prod(map(len, axes.values())) > 10000:
        raise ValueError("请选择扫描轴，每批最多预览 10000 组，可分批运行")
    for key, values in axes.items():
        if not values or len(set(values)) != len(values) or not np.isfinite(values).all():
            raise ValueError(f"{key} 的取值不能为空、重复或无穷")
    fixed = dict(II) if name.startswith(("C2", "C4")) else {}
    if name.startswith("C2-4"):
        fixed[D] = 10
    if name.startswith("C2-5"):
        fixed[K] = 30
    return [
        (f"{name} {i:03}", {**fixed, **dict(zip(axes, x))})
        for i, x in enumerate(product(*axes.values()), 1)
    ]


def configure(common, row, link=True, refine=False):
    p = dict(row)
    if "att_deg" in p:
        a = math.radians(p.pop("att_deg")) / 2
        p["robot_quaternion"] = (math.cos(a), 0, 0, math.sin(a))
    if "spin_deg" in p:
        p["target_omega.z"] = math.radians(p.pop("spin_deg"))
    for key, field, base in [
        ("dk", K, common[K]),
        ("dc", D, common[D]),
        ("dv", V, common["robot_velocity"][0]),
    ]:
        if key in p:
            p[field] = p.get(field, base) * (1 + p.pop(key) / 100)
    if link:
        for i, axis in enumerate("xyz"):
            p["target_anchor." + axis] = p.get(
                "target_contact." + axis, common["target_contact"][i]
            )
    if refine:
        p["max_step"] = min(
            p.get("max_step", common["max_step"]),
            *(p.get(k, common[k]) / 10 for k in ("valve_time", "attachment_time")),
        )
    return build_config(common, p)
