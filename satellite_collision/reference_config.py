"""SI configuration and shared web field definitions."""

from dataclasses import dataclass, fields
import numpy as np

MODEL_REVISION = "20261209"
ZERO = (0.0, 0.0, 0.0)
I = (1.0, 0.0, 0.0, 0.0)


# Each field is followed by its display name and unit.
@dataclass(frozen=True)
class ReferenceConfig:
    robot_mass: float = 10.0  # 机器人质量 kg
    target_mass: float = 1000.0  # 目标星质量 kg
    robot_inertia: tuple = (0.1, 0.15, 0.13, 0.0, 0.0, 0.0)  # 机器人惯量 kg·m²
    target_inertia: tuple = (390.0909, 490.9091, 422.7273, 0.0, 0.0, 0.0)  # 目标星惯量 kg·m²
    robot_position: tuple | None = (-1.9, 0.0, 0.0)  # 机器人质心 m
    target_position: tuple = ZERO  # 目标星质心 m
    initial_gap: float = 0.05  # 初始间隙 m
    initial_offset: tuple = ZERO  # 初始切向偏差 m
    robot_velocity: tuple = (0.30, 0.0, 0.0)  # 机器人速度 m/s
    target_velocity: tuple = ZERO  # 目标星速度 m/s
    robot_quaternion: tuple = I  # 机器人姿态
    target_quaternion: tuple = I  # 目标星姿态
    robot_omega: tuple = ZERO  # 机器人角速度 rad/s
    target_omega: tuple = ZERO  # 目标星角速度 rad/s
    robot_contact: tuple = (0.05, 0.0, 0.0)  # 机器人表面参考点 m
    target_contact: tuple = (-1.8, 0.0, 0.0)  # 目标面参考中心 m
    guide_axis: tuple = (-1.0, 0.0, 0.0)  # 导轨方向
    target_normal: tuple = (-1.0, 0.0, 0.0)  # 目标面法线
    normal_stiffness: float = 2e6  # 表面刚度 k_e N/m^α
    normal_damping: float = 2e5  # 表面阻尼 c_e N·s/m^(α+1)
    tangent_stiffness: float = 200.0  # 切向刚度 k_t N/m
    tangent_damping: float = 450.0  # 切向阻尼 c_t N·s/m
    friction: float = 0.35  # 摩擦系数 μ
    tangent_decay: float = 0.03  # 衰减时间 τ_r s
    initial_tangent_deformation: tuple = ZERO  # 初始切向变形 m
    pad_stiffness: float = 120.0  # 缓冲垫刚度 k_q N/m^γ
    pad_base: float = 5.0  # 基础阻尼 η_q0 N·s/m
    pad_damping: float = 30.0  # 变阻尼 c_q N·s/m^(γ+1)
    max_pad: float = 0.005  # 压缩上限 q_max m
    initial_pad: float = 0.0  # 初始压缩 q₀ m
    buffer_stiffness: float = 100.0  # 机构刚度 k_s N/m
    buffer_damping: float = 20.0  # 机构阻尼 c_s N·s/m
    max_stroke: float = 0.05  # 行程上限 s_max m
    initial_stroke: float = 0.0  # 初始行程 s₀ m
    valve_time: float = 0.01  # 回程过渡 T_v s
    enable_capture: bool = True  # 启用捕获
    capture_speed: float = 0.045  # 总相对速度上限 m/s
    capture_depth: float = 0.002  # 实际压入下限 m
    capture_offset: float = 0.008  # 切向偏差上限 m
    capture_hold: float = 0.05  # 保持时间 T_h s
    robot_anchor: tuple = (0.05, 0.0, 0.0)  # 机器人锚点 m
    target_anchor: tuple = (-1.8, 0.0, 0.0)  # 目标星锚点 m
    translation_stiffness: float = 4000.0  # 连接刚度 k_a N/m
    translation_damping: float = 1000.0  # 连接阻尼 c_a N·s/m
    attachment_time: float = 3.0  # 接入时长 T_a s
    start: float = 0.0  # 起始时刻 s
    end: float = 10.0  # 终止时刻 s
    method: str = "BDF"  # 积分器
    max_step: float = 0.002  # 最大步长 s
    rtol: float = 1e-7  # 相对容差
    atol: float = 1e-9  # 绝对容差
    constraint_tol: float = 1e-7  # 行程检查容差 m
    event_time_tol: float = 1e-9  # 共时容差 s
    root_tol: float = 1e-12  # 求根绝对容差 m/s
    residual_tol: float = 1e-10  # 速率残差容差 m/s
    output_step: float = 0.001  # 统一输出间隔 s
    replay_step: float = 0.02  # 回放采样间隔 s
    stable_normal: float = 0.001  # 法向误差 m
    stable_tangent: float = 0.001  # 切向误差 m
    stable_speed: float = 0.001  # 相对速度 m/s
    stable_spin: float = np.pi / 1800  # 相对角速度 rad/s
    stable_hold: float = 1.0  # 持续达标 s
    window: float = 1.0  # 末段窗口 s
    normal_exponent: float = 1.5  # 表面幂次 α
    pad_exponent: float = 1.35  # 缓冲垫幂次 γ
    mobility: float = 2 / 3  # 限速幂次
    component_atol: tuple = ()  # 分量绝对容差

    @property
    def custom(self):
        return (self.normal_exponent, self.pad_exponent, self.mobility) != (1.5, 1.35, 2 / 3)

    def __post_init__(self):
        if self.end <= self.start or self.method not in ("BDF", "Radau"):
            raise ValueError("检查起止时间和积分器")
        if (
            self.mobility >= 1
            or self.initial_pad > self.max_pad
            or self.initial_stroke > self.max_stroke
        ):
            raise ValueError("限速幂次须在 (0,1)，初始行程不能超过上限")
        nonnegative = "initial_pad initial_stroke normal_damping friction pad_damping buffer_stiffness translation_stiffness translation_damping".split()
        for f in fields(self):
            k = f.name
            v = getattr(self, k)
            if f.type is float:
                if not np.isfinite(v) or (
                    k not in ("start", "end", "initial_gap")
                    and (v < 0 or v == 0 and k not in nonnegative)
                ):
                    raise ValueError(f"参数越界 {k}")
            elif k == "enable_capture":
                if not isinstance(v, bool):
                    raise ValueError(k)
            elif k != "method" and not (k == "robot_position" and v is None):
                a = np.asarray(v, float)
                if not np.isfinite(a).all():
                    raise ValueError(k)
                if k.endswith("inertia"):
                    if a.shape == (3, 3) and np.allclose(a, a.T, rtol=0, atol=1e-12):
                        a = a[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
                    if a.shape == (3,):
                        a = np.r_[a, 0.0, 0.0, 0.0]
                    if a.shape != (6,) or min(np.linalg.eigvalsh(inertia(a))) <= 0:
                        raise ValueError(k + " 必须对称正定")
                elif k == "component_atol":
                    if a.shape not in ((0,), (31,)) or np.any(a <= 0):
                        raise ValueError("分量容差需填31个正数或留空")
                elif a.shape != ((4,) if "quaternion" in k else (3,)) or (
                    k.endswith(("quaternion", "normal", "axis")) and np.linalg.norm(a) < 1e-14
                ):
                    raise ValueError(k + " 维度或方向无效")
                object.__setattr__(self, k, tuple(a.tolist()))


def inertia(a):
    x, y, z, b, d, e = a
    return np.array([[x, b, d], [b, y, e], [d, e, z]])
