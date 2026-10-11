# 输入与输出说明

## 1. 公开输入: `CollisionConfig`

| 输入字段 | 单位 | 作用 |
|---|---:|---|
| `relative_speed_mps` | m/s | 两星质心接近速度 |
| `angle_deg` | deg | 目标星接触法线倾角 |
| `device_stiffness_npm` | N/m | 缓冲机构刚度，接触和附着阶段均使用 |
| `device_damping_nspm` | N s/m | 缓冲机构阻尼，接触和附着阶段均使用 |
| `target_mass_kg`, `robot_mass_kg` | kg | 目标星和机器人卫星质量 |
| `target_point_m`, `robot_point_m` | m | 两个本体系接触点坐标 |
| `attitude_bandwidth_radps` | rad/s | 姿态外环设计带宽 |
| `rate_bandwidth_radps` | rad/s | 角速度环设计带宽 |
| `current_bandwidth_radps` | rad/s | 电流 PI 环设计带宽 |
| `wheel_max_torque_nm`, `wheel_max_current_a` | N m, A | 飞轮执行器约束 |
| `capture_penetration_m` | m | 捕获所需最小压入量 |
| `capture_speed_mps` | m/s | 捕获所允许的最大接触点相对速度 |
| `capture_offset_m` | m | 捕获所允许的最大切向错位 |

`CollisionConfig` 还包含接触本构参数、初始速度/角速度和积分精度参数。它是唯一建议由用户或优化器修改的对象。

## 2. 内部派生参数

`build_parameters(config)` 将公开输入变换成不可变的 `Parameters` 和 `Control`：

- `Parameters`: 质量、惯量、初始位置、接触模型系数和捕获阈值。
- `Control`: 姿态/角速度控制增益、电机 PI 增益、飞轮惯量、力矩/电流/电压/转速限制。

这一步将物理模型与用户界面分开，避免优化时错误地修改内部状态。

## 3. 程序输出: `SimulationResult`

| 输出 | 含义 |
|---|---|
| `captured` | 是否满足捕获事件条件 |
| `first_contact_s`, `capture_s`, `rigidization_s` | 首次接触、捕获和刚性化时刻 |
| `contact_time`, `contact_state`, `attached` | 碰撞和柔性附着阶段完整状态时程 |
| `attitude_time`, `attitude_quaternion`, `attitude_rate` | 全过程姿态和角速度时程 |
| `wheel_speed`, `wheel_current` | 三个飞轮的电机状态 |
| `history()` | 返回接触、姿态、飞轮三个 Pandas DataFrame |
| `summary()` | 返回适合对比和优化的一行标量指标 |

## 4. 给贝叶斯优化的标准接口

```python
from satellite_collision import CollisionConfig, run_case

def objective(x: list[float]) -> tuple[float, dict[str, float]]:
    speed, angle, stiffness, damping = x
    result = run_case(CollisionConfig(
        relative_speed_mps=speed,
        angle_deg=angle,
        device_stiffness_npm=stiffness,
        device_damping_nspm=damping,
    ))
    metric = result.summary()
    # 示例: 最小化峰值法向力，同时把捕获和滑移作为约束。
    penalty = 1e6 if not result.captured else 0.0
    value = float(metric["PeakImpactNormal_N"] + penalty)
    constraints = {
        "captured": float(result.captured),
        "max_slip_mm": float(metric["MaxAbsTangentDisplacement_mm"]),
        "max_yaw_deg": float(metric["MaxAbsYaw_deg"]),
    }
    return value, constraints
```

不要将图片或 CSV 当作优化器的输入；BO 每一次评估都应直接读取 `summary()` 的数值输出。
