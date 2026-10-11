# MATLAB 到 Python 的完整转换说明

## 转换原则

本目录不是把 MATLAB 语法机械替换成 Python 语法，而是保持模型、变量含义、
输入输出和调用顺序不变，再做必要的语言适配。

- MATLAB `struct` -> Python 嵌套 `dict`。例如 `p.robot.mass` -> `p["robot"]["mass"]`。
- MATLAB 一基索引 -> Python 零基切片。`x(17:20)` -> `x[16:20]`。
- MATLAB 列向量 -> NumPy 一维数组；矩阵乘法仍用 `@`。
- MATLAB `ode15s` -> `scipy.integrate.solve_ivp(method="BDF")`。两者都面向刚性微分方程。
- MATLAB Event function -> `solve_ivp(..., events=...)` 的终止事件。
- MATLAB `table/writetable` -> `pandas.DataFrame/to_csv`。
- MATLAB PNG/FIG -> Python PNG。MATLAB 专有 `.fig` 没有强行伪造；Python 图由 Matplotlib 源码可重画。

## 调用链对照

```text
MATLAB                                  Python
run_collision_demo.m                    run_collision_demo.py
  delivery_run.m                          private/delivery_run.py
    delivery_parameters.m                   private/delivery_parameters.py
    simulate_controlled_...m                private/simulate_controlled_...py
      dynamics_rhs.m                          private/dynamics_rhs.py
      contact_model.m                         private/contact_model.py
      quaternion helpers                      private/quat_*.py
      compute_history.m                       private/compute_history.py
      compute_metrics.m                       private/compute_metrics.py
    delivery_extract.m                      private/delivery_extract.py
    delivery_plot.m                         private/delivery_plot.py
```

## 逐文件对照

| MATLAB 文件 | Python 文件 | 转换内容 |
|---|---|---|
| `run_collision_demo.m` | `run_collision_demo.py` | 保留同一份默认输入区；`overrides` 仍可覆盖输入。 |
| `verify_package.m` | `verify_package.py` | 保留基准捕获与峰值力回归检查。 |
| `baseline_default_params.m` | `private/baseline_default_params.py` | 飞轮、电机、控制、扰动、激振、仿真默认数据逐项转为字典。 |
| `default_params.m` | `private/default_params.py` | 两星、接触、设备、附着、扫描默认参数逐项保留。 |
| `delivery_parameter_label.m` | `private/delivery_parameter_label.py` | 所有可扫描变量的中文名、单位、向量标记。 |
| `delivery_parameters.m` | `private/delivery_parameters.py` | 输入合法性和参数换算委托给 `CollisionConfig/build_parameters`；输出仍是 MATLAB 字段形状的 `p, control`。 |
| `delivery_run.m` | `private/delivery_run.py` | 单工况/参数扫描、逐工况目录、CSV、汇总和绘图。 |
| `delivery_extract.m` | `private/delivery_extract.py` | 接触、姿态、飞轮时程转换为 DataFrame，输出汇总行。 |
| `delivery_plot.m` | `private/delivery_plot.py` | 对应图 2--5 和扫描图 9。 |
| `simulate_controlled_rigid_attachment_case.m` | `private/simulate_controlled_rigid_attachment_case.py` | 保留撞击、柔性附着、刚性组合体三阶段语义；实际求解器实现集中在 `satellite_collision/simulation.py`，避免同一动力学公式复制两遍。 |
| `dynamics_rhs.m` | `private/dynamics_rhs.py` | 33 维机械状态的刚体平动、欧拉方程、四元数和耗散能量导数。 |
| `contact_model.m` | `private/contact_model.py` | Hertz/Hunt-Crossley 法向力、设备弹簧阻尼、切向刷毛/库仑摩擦、附着约束和耗散功率。 |
| `combined_geometry.m` | `private/combined_geometry.py` | 组合体质心偏移、平行轴惯量、法线等效惯量和力臂。 |
| `compute_history.m` | `private/compute_history.py` | 全时程接触力、变形、速度、力矩、滑移、几何诊断。 |
| `compute_metrics.m` | `private/compute_metrics.py` | 峰值力、能量、残余角速度、力臂和压入量指标。 |
| `mechanical_energy.m` | `private/mechanical_energy.py` | 两星平动和转动机械能。 |
| `unpack_state.m` | `private/unpack_state.py` | 33 维机械状态按原字段拆包。 |
| `normalize_vec.m` | `private/normalize_vec.py` | 法向量归一化。 |
| `quat_normalize.m` | `private/quat_normalize.py` | 四元数归一化与退化保护。 |
| `quat_multiply.m` | `private/quat_multiply.py` | 标量在前的 Hamilton 乘法。 |
| `quat_derivative_body_rate.m` | `private/quat_derivative_body_rate.py` | `qdot = 0.5 q [0, w]`。 |
| `quat_to_rotm.m` | `private/quat_to_rotm.py` | 本体系到惯性系旋转矩阵。 |

## 状态向量逐项对照

MATLAB 碰撞阶段的机械状态共有 33 维；Python 同名的
`private/unpack_state.py` 保留同样顺序：

| MATLAB 下标 | Python 切片 | 含义 |
|---:|---:|---|
| `1:3` | `0:3` | 机器人位置 `rRobot` |
| `4:7` | `3:7` | 机器人四元数 `qRobot` |
| `8:10` | `7:10` | 机器人速度 `vRobot` |
| `11:13` | `10:13` | 机器人角速度 `wRobot` |
| `14:16` | `13:16` | 目标星位置 `rTarget` |
| `17:20` | `16:20` | 目标星四元数 `qTarget` |
| `21:23` | `20:23` | 目标星速度 `vTarget` |
| `24:26` | `23:26` | 目标星角速度 `wTarget` |
| `27:29` | `26:29` | 切向刷毛位移 `xiTangent` |
| `30:33` | `29:33` | 总/法向/切向/设备耗散能量 |

完整受控状态在此之后依次增加飞轮转速、三相电流和 PI 积分器。原 MATLAB
三阶段控制公式集中到 Python 的 `satellite_collision/simulation.py`，其中保留了
`controlled_two_body_rhs`、`controlled_composite_rhs`、捕获事件和飞轮电机环路的同等计算。

## 已核对的基准值

同样的基准输入、短时积分验证得到：

| 指标 | MATLAB | Python |
|---|---:|---:|
| 首次接触时刻 | 0.500000 s | 0.500000 s |
| 捕获时刻 | 0.591994 s | 0.591994 s |
| 撞击法向力峰值 | 8.056618 N | 8.056597 N |
| 撞击切向力峰值 | 0.024934 N | 0.024934 N |

微小差异来自 MATLAB `ode15s` 与 SciPy BDF 的自适应步长实现不同，而不是模型参数变化。

## 目前的输出差异

- Python 写出 CSV 与 PNG；不输出 MATLAB 专有 `MAT`、`FIG`。
- Python 的公共 API 是 `CollisionConfig -> run_case -> SimulationResult`，便于 BO 直接读取 `summary()`；同名 `private/` 模块则用于逐文件核对。
- 若你必须和既有 MATLAB 流程逐文件比较，优先调用 `run_collision_demo.py`，其参数名、运行模式和输出文件名均按 MATLAB 版本保持。
