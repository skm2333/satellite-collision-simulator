# 组合体惯量 Bug：原因、具体代码与修复方式

> 整理日期：2026 年 9 月 30 日。本文对照项目压缩包中的修复前代码与当前网页使用的修复后代码。文中“旧版行号”指压缩包内文件，“当前行号”指本次核对时的工作目录文件。

## 1. 问题概述

在相对速度为 **0.4 m/s**、机构阻尼为 **50 N·s/m** 的工况下，旧程序已经完成捕获，但在后续刚性组合体姿态控制阶段出现 `numpy.linalg.LinAlgError: Singular matrix`，无法计算到预定结束时刻。

主要问题是：**把刚性连接后本应作为固定参数的组合体本体系惯量矩阵，放入了数值积分状态向量。** BDF 求解器计算数值雅可比时会扰动状态分量，因此也会扰动这九个惯量元素。旧程序直接使用试探状态中的惯量进行矩阵求解，给非物理矩阵进入动力学计算留下了路径；既有排查记录在该路径上观察到了数值溢出和非有限惯量。

修复的核心是：**动力学状态与固定参数分开传递，让惯量矩阵不再参与状态方向的数值差分扰动。**

## 2. 哪个工况暴露了问题

| 输入 | 数值 |
| --- | --- |
| 两星质心相对速度 `relative_speed_mps` | 0.4 m/s |
| 接触法线倾角 `angle_deg` | 0° |
| 机构刚度 `device_stiffness_npm` | 40 N/m |
| 机构阻尼 `device_damping_nspm` | 50 N·s/m |
| 目标星质量 `target_mass_kg` | 1000 kg |
| 机器人质量 `robot_mass_kg` | 10 kg |
| 目标星接触点 `target_point_m` | (−0.48, 0.40, 0) m |
| 机器人接触点 `robot_point_m` | (0.62, 0, 0) m |

其他设置：初始间距 0.05 m；两星初始角速度为零；接触及柔性阶段结束时刻为 12 s；总仿真时长为 60 s；采用 BDF 积分，最大步长 0.002 s，相对、绝对容限分别为 `1e-7`、`1e-9`。

根据[此前的报错排查记录](E:/国萌老师本研/Satellite_Collision_python/说明/阻尼50工况报错分析.md)，旧版计算过程为：

| 时刻 | 状态 |
| --- | --- |
| 约 0.23093 s | 触发捕获事件 |
| 12 s | 柔性阶段完成，进入刚性组合体姿态控制 |
| 约 31.84525 s | 求解器试探计算中发生异常，报 `Singular matrix` |
| 60 s | 原计划终点，旧版未能到达 |

因此，这个案例应归类为“**已捕获，但后续数值计算失败**”。报错也不能说明阻尼 50 N·s/m 本身不合理。

## 3. 修复前：具体哪几行存在问题

旧代码来源：[项目压缩包](E:/国萌老师本研/Satellite_Collision_python/Satellite_Collision_python.zip)内的 `Satellite_Collision_Package_Python/satellite_collision/simulation.py`。以下代码片段直接摘自该文件。

### 3.1 `_merge_state`：把惯量矩阵拼进状态向量

旧版第 203、206～207 行：

```python
i_body = r_target.T @ i_inertial @ r_target
omega = np.linalg.solve(i_body, r_target.T @ angular - wheel_momentum)
return np.r_[com, qt, vcom, omega, x[29:38], i_body.reshape(-1)]
```

`i_body` 是组合体绕质心、在所选本体系中表达的 3×3 惯量矩阵。`i_body.reshape(-1)` 将矩阵展平成九个数，最后一行把它们与位置、姿态、速度等状态拼在一起，形成 31 维积分状态：

| 旧版状态切片 | 含义 | 维数 |
| --- | --- | ---: |
| `x[0:3]` | 组合体质心位置 | 3 |
| `x[3:7]` | 姿态四元数 | 4 |
| `x[7:10]` | 组合体质心速度 | 3 |
| `x[10:13]` | 组合体角速度 | 3 |
| `x[13:16]` | 飞轮转速 | 3 |
| `x[16:19]` | 电机电流 | 3 |
| `x[19:22]` | 电流控制积分状态 | 3 |
| `x[22:31]` | 组合体惯量矩阵的九个元素 | 9 |

前面的惯量合成包含旋转变换和平行轴项；本次修复重点不是改变这套合成公式，而是改变算出的惯量在求解器中的存放和传递方式。

### 3.2 `_composite_rhs`：从试探状态中读取惯量并直接求解

旧版第 210～215 行：

```python
def _composite_rhs(_: float, x: np.ndarray, c: Control) -> np.ndarray:
    q, omega, speed, current, integrator, inertia = quat_normalize(x[3:7]), x[10:13], x[13:16], x[16:19], x[19:22], x[22:].reshape(3, 3)
    speed_dot, current_dot, integrator_dot, d = _wheel_dynamics(q, omega, speed, current, integrator, c)
    momentum = inertia @ omega + c.rotor_inertia * speed
    omega_dot = np.linalg.solve(inertia, d["reaction"] - np.cross(omega, momentum))
    return np.r_[x[7:10], quat_derivative(q, omega), np.zeros(3), omega_dot, speed_dot, current_dot, integrator_dot, np.zeros(9)]
```

需要结合起来看三处：

1. `x[22:].reshape(3, 3)`：惯量来自当前传入的状态 `x`。该状态可能是求解器内部的试探状态，不一定是已经接受的物理解。
2. `np.linalg.solve(inertia, ...)`：直接用该惯量矩阵求角加速度。对应方程为 `I·ω_dot = τ − ω×(I·ω + h_w)`，其中 `h_w` 为飞轮角动量。
3. 末尾 `np.zeros(9)`：将惯量的九个时间导数设为零，表达“惯量不随时间变化”。

**关键区别：时间导数为零，不等于求解器不会对这个状态分量进行数值扰动。**

### 3.3 `run_case`：使用没有显式雅可比的 BDF 求解

旧版第 251 行：

```python
composite = solve_ivp(lambda t, x: _composite_rhs(t, x, c), (rigid_t, config.total_end_s), _merge_state(transition_x[-1], p, c), method="BDF", rtol=p.rtol, atol=p.atol, max_step=max_step)
```

此处没有传入 `jac`。本地安装的 SciPy BDF 实现会使用数值差分估算雅可比矩阵，其近似形式为：

```text
第 j 列 ≈ [f(t, x + h_j·e_j) − f(t, x)] / h_j
```

求解器依次扰动状态分量来观察动力学函数的变化。由于旧版把惯量也放进 `x`，惯量的九个元素同样进入了这项操作。

## 4. 为什么“导数为零”仍可能导致异常

“惯量导数为零”约束的是惯量在积分轨迹上的演化；雅可比计算考察的则是“假如当前状态的某一项稍有变化，整个右端函数会怎样变化”。这两件事不同。

当前模型中，刚性连接后的相对几何固定，所以**随组合体转动的本体系惯量**可以作为常量保存。惯性坐标系中表达的惯量仍可能随姿态变化，不能把两种表达混为一谈。

旧实现存在两类数值风险：

- 惯量矩阵的九个元素被当作独立分量扰动，求解器不会自动保持它的对称性、正定性等物理约束。
- 数值雅可比使用自适应差分步长。局部函数变化过小时，算法可能增大差分因子；在既有报错案例中，试探运算最终产生溢出和非有限值。

本地 SciPy 的 `num_jac` 和 `_dense_num_jac` 中可核对以下实际代码：

```python
h = (y + factor * y_scale) - y
f_new = fun(t, y[:, None] + h_vecs)
factor[max_diff < NUM_JAC_DIFF_SMALL * scale] *= NUM_JAC_FACTOR_INCREASE
```

这解释了为什么试探状态中的惯量可能偏离有效物理矩阵。这里不是说“所有常量作为零导数状态都会失败”；数学上这种扩维写法可以成立，但本程序没有必要让固定惯量接受这些数值扰动。

本案例的错误链条为：

```text
固定惯量被放进积分状态
          ↓
BDF 数值雅可比扰动惯量元素
          ↓
试探运算出现数值溢出，惯量含非有限值
          ↓
_composite_rhs 直接使用该矩阵求角加速度
          ↓
np.linalg.solve 报错，仿真中断
```

仅凭 `Singular matrix` 这条报错不能确定所有原因；需要结合状态布局、求解器调用方式和试探矩阵检查。本案例不应简单解释为“真实卫星的惯量矩阵变奇异了”。

## 5. 修复后：状态与固定惯量分离

当前代码：[satellite_collision/simulation.py](E:/国萌老师本研/Satellite_Collision_python/Satellite_Collision_Package_Python/satellite_collision/simulation.py:210)。

### 5.1 合并状态时分别返回动态状态和惯量

当前 `_merge_state` 第 220、227～228 行：

```python
i_body = _validate_composite_inertia(r_target.T @ i_inertial @ r_target)
composite_state = np.r_[qt, omega, x[29:38]]
return composite_state, i_body
```

刚性阶段只积分 16 个姿态及执行器状态：四元数 4 维，角速度、飞轮转速、电流和控制积分状态各 3 维。

相较旧版 31 维状态，移除了 9 个惯量分量；同时，当前模型中与姿态及飞轮子系统解耦的质心位置、质心速度共 6 维也不再纳入该阶段积分。前两个两体阶段仍各为 38 维。

### 5.2 动力学函数通过独立参数接收惯量

当前 `_composite_rhs` 第 231、239～242 行：

```python
def _composite_rhs(t: float, x: np.ndarray, c: Control, inertia: np.ndarray) -> np.ndarray:
    # 省略状态有效性检查和分量提取，见源文件。
    speed_dot, current_dot, integrator_dot, d = _wheel_dynamics(q, omega, speed, current, integrator, c)
    momentum = inertia @ omega + c.rotor_inertia * speed
    omega_dot = np.linalg.solve(inertia, d["reaction"] - np.cross(omega, momentum))
    derivative = np.r_[quat_derivative(q, omega), omega_dot, speed_dot, current_dot, integrator_dot]
```

以上为节选，注释所指的省略部分仍保留在实际代码中。角加速度方程和矩阵求解方法没有被替换；改变的是惯量从 `x` 内部取值变为由独立参数传入。

当前 `run_case` 第 282～283 行：

```python
composite_state, composite_inertia = _merge_state(transition_x[-1], p, c)
composite = solve_ivp(lambda t, x: _composite_rhs(t, x, c, composite_inertia), (rigid_t, config.total_end_s), composite_state, method="BDF", rtol=p.rtol, atol=p.atol, max_step=max_step)
```

这样，BDF 只对 16 维动态状态估算雅可比；`composite_inertia` 由闭包固定传入，不会被当作状态分量进行差分扰动。

### 5.3 增加检查，便于定位其他异常

[当前第 196 行起](E:/国萌老师本研/Satellite_Collision_python/Satellite_Collision_Package_Python/satellite_collision/simulation.py:196)的 `_validate_composite_inertia` 检查惯量是否为 3×3、是否所有元素有限、是否对称、是否正定。

此外，`_composite_rhs` 检查状态维数、状态数值和导数数值；每阶段积分后检查 `success`。这些检查用于尽早发现和说明异常，根本修复仍是把固定惯量移出积分状态。

## 6. 已有验证与证据范围

### 6.1 本次重新复现的直接证据

本次编写文档时，重新从压缩包载入旧代码，在 `_composite_rhs` 入口增加只读检查后运行原报错工况，并使用当前修复版运行相同输入。完整记录保存于[本次复核记录](E:/国萌老师本研/Satellite_Collision_python/说明/inertia_bug_verification_20260930.json)。本次环境为 NumPy 2.3.4、SciPy 1.16.3。

在旧版仿真时刻 **31.845246142995105 s**，检查捕获到以下试探惯量矩阵：

```text
[[161.97310403,   4.04818853,   0.        ],
 [  4.04818853, 204.79230169,   0.        ],
 [  0.        ,          inf, 187.74270572]]
```

异常位于旧版状态 `x[29]`，即矩阵 `inertia[2, 1]`（第三行、第二列）。此时 `x[:22]` 中的动态状态仍全部为有限值；该试探矩阵已含无穷大，且不再对称。

同时记录的调用栈明确经过：

```text
BDF._step_impl
  → jac_wrapped
  → num_jac
  → _dense_num_jac
  → fun(t, y[:, None] + h_vecs[:, ind])
  → _composite_rhs
```

这把异常定位到**数值雅可比的试探调用**，而不是已接受的正常积分轨迹。检查没有替换矩阵，也没有拦截原动力学运算；继续执行旧函数后，仍报 `LinAlgError: Singular matrix`，并出现 `overflow encountered in multiply`、`invalid value encountered in matmul` 警告。

相同工况在当前修复版中的复核结果为：

| 检查项 | 本次结果 |
| --- | --- |
| 是否成功捕获 | 是 |
| 捕获时刻 | 0.23092967754930016 s |
| 接触及柔性阶段结束时刻 | 12.0 s |
| 姿态仿真结束时刻 | 60.0 s |
| 汇总输出是否全部有限 | 是 |

### 6.2 回归测试与批量采样

现有[回归测试](E:/国萌老师本研/Satellite_Collision_python/Satellite_Collision_Package_Python/tests/test_corrected_engine.py:11)针对相对速度 0.4 m/s、阻尼 50 N·s/m 的原报错工况，检查：

- 三阶段初始状态维数依次为 `[38, 38, 16]`。
- 工况成功捕获，接触阶段到达 12 s，姿态阶段到达 60 s。
- 汇总输出及接触、姿态、飞轮时程中的数值均为有限值。

修复后的代码也用于已完成的 401 组采样（400 组扰动工况加 1 组基准工况）。[采样汇总](E:/国萌老师本研/Satellite_Collision_python/Satellite_Collision_Package_Python/results/numerical_bugfix_20260928_235551/run_summary.json)记录：401 组完成、0 组运行失败、0 组输出缺失；356 组捕获成功。采样范围与原报错复测工况不同，两者是互补验证。

这些结果说明修复通过了对应工况和本次采样范围的检查，不等于对全部参数空间的数值稳定性作出保证。

## 7. 向老师汇报时可以这样表述

> 我们在批量仿真中发现，某些工况虽然已经完成捕获，但后续姿态计算会报矩阵奇异。排查后发现，程序把刚性组合体的固定惯量矩阵当作状态变量一起积分。虽然代码把它的时间导数设为零，但求解器计算数值雅可比时仍会扰动这些矩阵元素，特定工况下引发数值溢出和矩阵求解失败。我们将固定惯量移出积分状态，作为独立参数传入，并补充有效性检查。修复后对原报错工况进行了回归验证，后续 400 组扰动工况及 1 组基准工况也均完成计算。

## 8. 查阅说明

- 修复前代码来自项目压缩包，正文保留其原行号和关键片段；当前工作目录已是修复后版本。
- 旧版[报错分析记录](E:/国萌老师本研/Satellite_Collision_python/说明/阻尼50工况报错分析.md)形成于修复前，其中“尚未修改求解代码”是当时状态，应结合本文理解。
- SciPy 数值差分机制依据本地安装源码核对：`scipy/integrate/_ivp/bdf.py` 中的 `BDF._validate_jac`，以及 `scipy/integrate/_ivp/common.py` 中的 `num_jac`、`_dense_num_jac`。
