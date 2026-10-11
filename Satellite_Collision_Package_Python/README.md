# Satellite Collision Package (Python)

This is a Python reimplementation of the MATLAB delivery package. It simulates
two rigid satellites during compliant contact, capture, compliant attachment,
and post-capture rigid-body attitude control with three reaction wheels.

## Quick start

```bash
cd Satellite_Collision_Package_Python
python run_demo.py
```

The command writes a timestamped directory under `results/`. Each run contains
`inputs.csv`, `summary.csv`, per-case contact/attitude/wheel histories, and PNG
plots. Use `run_sweep` for a one-parameter comparison.

## Python API

```python
from satellite_collision import CollisionConfig, run_case, run_sweep

result = run_case(CollisionConfig(relative_speed_mps=0.15, angle_deg=5))
summary = result.summary()

results = run_sweep("device_stiffness_npm", [20, 40, 80])
```

The simulator intentionally separates public inputs (`CollisionConfig`) from
derived physics/control parameters. This is useful for Bayesian optimization:
construct a configuration, run `run_case`, and use selected summary values as
objectives and constraints.

## 可视化界面

首次使用或需要分享给其他人，请阅读 [网页使用与本地运行指南](../网页使用与本地运行指南.md)。

在本文件所在目录运行 `python -m streamlit run app.py`，浏览器访问
`http://localhost:8501`。界面需要 Streamlit 1.64 或更新的 1.x 版本。

- **仿真与结果**：八项输入均可编辑，名称后标注 Python 变量名；速度、倾角、刚度、阻尼置顶，下方可编辑两星质量与接触点坐标。
  顶部输出严格采用 `bo_objective_example.evaluate` 的四项，下面保留全部原有指标、评分、动画和时程。
- **评分设置**：设置各指标权重、满分目标 a、零分边界 b 和独立的可选允许上限。
  权重必须合计 100%；转速、电流的边界以额定限值的百分数填写。
  默认权重为 30/15/15/10/10/5/10/5/0%，a、b 默认未标定，不生成虚构的综合分。
  接触/柔性阶段和总时长在这里统一设置，默认 12/60 秒。
- **历史结果**：自动读取 `results` 中的新旧工况，支持多选比较、查看当时评分快照、
  将旧工况的八项输入载回仿真页。比较使用同一个当前评分标准；改权重后无需重算动力学。

新工况自动保存输入、CSV 时程和 `case_01/evaluation.json`（包含当时评分标准和结果）；
全局评分设置保存在 `ui_scoring_settings.json`，重启后仍保留。
姿态偏离取相对初始姿态的最短旋转角（四元数符号不影响结果），
切向错位取接触期间三维切向位移模长，飞轮峰值取三轴绝对值的最大值。

捕获失败或超过已知行程/执行器及用户配置的上限时不可行；数据缺失或积分未完成时评价无效。
不同观察时长的记录不参与同一排名。旧 CSV 若没有四元数或三维切向错位列，
保留能读取的指标并标明缺失，不用欧拉角分量峰值或单轴错位冒充所需指标。
评分边界不是结构允许上限，捕获瞬间的最小压入量/错位条件也不是全过程上限。
所有已评分结果仅对已配置约束负责，尚未指定的工程约束仍需标定。

验证界面和评分逻辑：`python -m unittest discover -s tests -p "test_*.py" -v`。

### 动画与时程曲线

单次结果按“全过程动画 → 碰撞细节动画 → 关键输出时程 → 仿真评分指标”排列。
网页不再展示 Python 静态结果图；命令行导出仍保留原始 PNG。

全过程动画从记录的初始时刻播放到结束时刻，默认成功工况为 0～60 s。
球形示意及经纬线与本体系 RGB 轴同步展示两星三维姿态，镜头平移跟随目标星质心。
Pₜ、Pᵣ 为模型指定接触点，质心至接触点的虚线是位置向量，不是实体杆。
球体半径仅用于显示；当前模型未定义外壳形状，不按球面相交判断碰撞。
独立控制栏提供播放、暂停、重播、逐帧、时间滑块、速度倍率和事件跳转。
播放按实际时间差调度，默认 4×，绘图开销可能使回放更慢。
全过程坐标范围与轴比例固定，采用正交投影，避免播放时坐标框伸缩。

碰撞细节动画从接触前播放到记录结束（完整工况至 60 s）：左侧是可旋转的三维接触点特写，
三个轴为法向 N、切向 T₁、切向 T₂，均为真实毫米值，T₂ 按 N × T₁ 定向。
蓝、橙半透明面标出两侧局部参考界面，红色体积及数字表示等效压入量，不透明粗紫线显示三维相对轨迹。
界面为平行切平面示意，不能据此推断实际表面倾斜、厚度或变形；三轴独立定标。
右侧将两星置于固定展示位置，只表达三维姿态而非相对位置。
为观察微小旋转，姿态示意可选择 ×1/×10/×100/×1000（默认 ×100）；
位移和真实转角读数始终不放大。默认 1× 回放，可切换 0.05× 慢放，动画下附解释。
动画保留碰撞法向力、压缩量、切向错位及偏航的实际峰值帧，并提供峰值跳转按钮。
左侧原点随目标接触点运动，坐标轴随目标星旋转；刚性化后相对位置固定，右侧仍显示整体姿态变化。
外形尺寸均为示意。缺失后续运动的旧记录不外推、不伪造至 60 s。

时程优先展示 objective_peak_normal_force、max_tangent_displacement_mm、max_yaw_deg
的累计峰值／最大绝对值，再展示法向力、切向力、压缩量、三维切向错位、
相对初始姿态偏离和角速度模长，各图标注英文变量。未捕获工况的目标惩罚值 1e6
只在输出表中显示，不画成物理力。飞轮转速和电流时程已移除，评分中的对应指标保留。

新记录保存 motion_history.npz；刚性化前使用求解器状态，之后利用组合体姿态、
固定相对几何和质心匀速运动重建两星运动。时程抽样保留极值，汇总使用完整数据。

### 单变量多工况

在左侧选择“单变量多工况”，选定自变量，然后输入例如 `0.08, 0.10, 0.12`。
网页八项输入均可参与批量变化；接触点选择一个坐标分量，一次只改变一个标量，其余设置固定。
每批 2～30 个不同值，可用中英文逗号、分号、空格或换行分隔。
计算前统一检查所有值，运行中显示进度；每组单独保存，某组失败后继续其他组。

批量结果按自变量数值排序，给出九项输出及综合评分的折线图，并可选某组查看动画和
时程。缺失或失败点不补零，评分未标定/不可行时不生成综合分。
`results/batches` 中的批次清单记录自变量、参数值、完成/失败状态及工况位置，
历史页“查看历史批次的单变量折线图”可在重启后重新打开整批结果。

### 离线数值采样与 Excel

网页已移除“逐步扩半径采样”和“输入输出库”入口；已有历史工况与离线 Excel 文件保留。
下面仅说明已有命令行采样脚本。默认样例中心为 `(0.10, 0, 40, 35)`，
对应 `speed / angle / stiffness / damping`；初始半径为 `(0.02, 2, 8, 7)`，单位分别为
m/s、°、N/m、N·s/m。默认 3 轮、每轮 4 组、半径扩大倍数 2，连同中心共 13 次尝试。
中心、各维半径、轮数、每轮组数、扩大倍数和随机种子可通过命令行参数调整。

先计算中心，再从逐轮扩大的四维矩形范围中随机组合输入；第二轮起只取上一轮范围之外的区域。
不预设工程可行域，不把负速度、负刚度等候选截断到边界；逐组校验、仿真，报错记录原因并继续。
正常完成但未捕获的结果仍保留。采样完成只说明已探索这些点，不代表已确定整个可行域。

也可在项目目录直接运行：

```bash
python -m pip install openpyxl
python sampling.py --rounds 3 --per-round 4 --growth 2 --seed 42
```

`results/输入输出库.xlsx` 汇总全部可读取的历史记录；每批采样另存
`results/sampling/<批次>/输入输出库.xlsx`，每完成一组更新一次。
Excel 只有 8 列：`speed`、`angle`、`stiffness`、`damping`、
`objective_peak_normal_force`、`max_tangent_displacement_mm`、`max_yaw_deg`、`captured`。
标题批注标明单位，未定义的量留空；其余输入、输出、采样配置及失败信息保存在原始文件和批次 JSON 中。

四个输出严格沿用 `evaluate`：未捕获时法向力目标值是 `1e6`，`captured` 为 0/1；
切向位移采用原函数的切向投影峰值，偏航角采用欧拉 yaw 的绝对峰值，
与原评分中的三维切向错位、四元数姿态偏离分别展示。旧历史记录会从已有时程补充这四项，不改写旧文件。
