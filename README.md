# 机器人卫星碰撞与连接仿真器 · v3.5

当前开发主线为 `main`（v3.5）。旧版保存在 [v3 标签](https://github.com/skm2333/satellite-collision-simulator/tree/v3)（`0c6d753`）。需要单独查看旧版时，在仓库根目录执行 `git worktree add --detach ../satellite-collision-v3 refs/tags/v3`。

[默认参数和来源](docs/v3.5-参数表.md) · [设计与工况](docs/v3.5-开发交接.md) · [验证记录](docs/v3.5-验证.md)

《动力学建模报告_v3.5-20261223》第二章与 Python 默认参数表对应修订 `20261223-eq47a-v1`。捕获按式（2-37）执行。检测实际界面法向速度由负转正的过零点，此时 g ≤ 0 且实际切向速率严格小于门限即捕获。默认门限 0.01 m/s。若该次不满足，继续检查后续过零点。

**稳定连接**　仿真结束后，从终点沿 H 阶段的原始积分采样点向前检查。锚点法向偏差绝对值、切向偏差、连接变形速率和相对角速率的默认上限依次为 1.2 mm、1 mm、1 mm/s 和 0.1°/s。四项连续达标至结束且时长至少 1 s 时，记录末段起点为稳定时刻。判定参数见[参数表](docs/v3.5-参数表.md)，可在网页“稳定连接判定”中修改。连接变形速率按式（2-41）扣除共同转动。

单次结果通过 `result.stability` 提供，命令行和 case.json 使用 `stability` 对象，包含 `stable`、`stable_time_s`、`final_duration_s`。未达标时稳定时刻为空。汇总表的“稳定连接”列中 1 表示达标，0 表示未达标。历史实验保留原修订和原统计结果。

默认中心正碰可直接观察捕获。在「捕获与连接」页面查看过零时刻及判定数据。「附着与连接」预设组提供同一 10° 斜碰下两种门限的对照。历史 case.json 请用导出时的提交复跑，前一版界面过零程序为 5e487a8，早期保持时间版为 248f323。

## 正式工况与实验记录

[工况设计](docs/v3.5-仿真工况设计.md) · [实验操作说明](docs/v3.5-实验操作.md)

侧栏选择「正式工况与扫描」，可执行 A、B 典型算例和 C、D 参数扫描，也可自选变量。先核对公共参数与逐行覆盖项，再提交本地后台任务。在「实验记录」查看进度、恢复任务、绘制参数响应图并加载时程。旧版三个前台入口继续用于临时试算，结果需自行导出。

## 启动

### 从 PowerShell 直接启动

打开 PowerShell（含显示 `(base)` 的 Conda PowerShell），执行以下命令，无需激活项目虚拟环境。

~~~powershell
Set-Location "C:\Users\shang\Desktop\毕业设计\AAA毕业设计\satellite-collision-simulator"
.\.venv\Scripts\python.exe -B -m streamlit run app.py --server.address 127.0.0.1 --server.port 8503 --browser.gatherUsageStats false
~~~

命令直接使用项目虚拟环境中安装的 Streamlit 1.64.0，避免 Conda base 环境的旧版 Streamlit 引发参数兼容问题。

访问 http://127.0.0.1:8503 ，Ctrl+C 停止。

### 首次安装与启动

在本目录打开 PowerShell。已有 .venv 时直接执行最后一行。首次安装建议使用 Windows 64 位 Python 3.13。

~~~powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\启动.ps1
~~~

访问 http://127.0.0.1:8503 ，Ctrl+C 停止。如果系统限制 PowerShell 脚本，可直接执行下面的命令。

~~~powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8503
~~~

## 网页操作

1. 侧栏选择单工况、单变量扫描或多参数批量，再选基础基准、斜碰与偏心、缓冲与限位、附着与连接或扰动工况。切换预设前先导出要保留的结果。
2. 直接输入质心时，修改目标面位置会改变对准关系。按间隙布置时，程序反算机器人位置，切向偏差只保留切平面分量。法线偏航从 −X 朝 −Y 为正，仰角朝 +Z 为正。输入四元数 wxyz。惯量按 xx、yy、zz、xy、xz、yz 输入矩阵元素，也支持三个主惯量。接触点与锚点独立。
3. 扫描时用逗号或空格分隔数值。批量表可选列和增删行，留空沿用下方公共值。捕获开关用 0、1。每个工况单独检查，失败原因显示在汇总表。高级区可改模型幂次，修改后注意材料系数量纲变化。分量绝对容差对应两星各 13 维（位置、四元数、速度、本体系角速度），再接 s、q、切向变形三分量。端点辅助坐标激活期间行程容差作用于无量纲坐标。
4. 点「开始仿真」。修改输入后重新提交才会替换最近一次结果。「工况对比」可叠加全部成功工况的同一数值列。回放中整体视图为惯性系，右图为导轨示意，蓝色短线为目标面与导轨交点，超出画面时隐藏。星体尺寸与垫厚为示意。回放加密事件帧，播放速度不表示真实历时。
5. 点「生成完整 ZIP」再下载。大量工况或细采样会增加内存和导出时间。用「恢复默认参数」清除本次会话设置与结果。

## 复跑与测试

~~~powershell
.\.venv\Scripts\python.exe -m satellite_collision.reference --csv baseline.csv --zip baseline.zip
.\.venv\Scripts\python.exe -m satellite_collision.reference --config .\case_01\case.json --method Radau --csv check.csv
.\.venv\Scripts\python.exe -m satellite_collision.reference --duration 1 --angle-deg 10
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~

第二行需先解压 ZIP 到当前目录。命令行接受当前修订的 case.json，拒绝旧版配置。保存模型修订、Git 提交、归一化方向、实际初值和参数。summary.csv 汇总各工况，common_inputs.json 记录公共输入（法线偏航和仰角用度）。批量覆盖项中 yaw、elevation 同样用度，case.json 的 config 按 SI 保存实际求解参数。

| 每个工况的文件 | 用途 |
|---|---|
| case.json | 复跑配置及来源，失败时含错误 |
| history.csv | 原始接受步与事件状态，同一时刻保留切换后状态 |
| uniform.csv | 等间隔比较用，末端补终点，数值线性插值、四元数再归一化，离散列左保持 |
| events.csv | 事件名和绝对时刻 |
| phases.csv | 按连续阶段统计峰值与矢量冲量增量的模，分界点共享 |

A 为接近或捕获前分离，C 为接触，E 为接入，H 为连接保持。终止时刻 A、C 对应 `not_captured`，E 对应 `engaging`，H 对应 `connected`。H 从固定装置完全接入开始，两星仍可相对运动。稳定连接按第 2.8.3 节单独评价。力为机器人侧载荷，分量和质心力矩在惯性系，角速度输入和两星 spin 在本体系，锚点误差在目标系。relative_rotation_rad 为相对姿态相对初态的旋转矢量。带 contact、connection、total 的力和冲量分别对应串联支路、固定装置及合计。normal_force_n 正压负拉，axial_n 为导轨投影 Q。能量残差为机械能增量加累计耗散再减 switch_integral_j。峰值以原始样点统计，插值文件不用于事件定位。

## 源码定位

- reference_config.py、case_inputs.py 管理配置、表单标签和预设。
- satellite_collision/dynamics.py 实现状态、几何、刚体运动、连接、能量与冲量。series.py 实现界面、两级本构、式（2-34）求根。
- integration.py 处理 BDF/Radau 接受步、端点坐标和离散事件。reference.py 提供 run_reference、后处理及命令行。
- app.py、results.py、replay.py 负责交互、导出和双视图。Chrono 对照需另行建立物理模型。
