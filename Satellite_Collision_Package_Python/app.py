from pathlib import Path
from dataclasses import asdict

import numpy as np
import pandas as pd
import streamlit as st

from satellite_collision import CollisionConfig, run_case
from satellite_collision.simulation import ENGINE_VERSION
from evaluation import (
    INPUTS, METRICS, default_profile, evaluate, load_history, load_profile,
    number, profile_id, save_run, validate_profile, write_json,
)
from batching import SWEEP_OPTIONS, configurations, load_batches, parse_values, run_batch
from visualization import batch_figure, batch_table, history_figures, load_visual_data
from bo_objective_example import KEY_INPUTS, KEY_OUTPUTS
from replay import replay_html, peak_markers
from ui_labels import MODEL_INPUT_LABELS, SUMMARY_LABELS, METRIC_SOURCES

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SETTINGS = ROOT / "ui_scoring_settings.json"

st.set_page_config(page_title="卫星碰撞仿真平台", page_icon="🛰️", layout="wide")
st.title("🛰️ 卫星碰撞与捕获仿真平台")
st.caption("输入设置 · 关键指标评价 · 历史工况比较")

if "profile" not in st.session_state:
    try:
        st.session_state.profile = load_profile(SETTINGS)
    except (OSError, ValueError, KeyError, TypeError) as error:
        st.session_state.profile = default_profile()
        st.warning(f"评分设置读取失败，已使用未标定的初始设置：{error}")
profile = st.session_state.profile
if st.session_state.get("page") not in (None, "仿真与结果", "评分设置", "历史结果"):
    st.session_state.page = "历史结果"
page = st.sidebar.radio("界面", ["仿真与结果", "评分设置", "历史结果"], key="page")
st.sidebar.caption(f"当前评分标准：{profile_id(profile)}")
st.sidebar.caption(f"当前仿真内核：定时合并版 · {ENGINE_VERSION}")

ADVANCED_INPUTS = (
    "device_stroke_m",
    "contact_radius_m", "capture_speed_mps", "capture_offset_m",
)


def fmt(value, digits=5):
    return "缺失" if number(value) is None else f"{float(value):.{digits}g}"


def render_standard(current):
    st.subheader("最终评分标准")
    st.write("先判定捕获、数据完整性和已配置的允许上限，再进行加权评分。所有比较工况使用同一套权重、评分边界和观察时长。")
    st.latex(r"s_i=\begin{cases}100,&x_i\le a_i\\100\frac{b_i-x_i}{b_i-a_i},&a_i<x_i<b_i\\0,&x_i\ge b_i\end{cases}\qquad S=\sum_i\frac{w_i}{100}s_i")
    st.caption("权重以百分数填写且合计为 100%。a 是满分目标，b 是零分边界；b 不等同于物理允许上限。权重为 0 的指标仅作诊断。")
    rows = []
    for key, label, _, unit, _ in METRICS:
        rule = current["rules"][key]
        rows.append({"指标": label, "评分单位": unit, "权重（%）": rule["weight"],
                     "满分目标 a": fmt(rule["a"]) if rule["a"] is not None else "待标定",
                     "零分边界 b": fmt(rule["b"]) if rule["b"] is not None else "待标定",
                     "额外允许上限": fmt(rule["limit"]) if rule["limit"] is not None else "未设置"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(f"统一观察设置：已捕获工况在 {current['contact_end_s']:g} s 定时合并，总时长 {current['total_end_s']:g} s。姿态偏离相对初始姿态，末端角速度取总时长末端的模长。")
    st.caption("飞轮转速、电流先除以本工况额定限值，换算成百分比再评分；行程和执行器上限始终检查。超限判定使用 0.001% 相对数值容差（绝对下限 1e-8），达到电流限值不等于超限。")
    st.caption("捕获失败不参加排名；缺失、非有限数据或仿真未完成时评价无效；时长不一致时不参与当前评分。8 mm 捕获偏移阈值和 2 mm 最小压入量不作为全过程上限。")
    st.info("这是一套待工程标定的评价方法。未填写的结构/姿态允许上限不作合格承诺；即使有分数，也仅表示满足已配置约束后的相对任务表现。")


@st.cache_data(show_spinner=False, max_entries=12)
def cached_visual_data(case_dir, fingerprint):
    return load_visual_data(case_dir)


@st.cache_data(show_spinner=False, max_entries=6)
def cached_animation(motion, record, focus, rotation_gain=1, history=None):
    """Revision 6: pose and instantaneous curves share one playback clock."""
    return replay_html(motion, record, focus, rotation_gain, history=history)


def render_visuals(record, scope):
    case = Path(record.get("_case_dir", RESULTS / record["id"]))
    files = [p for p in case.glob("*") if p.suffix in (".csv", ".npz")]
    fingerprint = tuple((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in sorted(files))
    data, messages = cached_visual_data(str(case), fingerprint)
    st.subheader("两星运动动画 · 全过程")
    for message in messages:
        st.warning(message)
    if "motion" in data:
        motion = data["motion"]
        record = dict(record, replay_peak_events=peak_markers(data))
        history = {key: data[key] for key in ("contact", "attitude") if key in data}
        st.caption(f"从接触前到仿真结束：{motion['time'][0]:g}–{motion['time'][-1]:g} s。蓝色球为目标星，橙色球为机器人星（外形示意）；Pₜ、Pᵣ 是两星指定接触点。")
        st.caption("动画旁的四图与播放、暂停、逐帧和时间拖动同步：法向力、切向位移、偏航角、压缩量。窄屏时曲线显示在动画下方。")
        st.iframe(cached_animation(motion, record, "full", history=history), height="content")
        expected_end = number(record.get("total_end_s"))
        if expected_end is not None and motion["time"][-1] < expected_end - 1e-6:
            st.info(f"该历史工况只保存到 {motion['time'][-1]:g} s（未捕获工况可能在接触阶段结束），无法展示缺失的后续运动；没有外推或伪造到 {expected_end:g} s。")
        st.markdown("**全过程动画说明**")
        st.caption("全过程采用固定坐标范围、固定轴比例与正交投影，播放不会自动伸缩；仍可手动调整视角。")
        st.markdown("镜头平移跟随目标星质心，保留两星的真实相对位置和三维姿态。球体半径仅为显示尺寸，模型没有定义外壳几何；接触发生在指定的 Pₜ、Pᵣ，而非按球面相交判定。球面经纬线随本体旋转，红、绿、蓝短轴分别为本体系 X、Y、Z 轴。蓝、橙虚线是从质心到指定接触点的位置向量（target_point_m / robot_point_m 经姿态旋转），不是实体杆；两接触点间的短线表示相对位移，变绿仅表示已捕获。可以旋转视角、逐帧查看或跳转至首次接触、捕获、刚性化。默认 4× 回放，绘图耗时可能使实际播放更慢。")
        st.subheader("碰撞细节动画 · 毫米位移与两星旋转")
        if record.get("first_contact_s") is not None:
            gain = st.selectbox("微小转角显示倍数", [1, 10, 100, 1000], index=2,
                                format_func=lambda value: f"×{value}" + ("（真实转角）" if value == 1 else "（仅姿态示意放大）"),
                                key=f"rotation_gain_{scope}_{record['id']}")
            st.caption(f"接触前至记录结束 {motion['time'][-1]:g} s；覆盖碰撞、柔性连接和后续姿态运动。可直接跳到最大压缩、最大切向错位、最大偏航等峰值时刻。")
            st.iframe(cached_animation(motion, record, "collision", gain, history=history), height="content")
            st.markdown("**碰撞细节动画说明**")
            st.markdown("左侧为可拖动旋转的三维接触点特写，以目标点 Pₜ 为原点，三个轴分别为法向 N、第一切向 T₁、第二切向 T₂，单位均为毫米。蓝色半透明面表示目标侧参考界面，橙色面随机器人点 Pᵣ 的真实三维位移移动；粗紫线为本段完整三维相对轨迹，彩色点表示当前时刻。目标接触点随星体平移和转动，左图跟随该点且坐标轴随目标星旋转，所以目标点始终显示在原点。负法向间隙时，红色体积表示等效压入量，不代表真实外壳穿透或变形。参考面始终与局部切平面平行，大小仅为示意。三个轴独立定标，视觉比例不等于真实几何比例；坐标与读数仍为真实毫米值。若没有第二切向运动，T₂ 保持为零。右侧独立展示两星旋转，倍数仅作用于右侧姿态示意。刚性化后左侧相对位置保持固定，右侧星体仍可整体转动。扩展回放默认 1×，可切换 0.05× 慢放碰撞瞬间，或直接跳转到各峰值。")
        else:
            st.info("本工况没有记录接触事件，不生成碰撞特写；可在上方查看完整可用运动。")
    else:
        st.info("这条历史记录未保存位置与姿态，无法回放动画；复用输入重新仿真后可查看。")
    st.subheader("关键输出随时间变化")
    st.caption("下方展示完整的瞬时量曲线，均标注英文变量名。接触量显示到接触时程结束，姿态和角速度显示到仿真结束。峰值法向碰撞力、最大切向位移和最大偏航角仅保留结果数值，不再绘制曲线。")
    outputs = record.get("objective_outputs", {})
    st.dataframe(pd.DataFrame([{"关键输出": label, "英文变量名": key, "最终值": fmt(outputs.get(key)), "单位": unit}
                              for key, (label, unit) in KEY_OUTPUTS.items() if key != "captured"]),
                 hide_index=True, width="stretch")
    figures, notes = history_figures(data, record)
    for note in notes:
        st.info(note)
    columns = st.columns(2)
    for index, (title, figure) in enumerate(figures):
        columns[index % 2].plotly_chart(figure, width="stretch", key=f"{scope}_{record['id']}_{index}")


def render_batch(batch, records, current, scope):
    st.subheader("单变量多工况比较")
    st.caption(f"批次 {batch['id']} · 横轴：{batch['label']} · 其余输入保持一致 · 当前评分标准 {profile_id(current)}")
    lookup = {record["id"]: record for record in records}
    key_rows = [{batch["label"]: entry["value"], **lookup.get(entry.get("record_id"), {}).get("objective_outputs", {})}
                for entry in batch["entries"]]
    st.dataframe(pd.DataFrame(key_rows, columns=[batch["label"], *KEY_OUTPUTS]), hide_index=True, width="stretch")
    table = batch_table(batch, records, current)
    labels = {key: f"{title}（{unit}） · metrics['{key}']" for key, title, unit, *_ in METRICS}
    st.dataframe(table.rename(columns={"input_value": batch["label"], "score": "综合评分", **labels}), hide_index=True, width="stretch")
    st.plotly_chart(batch_figure(table, batch["label"]), width="stretch", key=f"batch_{scope}_{batch['id']}")
    st.caption("横轴按数值从小到大排列，折线仅连接已计算采样点。红色点表示未成功捕获；缺失/计算失败的点保留断线，未标定或不可行工况不赋综合分。")
    for entry in batch["entries"]:
        if entry["status"] == "failed":
            st.warning(f"{batch['label']} = {entry['value']:g}：{entry.get('error', '计算失败')}")
        elif entry["status"] == "pending":
            st.warning(f"{batch['label']} = {entry['value']:g}：尚未完成，可能是批次中途停止。")


def render_result(record, current, show_standard=True, show_visuals=True, scope="result"):
    if show_visuals:
        render_visuals(record, scope)
    st.subheader("仿真评分指标")
    st.markdown("**四个关键输出 · evaluate**")
    outputs = record.get("objective_outputs", {})
    st.dataframe(pd.DataFrame([{"输出": label, "代码字段": key, "结果": fmt(outputs.get(key)), "单位": unit}
                              for key, (label, unit) in KEY_OUTPUTS.items()]), hide_index=True, width="stretch")
    st.caption("严格沿用 bo_objective_example.evaluate：未捕获时法向力目标值为 1e6；切向位移采用原函数的投影量，偏航角采用欧拉 yaw。无接触等情况下未定义的量显示为缺失，Excel 留空。")
    st.markdown("**各项指标与综合评价**")
    outcome = evaluate(record, current)
    left, middle, right = st.columns(3)
    left.metric("捕获结果（captured）", "成功" if record["captured"] else "失败")
    middle.metric("评价状态（status）", outcome["status"])
    right.metric("综合评分 / 100（score）", "—" if outcome["score"] is None else f"{outcome['score']:.2f}")
    for reason in outcome["reasons"]:
        st.warning(reason)
    st.caption(f"工况：{record['id']} · 按当前标准 {profile_id(current)} 评价")
    st.caption(f"此记录的仿真内核：{record.get('simulation_version', '未记录版本（历史结果）；重新仿真将使用当前修复版')}")
    rows = []
    for key, label, unit, _, _ in METRICS:
        value = record["metrics"].get(key)
        text = f"{fmt(value)} {unit}" if value is not None else "缺失"
        if key in ("speed", "current") and outcome["values"].get(key) is not None:
            text += f"（额定限值的 {outcome['values'][key]:.3f}%）"
        if key == "compression" and value is not None and record["limits"].get(key):
            text += f"（行程的 {value / record['limits'][key] * 100:.2f}%）"
        rows.append({"关键输出": label, "代码变量": f"metrics['{key}']", "仿真结果": text,
                     "来源字段 / 计算方式": METRIC_SOURCES[key], "权重（%）": current["rules"][key]["weight"],
                     "单项得分": ("不计分" if current["rules"][key]["weight"] == 0 else
                                  fmt(outcome["subscores"][key]) if key in outcome["subscores"] else "未评分"),
                     "加权贡献": fmt(outcome["contributions"][key]) if key in outcome["contributions"] else "—"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    with st.expander("查看完整仿真汇总输出"):
        st.dataframe(pd.DataFrame([{"中文名称": SUMMARY_LABELS.get(key, "历史扩展字段"), "代码变量": key, "值": str(value)}
                                  for key, value in record.get("summary", {}).items()]),
                     hide_index=True, width="stretch")
    if record.get("inputs", {}).get("rigidization_mode") == "settled":
        st.info("此历史记录采用稳定条件判定。当前程序已恢复捕获后定时合并；复用输入重新仿真时使用当前规则。")
    current_ratio = outcome["values"].get("current")
    if current_ratio is not None and current_ratio >= 99.9:
        st.warning("峰值电流已接近额定限值，电流余量较小；峰值本身不能说明饱和持续时间。")
    if record.get("total_end_s") is not None and record.get("rigidization_s") is not None:
        duration = record["total_end_s"] - record["rigidization_s"]
        st.caption(f"本工况总时长 {record['total_end_s']:g} s，刚性化后观察 {duration:g} s。末端指标只反映这个观察窗口，不代表长期收敛。")
    if show_standard:
        render_standard(current)


def restore_inputs(record):
    st.session_state.input_draft = {key: record["inputs"][key] for key in INPUTS}
    st.session_state.advanced_draft = {key: record["inputs"].get(key, getattr(CollisionConfig(), key)) for key in ADVANCED_INPUTS}
    st.session_state.rigidization_mode = "scheduled"
    st.session_state.pop("model_parameter_table", None)
    st.session_state.pop("model_parameter_table_scheduled", None)
    st.session_state.pop("model_parameter_table_contact", None)
    for key in INPUTS:
        value = record["inputs"][key]
        if key.endswith("point_m"):
            for axis, component in zip("xyz", value):
                st.session_state[f"input_{key}_{axis}"] = float(component)
        else:
            st.session_state[f"input_{key}"] = float(value)
    st.session_state.page = "仿真与结果"
    st.session_state.pop("latest_result", None)
    st.session_state.pop("latest_batch", None)
    st.session_state.pop("latest_batch_records", None)
    st.session_state.pop("latest_sampling", None)
    st.session_state.pop("latest_sampling_records", None)
    st.session_state.run_mode = "单次仿真"
    st.session_state.sweep_draft = {"mode": "单次仿真"}
    st.session_state.restored = record["id"]


def input_panel():
    defaults = CollisionConfig()
    draft = st.session_state.get("input_draft", {})
    values = {}
    sweep_draft = st.session_state.get("sweep_draft", {})
    sweep_parameter, sweep_text = None, None
    with st.sidebar:
        st.subheader("输入参数")
        st.caption("八项输入均可编辑；括号内为 Python 代码变量名。接触点通过三个坐标分量设置。")
        st.session_state.setdefault("run_mode", sweep_draft.get("mode", "单次仿真"))
        if st.session_state.run_mode not in ("单次仿真", "单变量多工况"):
            st.session_state.run_mode = "单次仿真"
        mode = st.radio("运行模式", ["单次仿真", "单变量多工况"], key="run_mode")
        if mode == "单变量多工况":
            st.session_state.setdefault("sweep_parameter", sweep_draft.get("parameter", "relative_speed_mps"))
            if st.session_state.sweep_parameter not in SWEEP_OPTIONS:
                st.session_state.sweep_parameter = "relative_speed_mps"
            sweep_parameter = st.selectbox("选择批量变化的变量", list(SWEEP_OPTIONS),
                                           format_func=lambda key: f"{SWEEP_OPTIONS[key]}（{key}）", key="sweep_parameter")
        with st.form("simulation_inputs"):
            st.markdown("**四个关键输入 · evaluate(speed, angle, stiffness, damping)**")
            help_text = [
                "沿惯性 +x 方向的初始相对接近速度；接触点速度还受初始角速度和接触力臂影响。",
                "0° 对应目标星本体系 −x，法线在 x–y 平面内倾斜。",
                "沿用原模型：碰撞缓冲与捕获后的柔性附着使用同一刚度参数。",
                "沿用原模型：碰撞缓冲与捕获后的柔性附着使用同一阻尼参数。",
                "被捕获卫星的质量，默认转动惯量随质量同比缩放。",
                "主动捕获卫星的质量，默认转动惯量随质量同比缩放。",
            ]
            bounds = [(0.000001, None, 0.01), (-89.999, 89.999, 1.0),
                      (0.0, None, 5.0), (0.0, None, 5.0),
                      (0.001, None, 1.0), (0.001, None, 1.0)]
            for (key, (alias, label)), help_text_value, (minimum, maximum, step) in zip(list(INPUTS.items())[:6], help_text, bounds):
                if key == "target_mass_kg":
                    st.markdown("**质量与接触位置**")
                widget_key = f"input_{key}"
                st.session_state.setdefault(widget_key, draft.get(key, getattr(defaults, key)))
                values[key] = st.number_input(f"{label}（{key}）", min_value=minimum, max_value=maximum, step=step,
                                              format="%.6g", key=widget_key, help=f"{alias}：{help_text_value}")
            for key in ("target_point_m", "robot_point_m"):
                st.markdown(f"**{INPUTS[key][1]}（{key}）**")
                st.caption("各自本体系中相对于质心的位置，可填负坐标。")
                components = []
                for col, axis, default in zip(st.columns(3), "xyz", draft.get(key, getattr(defaults, key))):
                    widget_key = f"input_{key}_{axis}"
                    st.session_state.setdefault(widget_key, float(default))
                    components.append(col.number_input(f"{axis} 分量（m）", step=0.01, format="%.4f", key=widget_key))
                values[key] = tuple(components)
            with st.expander("接触与捕获参数"):
                values["rigidization_mode"] = "scheduled"
                st.caption(f"已捕获工况在 {profile['contact_end_s']:g} s 定时合并为刚体；合并时刻在评分设置中调整。")
                advanced = st.session_state.get("advanced_draft", {})
                table = pd.DataFrame([{"参数": MODEL_INPUT_LABELS[key], "字段": key,
                                       "值": advanced.get(key, getattr(defaults, key))} for key in ADVANCED_INPUTS])
                edited = st.data_editor(table, hide_index=True, disabled=["参数", "字段"],
                                        key="model_parameter_table_contact", width="stretch")
                for row in edited.to_dict("records"):
                    values[row["字段"]] = None if pd.isna(row["值"]) else float(row["值"])
                st.caption("双击数值修改。接触区域半径留空时使用原局部无限平面；其余数值必须填写。捕获条件与定时合并是两件事，未捕获工况不进入合并刚体阶段。")
                st.caption("原有切向偏移阈值决定能否捕获；可选接触区域半径决定捕获前是否产生接触力，两者作用不同。")
            with st.expander("其余模型输入（完整参数）"):
                all_inputs = asdict(defaults)
                all_inputs.update(values, contact_end_s=profile["contact_end_s"], total_end_s=profile["total_end_s"])
                st.dataframe(pd.DataFrame([{"中文名称": MODEL_INPUT_LABELS[key], "代码变量": key, "值": str(value)} for key, value in all_inputs.items()
                                          if key not in KEY_INPUTS.values()]), hide_index=True, width="stretch")
            if mode == "单变量多工况":
                st.divider()
                if "." in sweep_parameter:
                    field, axis = sweep_parameter.split(".")
                    center = values[field]["xyz".index(axis)]
                else:
                    center = values[sweep_parameter]
                suggested = [center * 0.8, center, center * 1.2] if center else ([-5.0, 0.0, 5.0] if sweep_parameter == "angle_deg" else [0.0, 0.01, 0.02])
                saved_text = sweep_draft.get("texts", {}).get(sweep_parameter, ", ".join(f"{v:g}" for v in suggested))
                widget_key = f"sweep_text_{sweep_parameter}"
                st.session_state.setdefault(widget_key, saved_text)
                sweep_text = st.text_area("输入该变量的多组数值", key=widget_key, height=100,
                                          help="例如 0.05, 0.10, 0.15；每批 2～30 组，支持中英文逗号、空格、分号或换行。")
                st.caption("这些值替换上方对应的单值；其余输入固定。接触点需选择一个分量作为横轴。")
            st.caption(f"已捕获工况在 {profile['contact_end_s']:g} s 定时合并；总时长 {profile['total_end_s']:g} s。可在评分设置中修改时长。")
            run = st.form_submit_button("开始批量仿真" if mode == "单变量多工况" else "开始仿真", type="primary", width="stretch")
    st.session_state.input_draft = values
    st.session_state.advanced_draft = {key: values[key] for key in ADVANCED_INPUTS}
    sweep_draft["mode"] = mode
    if sweep_parameter:
        sweep_draft["parameter"] = sweep_parameter
        sweep_draft.setdefault("texts", {})[sweep_parameter] = sweep_text
    st.session_state.sweep_draft = sweep_draft
    return values, run, sweep_parameter, sweep_text


def settings_page():
    st.subheader("权重与评分设置")
    st.write("默认权重：法向力 30%、压缩 15%、错位 15%、姿态偏离 10%、末端角速度 10%、转速 5%、电流 10%、捕获耗时 5%。切向力默认 0%，也可自行赋权。")
    st.caption("双击表格单元格修改；留空的边界表示待标定，留空的允许上限表示未设置。仅保存后生效。")
    rows = [{"指标": label, "评分单位": score_unit, "权重（%）": profile["rules"][key]["weight"],
             "满分目标 a": profile["rules"][key]["a"], "零分边界 b": profile["rules"][key]["b"],
             "额外允许上限": profile["rules"][key]["limit"]} for key, label, _, score_unit, _ in METRICS]
    frame = pd.DataFrame(rows)
    for column in ("权重（%）", "满分目标 a", "零分边界 b", "额外允许上限"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype(float)
    with st.form("scoring_form"):
        edited = st.data_editor(frame, hide_index=True, width="stretch", disabled=["指标", "评分单位"],
                                key=f"editor_{profile_id(profile)}",
                                column_config={
                                    "权重（%）": st.column_config.NumberColumn(min_value=0.0, max_value=100.0, step=1.0, required=True),
                                    "满分目标 a": st.column_config.NumberColumn(min_value=0.0),
                                    "零分边界 b": st.column_config.NumberColumn(min_value=0.0),
                                    "额外允许上限": st.column_config.NumberColumn(min_value=0.0),
                                })
        st.caption("飞轮两项的 a、b、额外允许上限均按百分数填写，例如 80 表示额定限值的 80%；不填写 rpm 或 A。允许上限独立于评分边界。")
        left, right = st.columns(2)
        contact_end = left.number_input("统一刚体合并时刻（s）", min_value=0.001, value=float(profile["contact_end_s"]), key="profile_contact")
        total_end = right.number_input("统一仿真总时长（s）", min_value=0.002, value=float(profile["total_end_s"]), key="profile_total")
        st.caption("这两个时长用于今后的仿真，也用于历史比较的可比性检查；不会改写历史数据。请按任务需要选择足够长的控制观察窗口。")
        save = st.form_submit_button("保存并应用评分标准", type="primary")
    if save:
        candidate = {"contact_end_s": contact_end, "total_end_s": total_end, "rules": {}}
        for index, (key, *_) in enumerate(METRICS):
            row = edited.iloc[index]
            candidate["rules"][key] = {field: number(row[column]) for field, column in (
                ("weight", "权重（%）"), ("a", "满分目标 a"), ("b", "零分边界 b"), ("limit", "额外允许上限"))}
        errors = validate_profile(candidate)
        if errors:
            for error in errors:
                st.error(error)
        else:
            try:
                write_json(SETTINGS, candidate)
            except OSError as error:
                st.error(f"设置保存失败：{error}")
            else:
                st.session_state.profile = candidate
                st.session_state.settings_saved = True
                st.rerun()
    if st.session_state.pop("settings_saved", False):
        st.success("评分标准已保存。当前结果和历史比较均按新标准重新评价，无需重新仿真。")
    st.caption(f"已应用权重合计：{sum(r['weight'] for r in profile['rules'].values()):g}%")
    render_standard(profile)


@st.cache_data(show_spinner=False)
def cached_history(root, fingerprint):
    return load_history(Path(root))


def history_page():
    st.subheader("历史结果")
    st.caption("新仿真自动保存到 results。可读取已有 CSV 工况；比较统一采用当前评分标准，历史原始数据和当时评分快照保持不变。")
    files = sorted(path for path in RESULTS.rglob("*") if path.suffix in (".csv", ".json", ".npz"))
    fingerprint = tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in files)
    records, errors = cached_history(str(RESULTS), fingerprint)
    for error in errors:
        st.warning(error)
    batches, batch_errors = load_batches(RESULTS)
    for error in batch_errors:
        st.warning(error)
    if batches:
        with st.expander("查看历史批次的单变量折线图"):
            selected_batch = st.selectbox("选择批次", range(len(batches)),
                                           format_func=lambda index: f"{batches[index]['id']} · {batches[index]['label']}")
            render_batch(batches[selected_batch], records, profile, "history")
    if not records:
        st.info("尚无可读取的仿真记录。运行一次仿真后会自动出现在这里。")
        return
    mapping = {r["id"]: r for r in records}
    chosen = st.multiselect("选择要比较的历史工况", list(mapping), default=list(mapping)[:5])
    if chosen:
        comparison = []
        for run_id in chosen:
            record = mapping[run_id]
            score = evaluate(record, profile)
            row = {"工况": run_id, **record.get("objective_outputs", {}), "捕获": "成功" if record["captured"] else "失败",
                   "评价状态": score["status"], "当前综合分": score["score"]}
            row.update({f"{label}（{unit}） · metrics['{key}']": record["metrics"].get(key) for key, label, unit, _, _ in METRICS})
            comparison.append(row)
        table = pd.DataFrame(comparison).sort_values("当前综合分", ascending=False, na_position="last")
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption("仅有有效综合分的工况按分数降序排列；空分不作为零分，不参与排名。")
    selected = st.selectbox("查看单次结果", list(mapping))
    record = mapping[selected]
    with st.expander("查看本次八项输入 / 复用参数"):
        st.dataframe(pd.DataFrame([{"输入": label, "代码变量": key, "值": str(record["inputs"].get(key, "缺失"))}
                                   for key, (_, label) in INPUTS.items()]), hide_index=True, width="stretch")
        can_restore = all(number(record["inputs"].get(k)) is not None for k in list(INPUTS)[:6])
        for k in ("target_point_m", "robot_point_m"):
            point = record["inputs"].get(k)
            can_restore = can_restore and isinstance(point, (list, tuple)) and len(point) == 3 and all(number(v) is not None for v in point)
        if can_restore:
            data = record["inputs"]
            can_restore = (data["relative_speed_mps"] >= 0.000001 and abs(data["angle_deg"]) <= 89.999
                           and min(data["device_stiffness_npm"], data["device_damping_nspm"]) >= 0
                           and min(data["target_mass_kg"], data["robot_mass_kg"]) >= 0.001)
        st.button("将这八项输入载入仿真页", disabled=not can_restore, on_click=restore_inputs, args=(record,))
    render_result(record, profile)
    if "saved_profile" in record:
        with st.expander("查看仿真保存时的评分标准与结果"):
            render_result(record, record["saved_profile"], show_visuals=False)
    else:
        st.caption("该旧记录没有保存当时的评分标准，仅按当前标准重新评价。")


if page == "评分设置":
    settings_page()
elif page == "历史结果":
    history_page()
else:
    values, run, sweep_parameter, sweep_text = input_panel()
    if "restored" in st.session_state:
        st.info(f"已载入 {st.session_state.pop('restored')} 的八项输入；点击开始仿真后才会重新计算。")
    if run:
        st.session_state.pop("latest_result", None)
        st.session_state.pop("latest_batch", None)
        st.session_state.pop("latest_batch_records", None)
        st.session_state.pop("latest_sampling", None)
        st.session_state.pop("latest_sampling_records", None)
        config = CollisionConfig(**values, contact_end_s=profile["contact_end_s"], total_end_s=profile["total_end_s"])
        with st.spinner("正在仿真并保存结果，请稍候……"):
            try:
                if any(values[key] is None for key in ADVANCED_INPUTS if key != "contact_radius_m"):
                    raise ValueError("除接触区域半径外，接触与捕获参数必须填写数值。")
                config.validate()
                if sweep_parameter:
                    sweep_values = parse_values(sweep_text)
                    configurations(config, sweep_parameter, sweep_values)
                    progress = st.progress(0, text="准备批量计算……")
                    def update_progress(done, total, value):
                        progress.progress(done / total, text=f"已完成 {done}/{total} 组 · {SWEEP_OPTIONS[sweep_parameter]} = {value:g}")
                    batch, records = run_batch(config, sweep_parameter, sweep_values, RESULTS, profile, run_case, update_progress)
                    st.session_state.latest_batch = batch
                    st.session_state.latest_batch_records = records
                else:
                    result = run_case(config)
                    st.session_state.latest_result = save_run(result, RESULTS, profile)
            except Exception as error:
                st.error(f"仿真或保存失败，本次未生成有效评价：{error}")
    if "latest_batch" in st.session_state:
        st.caption("下方为上一次批量仿真的结果；修改输入后请重新运行。")
        batch = st.session_state.latest_batch
        records = st.session_state.latest_batch_records
        render_batch(batch, records, profile, "latest")
        if records:
            selected_case = st.selectbox("选择工况查看动画和时程", range(len(records)),
                                          format_func=lambda i: f"{batch['label']} = {records[i]['sweep']['value']:g}",
                                          key=f"selected_{batch['id']}")
            render_result(records[selected_case], profile, scope="batch_case")
    elif "latest_result" in st.session_state:
        st.caption("下方为上一次点击“开始仿真”所得结果；修改输入后请再次运行。")
        render_result(st.session_state.latest_result, profile)
    else:
        st.info("在左侧编辑八项输入并开始仿真，或进入“历史结果”查看已有工况、结果图和动画。")
