"""Streamlit entry point for the v3 satellite collision simulator."""

from math import floor, isfinite, log10

import numpy as np
import pandas as pd
import streamlit as st

from case_inputs import BASELINE, active_groups, build_config, component_names, field_label
from case_inputs import numeric_values, parameter_options
from results import Case, EVENTS, STATUS, case_archive, first_event, history_chart, replay_figure, summary
from satellite_collision.reference import run_reference
from satellite_collision.reference_config import MODEL_REVISION


OPTIONS = parameter_options()


def reset_inputs():
    for key in list(st.session_state):
        if key.startswith("input_"):
            del st.session_state[key]


def case_table(fields):
    rows = pd.DataFrame({
        "工况名称": ["工况 1", "工况 2"],
        **{field: [np.nan, np.nan] for field in fields},
    })
    return st.data_editor(
        rows, key="input_cases_" + "_".join(fields), hide_index=True, num_rows="dynamic",
        width="stretch",
        column_config={
            field: st.column_config.NumberColumn(OPTIONS[field]) for field in fields
        },
    )


def parameter_form(groups):
    common = {}
    for group, fields in groups.items():
        with st.expander(group, expanded=group in ("初始位置与运动", "缓冲与止挡")):
            columns = st.columns(2)
            for index, (field, label, unit) in enumerate(fields):
                with columns[index % len(columns)]:
                    value = BASELINE[field]
                    key = f"input_{field}"
                    label = field_label(label, unit)
                    if isinstance(value, tuple):
                        common[field] = st.text_input(
                            label, ", ".join(map(str, value)), key=key,
                            help=f"依次填入 {', '.join(component_names(value))}，用逗号或空格分隔。",
                        )
                    elif field == "method":
                        common[field] = st.selectbox(label, ("BDF", "Radau"), key=key)
                    else:
                        step = min(1.0, 10.0 ** (floor(log10(abs(value))) - 1)) if value else 0.01
                        common[field] = st.number_input(
                            label, value=float(value), step=step, format="%.10g", key=key,
                        )
    return common


def parse_common(inputs, groups):
    common = {}
    for fields in groups.values():
        for field, label, _ in fields:
            value = inputs[field]
            default = BASELINE[field]
            if isinstance(default, tuple):
                try:
                    value = tuple(numeric_values(value))
                except ValueError as error:
                    raise ValueError(f"{label}需要填写 {len(default)} 个数值。") from error
                if len(value) != len(default):
                    raise ValueError(f"{label}需要填写 {len(default)} 个数值。")
            elif field != "method" and (value is None or not isfinite(value)):
                raise ValueError(f"请填写{label}。")
            common[field] = value
    return common


def cases_from_input(mode, scan_field, scan_text, table):
    if mode == "单工况":
        return [Case("单工况", {})]
    if mode == "单变量扫描":
        values = numeric_values(scan_text)
        if len(set(values)) < 2 or len(set(values)) != len(values):
            raise ValueError("扫描需要至少两个互不重复的取值。")
        return [Case(f"{OPTIONS[scan_field]} = {value:g}", {scan_field: value}) for value in values]
    cases = []
    for index, row in enumerate(table.to_dict("records"), start=1):
        name = row.pop("工况名称")
        name = str(name).strip() if pd.notna(name) else ""
        overrides = {field: float(value) for field, value in row.items() if pd.notna(value)}
        if name or overrides:
            cases.append(Case(name or f"工况 {index}", overrides))
    if len(cases) < 2:
        raise ValueError("批量仿真需要至少两行工况。")
    return cases


def run_cases(common, cases):
    progress = st.progress(0.0)
    for index, case in enumerate(cases):
        progress.progress(index / len(cases), text=f"正在计算 {index + 1}/{len(cases)} · {case.label}")
        try:
            case.result = run_reference(build_config(common, case.overrides))
        except (ValueError, RuntimeError, FloatingPointError) as error:
            case.error = str(error)
    progress.empty()
    st.session_state["last_run"] = (cases, case_archive(cases, common))


def show_results(cases, archive):
    st.subheader("本次运行汇总")
    table = summary(cases).rename(columns=OPTIONS)
    st.dataframe(table, hide_index=True, width="stretch")
    st.download_button("下载本次仿真 ZIP", archive, "v3_simulation.zip", "application/zip")
    successful = [case for case in cases if case.result is not None]
    if not successful:
        st.error("没有可查看的仿真结果。请根据表中的错误调整输入。")
        return
    if len(successful) < len(cases):
        st.warning("部分工况计算失败，可在表中查看原因。")
    selected = st.selectbox(
        "查看工况", range(len(successful)),
        format_func=lambda index: f"{index + 1}. {successful[index].label}",
    )
    result = successful[selected].result
    st.subheader(STATUS[result.status])
    metrics = st.columns(4)
    for column, label, key in zip(
        metrics, ("首次接触", "捕获", "交接完成", "首次稳定"),
        ("contact_start", "capture", "handoff_complete", "stable"),
    ):
        time = first_event(result, key)
        column.metric(label, f"{time:.4f} s" if time is not None else "未发生")

    loads, connection, energy, replay, events = st.tabs(
        ("接触与缓冲", "连接保持", "守恒诊断", "三维回放", "事件记录"),
    )
    with loads:
        st.plotly_chart(history_chart(result, (
            ("normal_force_n", "法向力"), ("tangent_force_magnitude_n", "切向力"),
            ("contact_force_n", "接触合力"),
            ("stop_force_n", "最大行程端反力"), ("lower_stop_force_n", "零行程端反力"),
        ), "力 [N]"))
        st.plotly_chart(history_chart(result, (
            ("penetration_m", "界面压入"), ("stroke_m", "缓冲行程"),
            ("tangent_offset_m", "切向偏差"),
        ), "位移 [mm]", 1000))
    with connection:
        columns = st.columns(2)
        with columns[0]:
            st.plotly_chart(history_chart(result, (("connection_force_n", "连接合力"),), "力 [N]"))
            st.plotly_chart(history_chart(result, (("position_error_m", "相对位置误差"),), "误差 [mm]", 1000))
            st.plotly_chart(history_chart(result, (("position_error_rate_mps", "位置误差变化率"),), "变化率 [mm/s]", 1000))
        with columns[1]:
            st.plotly_chart(history_chart(result, (("connection_moment_nm", "连接力矩"),), "力矩 [N·m]"))
            st.plotly_chart(history_chart(result, (("angle_error_rad", "相对姿态误差"),), "误差 [°]", 180 / np.pi))
            st.plotly_chart(history_chart(result, (("relative_spin_radps", "相对角速度"),), "角速度 [°/s]", 180 / np.pi))
    with energy:
        if result.handoff_energy_j is not None:
            st.metric("交接能量差", f"{result.handoff_energy_j:.6g} J")
        if result.history.in_handoff.any():
            st.caption("按式（2-75）在载荷交接区间外核对能量残差。交接完成后扣除式（2-76）的交接能量差。")
        st.plotly_chart(history_chart(result, (
            ("mechanical_energy_j", "机械能"), ("dissipated_energy_j", "累计耗散"),
            ("energy_balance_j", "能量残差"),
        ), "能量 [J]"))
        st.plotly_chart(history_chart(result, (
            ("normal_dissipation_w", "法向阻尼"), ("tangent_damping_dissipation_w", "切向阻尼"),
            ("slip_dissipation_w", "库仑滑移"), ("buffer_dissipation_w", "缓冲阻尼"),
            ("tangent_decay_dissipation_w", "切向变形衰减"), ("weighted_connection_dissipation_w", "加权连接阻尼"),
        ), "耗散功率 [W]"))
        st.plotly_chart(history_chart(result, (("angular_balance_nms", "总角动量残差"),), "残差 [N·m·s]"))
    with replay:
        st.caption("左侧为惯性系中的两星运动（蓝色目标星、橙色机器人卫星）。右侧随机器人观察缓冲机构，虚线标示零行程。")
        # Embedding Plotly's HTML registers animation frames in the browser.
        animation = replay_figure(result).to_html(
            full_html=False, include_plotlyjs=True, auto_play=False,
            config={"responsive": True, "displaylogo": False, "modeBarButtonsToRemove": ["sendDataToCloud"]},
        )
        st.iframe(
            "<style>html,body{margin:0;overflow:hidden}.slider-labels{display:none}</style>" + animation,
            height=570,
        )
        st.caption("两幅画面共用一个仿真时刻，接触与交接阶段加密取帧。星体和机构采用示意外形，质心、姿态和行程来自求解结果。")
    with events:
        rows = [{"事件": EVENTS[event.name], "时刻 [s]": event.time} for event in result.events]
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        else:
            st.info("观察时段内未发生阶段事件。")


st.set_page_config(page_title="卫星碰撞附着仿真器 · v3", layout="wide")
st.title("卫星碰撞附着仿真器")
st.caption(f"动力学模型 v3 · {MODEL_REVISION} · 默认中心正碰 · SI 单位")

with st.sidebar:
    st.header("运行设置")
    mode = st.radio("运行方式", ("单工况", "单变量扫描", "多参数批量"), key="input_mode")
    position_mode = st.radio("初始位置设置", ("按间隙与偏差布置", "直接输入两星质心"), key="input_positions")
    groups = active_groups(position_mode == "直接输入两星质心")
    active_options = parameter_options(groups)
    scan_field = scan_text = None
    fields = []
    if mode == "单变量扫描":
        choices = list(active_options)
        scan_field = st.selectbox(
            "扫描参数", choices, index=choices.index("contact_yaw"),
            format_func=OPTIONS.get, key="input_scan_field",
        )
        scan_text = st.text_area("扫描取值", "0, 10, 20", key="input_scan_values")
    if mode == "多参数批量":
        fields = st.multiselect(
            "表格可变参数", list(active_options), default=["contact_yaw", "target_contact.y"],
            format_func=OPTIONS.get, key="input_fields",
        )
    st.button("恢复基准参数", on_click=reset_inputs)

settings, results_tab = st.tabs(("工况设置", "仿真结果"))
with settings:
    with st.form("run", border=False):
        if mode == "多参数批量":
            st.subheader("各工况的参数覆盖")
            st.caption("每行一个工况。参数留空时采用下方公共参数。")
            table = case_table(fields)
        else:
            table = None
        st.subheader("公共参数" if mode != "单工况" else "工况参数")
        common = parameter_form(groups)
        submitted = st.form_submit_button("开始仿真", type="primary")

    if submitted:
        try:
            cases = cases_from_input(mode, scan_field, scan_text, table)
            run_cases(parse_common(common, groups), cases)
        except ValueError as error:
            st.error(f"输入有误 · {error}")
        else:
            st.info("计算完成，可切换到「仿真结果」查看或下载。")

with results_tab:
    if "last_run" in st.session_state:
        show_results(*st.session_state["last_run"])
    else:
        st.info("运行工况后，此处显示结果。")
