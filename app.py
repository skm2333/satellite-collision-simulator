"""Streamlit front end for the independent v3.5 reference solution."""

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from experiments import workbench
from case_inputs import BASELINE, GROUPS, PRESETS, LABEL, options, axes, numbers, build_config
from results import (
    Case,
    EVENTS,
    STATUS,
    case_archive,
    summary,
    history_chart,
    phase_summary,
    replay_figure,
)
from satellite_collision.reference import run_reference
from satellite_collision.reference_config import MODEL_REVISION

st.set_page_config(page_title="卫星碰撞与连接 · v3.5", layout="wide")
st.title("卫星碰撞与连接")
st.caption(f"Python 数值参考解　/　v3.5 · {MODEL_REVISION}　/　SI 单位　/　默认中心正碰")


def reset():
    generation = st.session_state.get("generation", 0) + 1
    st.session_state.clear()
    st.session_state.generation = generation


prefix = str(st.session_state.get("generation", 0)) + "_"


with st.sidebar:
    st.header("运行设置")
    mode = st.radio(
        "运行方式",
        ["单工况", "单变量扫描", "多参数批量", "正式工况与扫描", "实验记录"],
        key=prefix + "mode",
    )
    formal = mode in ("正式工况与扫描", "实验记录")
    if formal:
        group, chosen, direct, degrees = "正式", None, False, False
        st.caption("正式方案按初始间隙和切向偏差布置，角速度采用 rad/s。")
    else:
        group = st.selectbox("预设组", list(PRESETS), key=prefix + "group")
        presets = PRESETS[group]
        chosen = (
            st.selectbox("初始工况", list(presets), key=prefix + group)
            if mode != "多参数批量"
            else None
        )
        direct = (
            st.radio("位置输入", ["直接输入两星质心", "按间隙与偏差布置"], key=prefix + "placement")
            == "直接输入两星质心"
        )
        degrees = st.toggle("角速度使用 °/s", key=prefix + "degrees")
    st.button("恢复默认参数", on_click=reset, width="stretch")
    st.caption("预设中的捕获门限和连接锚点待标定。固定装置完全接入后，两星仍可发生相对运动。")
    if mode == "多参数批量":
        st.caption("每行独立覆盖公共参数，空白项沿用公共值。捕获开关填 1 或 0。")


def adapt(values):
    o = values.copy()
    if not direct and "robot_position.y" in o:
        o["initial_offset.y"] = o.pop("robot_position.y") - o.get("target_contact.y", 0.0)
    return o


def angular(key):
    return degrees and key.split(".")[0] in ("target_omega", "robot_omega", "stable_spin_tol")


def display(o):
    return {k: np.rad2deg(v) if angular(k) else v for k, v in o.items()}


def si(o):
    return {k: float(np.deg2rad(v)) if angular(k) else v for k, v in o.items()}


opts = options(direct)
if degrees:
    opts = {k: v.replace("rad/s", "°/s") for k, v in opts.items()}
base = BASELINE.copy()
base.pop("target_normal")
base.update(yaw=0.0, elevation=0.0)
if not direct:
    base["robot_position"] = None
override = adapt(presets[chosen]) if chosen else {}
for k, val in override.items():
    field, _, axis = k.partition(".")
    if axis:
        vec = list(base[field])
        vec[axes(vec).index(axis)] = val
        base[field] = tuple(vec)
    else:
        base[field] = bool(val) if field == "enable_capture" else val


def parameters():
    values = {}
    col = st.columns(2)
    i = 0
    for k, val in base.items():
        if k in GROUPS:
            section = st.expander(GROUPS[k], expanded=k == "robot_position")
            if k == "start":
                section.caption("积分步长、CSV 采样和动画采样独立设置。")
            if k == "normal_exponent":
                section.caption("调整幂次将标记自定义模型。分量容差按式（2-1）填 31 个正数或留空。")
            col = section.columns(2)
            i = 0
        if k in ("yaw", "elevation"):
            continue
        if k == "guide_axis":
            for j, key in enumerate(("yaw", "elevation")):
                values[key] = col[j].number_input(opts[key], value=float(base[key]), format="%.10g")
        if val is None or direct and k in ("initial_gap", "initial_offset"):
            values[k] = val
            continue
        label = LABEL[k].replace("rad/s", "°/s") if degrees else LABEL[k]
        with col[i % 2]:
            if isinstance(val, tuple):
                if val:
                    label += " · " + ", ".join(axes(val))
                raw = np.rad2deg(val) if angular(k) else val
                values[k] = st.text_input(label, ", ".join(map(str, raw)))
            elif k == "method":
                values[k] = st.selectbox(label, ["BDF", "Radau"])
            elif k == "enable_capture":
                values[k] = st.checkbox(label, value=val)
            else:
                val = float(np.rad2deg(val) if angular(k) else val)
                values[k] = st.number_input(
                    label,
                    value=val,
                    format="%.15g",
                    step=10.0 ** (np.floor(np.log10(abs(val))) - 1) if val else 0.001,
                )
        i += 1
    return values


def convert_inputs(inputs):
    for k, v in inputs.items():
        if isinstance(v, str) and k != "method":
            a = numbers(v)
            inputs[k] = tuple(np.deg2rad(a)) if angular(k) else a
        elif angular(k):
            inputs[k] = float(np.deg2rad(v))
    return inputs


def run(inputs, rows):
    convert_inputs(inputs)
    if not rows:
        raise ValueError("请至少提供一个工况")
    bar = st.progress(0.0)
    for i, case in enumerate(rows):
        bar.progress(i / len(rows), text=f"{i+1}/{len(rows)}　{case.label}")
        try:
            case.result = run_reference(build_config(inputs, case.overrides))
        except (ValueError, ArithmeticError, RuntimeError, TypeError, IndexError) as exc:
            case.error = str(exc)
    bar.empty()
    st.session_state.last = (rows, inputs)
    st.session_state.result_revision = MODEL_REVISION
    st.session_state.pop("archive", None)


if formal:
    if mode == "正式工况与扫描":
        with st.expander("公共参数 · 各工况仅覆盖指定字段"):
            inputs = parameters()
        try:
            workbench.editor(convert_inputs(inputs))
        except (ValueError, IndexError) as exc:
            st.error(str(exc))
    if not workbench.history():
        st.stop()
else:
    with st.expander("工况设置", expanded="last" not in st.session_state):
        if mode == "单变量扫描":
            key = st.selectbox(
                "扫描变量",
                list(opts),
                index=list(opts).index("yaw"),
                format_func=opts.get,
                key=prefix + group + str(direct) + mode,
            )
            raw = st.text_input("取值（逗号或空格分隔）", "0, 5, 10", key=prefix + "scan")
        if mode == "多参数批量":
            data = [{"工况": name, **display(adapt(o))} for name, o in presets.items()]
            defaults = list(dict.fromkeys(k for r in data for k in r if k != "工况"))
            fields = st.multiselect(
                "逐行修改的参数",
                list(opts),
                default=defaults,
                format_func=opts.get,
                key=prefix + group + str(direct) + mode,
            )
            table = pd.DataFrame(data).reindex(columns=["工况"] + fields)
            for k in fields:
                table[k] = table[k].astype(float)
            table = st.data_editor(
                table,
                hide_index=True,
                key=prefix + group + str(fields) + str(degrees),
                num_rows="dynamic",
                width="stretch",
                column_config={
                    k: st.column_config.NumberColumn(opts[k], format="%.10g") for k in fields
                },
            )
        with st.form(prefix + "settings"):
            st.caption(
                "向量按分量输入，惯量顺序 xx, yy, zz, xy, xz, yz。姿态四元数标量在前。法线零角指向 −X。"
            )
            inputs = parameters()
            submitted = st.form_submit_button("开始仿真", type="primary")
        if submitted:
            try:
                if mode == "单工况":
                    rows = [Case(chosen, {})]
                elif mode == "单变量扫描":
                    vals = numbers(raw)
                    if len(set(vals)) != len(vals) or len(vals) < 2:
                        raise ValueError("至少两个不同取值")
                    rows = [Case(f"{opts[key]} = {v:g}", si({key: v})) for v in vals]
                else:
                    rows = []
                    for i, row in enumerate(table.to_dict("records")):
                        name = row.pop("工况")
                        rows.append(
                            Case(
                                str(name) if pd.notna(name) and name else f"工况 {i+1}",
                                si({k: v for k, v in row.items() if pd.notna(v)}),
                            )
                        )
                run(inputs, rows)
            except ValueError as exc:
                st.error(str(exc))

if "last" not in st.session_state:
    st.stop()
cases, common = st.session_state.last
if st.session_state.get("result_revision") != MODEL_REVISION:
    st.info("上次结果来自其他模型修订，请重新运行工况。")
    st.stop()
st.subheader("已载入时程" if formal else "最近一次仿真")
st.dataframe(summary(cases), hide_index=True, width="stretch")
if st.button("生成完整 ZIP"):
    st.session_state.archive = case_archive(cases, common)
if "archive" in st.session_state:
    st.download_button(
        "下载配置、事件和时程", st.session_state.archive, "v35.zip", "application/zip"
    )
if mode == "单变量扫描":
    workbench.charts(summary(cases), list(cases[0].overrides))
good = [case for case in cases if case.result]
if not good:
    st.stop()
if any(case.result.config.custom for case in good):
    st.warning("包含自定义模型，幂次与 v3.5 报告不同。")
idx = st.selectbox("查看工况", range(len(good)), format_func=lambda i: f"{i+1} · {good[i].label}")
r = good[idx].result
h = r.history
for col, (label, value) in zip(
    st.columns(4),
    [
        ("终止时刻状态", STATUS[r.status]),
        ("峰值串联力", f"{h.contact_force_n.max():.5g} N"),
        ("最大压入", f"{1000*h.penetration_m.max():.4g} mm"),
        ("最大行程", f"{1000*h.stroke_m.max():.4g} mm"),
    ],
):
    col.metric(label, value)
stability = r.stability
stable_label = "已达标" if stability.stable else "未达标"
if r.status != "connected":
    stable_label = "未进入连接保持阶段"
st.write(
    f"**稳定连接**　{stable_label}　　"
    f"稳定时刻　{f'{stability.stable_time_s:.6f} s' if stability.stable else '—'}　　"
    f"末段连续达标　{stability.final_duration_s:.6f} s / 要求 {r.config.stable_duration:g} s"
)
views = [
    "接触与摩擦",
    "两级缓冲",
    "捕获与连接",
    "相对运动",
    "能量与守恒",
    "事件与诊断",
    "三维回放",
    "工况对比",
]
view = st.radio("分析视图", views, horizontal=True)


def plot(unit, **lines):
    st.plotly_chart(history_chart(r, list(lines.items()), unit), width="stretch")


if view == views[0]:
    plot(
        "N",
        normal_force_n="法向力",
        tangent_force_n="摩擦力",
        contact_force_n="串联合力",
        total_force_n="总合力",
    )
    plot("m", penetration_m="压入", extension_m="拉伸", gap_m="间隙")
    plot("m/s", slip_mps="滑移", tangent_speed_mps="切向速率", normal_speed_mps="法向速度")
elif view == views[1]:
    plot("m", pad_m="缓冲垫 q", stroke_m="机构 s")
    plot("m/s", pad_rate_mps="垫速率", stroke_rate_mps="机构速率")
    plot("N", axial_n="共同载荷 Q", pad_reaction_n="垫约束", stroke_reaction_n="机构约束")
elif view == views[2]:
    c = r.config
    st.caption("固定装置完全接入后，四项指标须同时达标并持续至仿真结束。稳定时刻取末段连续达标的起点。")
    if r.status == "connected":
        last = h.iloc[-1]
        checks = [
            ("法向偏差绝对值", abs(last.normal_error_m), c.stable_normal_tol, 1000, "mm"),
            ("切向偏差", last.tangent_error_m, c.stable_tangent_tol, 1000, "mm"),
            ("连接变形速率", last.error_rate_mps, c.stable_speed_tol, 1000, "mm/s"),
            ("相对角速率", last.relative_spin_radps, c.stable_spin_tol, 180 / np.pi, "°/s"),
        ]
        st.dataframe(pd.DataFrame([
            {"指标": label, "终值": f"{value * scale:.6g}", "上限": f"{limit * scale:.6g}",
             "单位": unit, "终点达标": "是" if value <= limit else "否"}
            for label, value, limit, scale, unit in checks
        ]), hide_index=True, width="stretch")
    plot("权重", B="回程 B", connection_weight="接入 λ", friction_weight="摩擦 w")
    plot("m/s", error_rate_mps="锚点位置误差变化率")
    plot("N", connection_force_n="连接力", contact_force_n="串联力")
    if c.enable_capture:
        st.caption(
            f"界面法向速度由负转正时，间隙 ≤ 0 且切向速率 < {c.capture_tangent_speed:g} m/s 即捕获。"
        )
    else:
        st.caption("此工况已关闭捕获。")
    fig = go.Figure()
    fig.add_scatter(x=h.time_s, y=h.normal_speed_mps, name="界面法向速度")
    fig.add_scatter(x=h.time_s, y=h.tangent_speed_mps, name="界面切向速率")
    fig.add_hline(y=0)
    fig.add_hline(y=c.capture_tangent_speed, line_dash="dash", annotation_text="切向门限")
    crossings = [e.time for e in r.events if e.name == "normal_zero"]
    for time in crossings:
        fig.add_vline(x=time, line_dash="dot")
    fig.update_layout(xaxis_title="时间 [s]", yaxis_title="速度 [m/s]", hovermode="x unified")
    st.plotly_chart(fig)
    if crossings:
        checks = h.loc[
            h.time_s.isin(crossings),
            ["time_s", "gap_m", "normal_speed_mps", "tangent_speed_mps", "bonded"],
        ].copy()
        checks.columns = ["时刻 s", "间隙 m", "法向速度 m/s", "切向速率 m/s", "已捕获"]
        st.dataframe(checks, hide_index=True)
    elif c.enable_capture:
        st.info("观测期内没有检测到接触期间的负向正过零。")
elif view == views[3]:
    plot("m", **{"relative_position_m_" + a: a for a in "xyz"})
    plot("rad", relative_angle_rad="相对初态的姿态变化")
    plot("rad/s", relative_spin_radps="相对角速率")
    plot("N·m", robot_moment_nm="机器人力矩", target_moment_nm="目标星力矩")
    plot("m", normal_error_m="锚点法向误差", tangent_error_m="锚点切向误差")
elif view == views[4]:
    plot(
        "J",
        mechanical_energy_j="机械能",
        dissipated_energy_j="累计耗散",
        switch_integral_j="接入储能变化",
    )
    plot(
        "J",
        surface_j="表面",
        pad_j="垫",
        buffer_j="机构",
        tangent_j="切向",
        attachment_j="固定装置",
        kinetic_j="动能",
    )
    plot(
        "W",
        surface_power_w="表面",
        pad_power_w="垫",
        buffer_power_w="机构",
        attachment_power_w="固定装置",
        switch_power_w="权重变化",
    )
    plot("W", tangent_power_w="切向阻尼", slip_power_w="滑移", decay_power_w="衰减")
    plot("J", energy_balance_j="能量残差")
    plot("kg·m/s", linear_balance_kgmps="动量残差")
    plot("N·m·s", angular_balance_nms="角动量残差")
elif view == views[5]:
    st.dataframe(
        [{"事件": EVENTS.get(e.name, e.name), "时刻 s": e.time} for e in r.events], hide_index=True
    )
    st.dataframe(phase_summary(h), hide_index=True)
    plot("m/s", root_residual_mps="式（2-34）残差")
    st.caption(f"未通过唯一性充分条件的积分点数 {(~h.certified).sum()}")
    st.dataframe(h, hide_index=True)
elif view == views[6]:
    st.caption(
        "左图为惯性系，红线表示合力方向。右图沿导轨观察，黄色垫不可逆压缩后变红。外形和厚度为示意，事件附近加密取帧。"
    )
    st.iframe(replay_figure(r).to_html(include_plotlyjs=True, auto_play=False), height=610)
else:
    key = st.selectbox(
        "叠加时程",
        list(h.select_dtypes(include="number").columns),
        index=list(h.select_dtypes(include="number").columns).index("contact_force_n"),
    )
    fig = go.Figure()
    for case in good:
        fig.add_scatter(
            x=case.result.history.time_s, y=case.result.history[key], name=case.label, mode="lines"
        )
    fig.update_layout(xaxis_title="时间 s", yaxis_title=key)
    st.plotly_chart(fig)
