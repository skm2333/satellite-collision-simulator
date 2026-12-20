"""Streamlit formal experiments and disk-backed history."""

import json
from dataclasses import asdict
import time

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from case_inputs import numbers, options
from satellite_collision.dynamics import Model, R
from . import catalog as cat
from . import runner as jobs

LABELS = {**options(False), **cat.EXTRA}
# Experiment tables always use SI for raw vector components.
LABELS["target_contact.y"] = "目标面 Y · m"
LABELS["target_contact.z"] = "目标面 Z · m"
LABELS["robot_velocity.x"] = "接近速度 · m/s"
PURPOSE = {
    "A": "核对自由运动、事件、守恒和触限反力。",
    "B": "对比两支路载荷、姿态和能量。B6 从扫描结果中筛选已分离且未捕获的案例。",
    "C1": "分析碰撞条件对压力、力矩和捕获的影响。",
    "C2": "比较缓冲行程、触限与碰撞峰值。川大对照使用独立的刚度或阻尼背景。",
    "C3": "比较垫压缩、锁止和两级耗散。表内采用绝对系数。",
    "C4": "比较接入与回程过渡。自动收紧最大步长至较短过渡时长的 1/10。",
    "D1": "观察速度、偏航和偏心对捕获及滑移的共同影响。",
    "D2": "比较不同目标面位置的力矩和行程分布。",
    "D3": "分析扰动响应。D3b 单独留作独立检验，百分比相对各自名义参数。",
}


def axes_editor(name):
    axes = cat.dimensions(name)
    if name == "自定义组合":
        fields = st.multiselect(
            "组合变量", list(options(False)), [cat.K, cat.D], format_func=LABELS.get
        )
        axes = {k: {cat.K: [50, 100, 200], cat.D: [10, 20, 30]}.get(k, []) for k in fields}
    if not axes:
        return None
    result = {}
    for k, values in axes.items():
        left, right = st.columns([1, 3])
        key = name + k
        mode = left.selectbox(LABELS[k], ["自定义序列", "等间隔", "对数"], key=key)
        if mode == "自定义序列":
            raw = right.text_input(
                "取值 · 逗号或空格分隔", ", ".join(map(str, values)), key=key + "v"
            )
            result[k] = numbers(raw)
        else:
            lo, hi = (min(values), max(values)) if values else (1.0, 10.0)
            cols = right.columns(3)
            args = [
                c.number_input(label, value=float(v), format="%.10g", key=key + mode + label)
                for c, label, v in zip(
                    cols,
                    ["起点", "终点", "步长" if mode == "等间隔" else "点数"],
                    [lo, hi, (hi - lo) / 4 if mode == "等间隔" else 5],
                )
            ]
            result[k] = cat.sequence(mode, *args)
    return result


def editor(common):
    st.subheader("正式工况与扫描")
    name = st.selectbox("实验方案", cat.PLANS)
    if name.startswith(("C2", "C4", "D3a")):
        st.caption("基准Ⅱ · 默认偏心 0.5 m。逐行覆盖值优先于公共参数。")
    st.caption(PURPOSE.get(name[:2], PURPOSE.get(name[0], "自选单个或多个变量，按笛卡尔积生成。")))
    link = st.checkbox("目标锚点随参考中心移动", True)
    st.caption(
        "按间隙与切向偏差自动反算机器人质心。表内坐标、速率按 SI 输入，角度及百分比按列名。空白继承公共值。"
    )
    try:
        axes = axes_editor(name)
        rows = cat.plan(name, axes)
        data = pd.DataFrame([dict(工况=n, **p) for n, p in rows])
        for k in data.columns[1:]:
            data[k] = data[k].astype(float)
        st.caption(f"生成 {len(rows)} 行 · 可以增删或直接编辑后运行")
        table = st.data_editor(
            data,
            num_rows="dynamic",
            hide_index=True,
            width="stretch",
            key="grid" + name + str(axes) + str(st.session_state.get("generation", 0)),
            column_config={
                k: st.column_config.NumberColumn(LABELS[k], format="%.10g")
                for k in data.columns[1:]
            },
        )
        cases = []
        for i, row in enumerate(table.to_dict("records"), 1):
            title = row.pop("工况")
            p = {k: v for k, v in row.items() if pd.notna(v)}
            try:
                c = cat.configure(common, p, link, name.startswith("C4"))
            except (ValueError, IndexError, TypeError) as exc:
                raise ValueError(f"第 {i} 行参数无效 · {exc}") from exc
            cases.append((str(title) if pd.notna(title) else f"{name}-{i}", p, c))
        if not cases:
            st.info("请添加工况")
            return
        if any(c.custom for _, _, c in cases):
            st.warning("模型幂次已偏离 v3.5，记录为自定义模型。")
        with st.expander("核对实际初值与配置"):
            index = st.selectbox(
                "预览行", range(len(cases)), format_func=lambda i: f"{i+1} · {cases[i][0]}"
            )
            c = cases[index][2]
            m = Model(c)
            x = m.initial()
            st.write("机器人质心 m", x[R].tolist(), "初始间隙 m", float(m.geometry(x).gap))
            st.json(asdict(c), expanded=False)
        col, b = st.columns(2)
        workers = col.number_input("并行进程数", 1, 32, jobs.DEFAULT_WORKERS)
        full = (
            b.radio("保存模式", ["完整", "精简"], index=int(len(cases) > 10), horizontal=True)
            == "完整"
        )
        st.caption(
            "完整保存原始时程，精简仅存配置、事件和指标，可按需复跑。关闭网页后后台任务继续。"
        )
        if st.button(f"提交后台实验 · {len(cases)} 组", type="primary"):
            job = jobs.create(name, cases, min(workers, len(cases)), full)
            jobs.start(job)
            st.session_state["job_id"] = job.name
            st.success("已提交。请在下方查看进度。")
    except (ValueError, TypeError, OSError) as exc:
        st.error(str(exc))


def charts(df, keys):
    dims = [k for k in keys if k in df and df[k].nunique(dropna=False) > 1]
    metrics = [k for k in df.select_dtypes(include="number") if k not in keys and k != "序号"]
    if not dims or not metrics:
        return
    st.markdown("#### 参数响应")
    left, right = st.columns(2)
    x = left.selectbox("横坐标", dims, format_func=lambda k: LABELS.get(k, k))
    metric = right.selectbox(
        "评价指标",
        metrics,
        index=metrics.index("碰撞力矩峰值 N·m") if "碰撞力矩峰值 N·m" in metrics else 0,
    )
    others = [k for k in dims if k != x]
    y = st.selectbox(
        "纵向扫描轴",
        ["曲线", *others],
        index=int(bool(others)),
        format_func=lambda k: LABELS.get(k, k),
    )
    part = df.copy()
    for k in others:
        if k != y:
            part = part[
                part[k].fillna("公共值").astype(str)
                == st.selectbox(
                    "固定 " + LABELS.get(k, k), part[k].fillna("公共值").astype(str).unique()
                )
            ]
    if part.empty or part[metric].isna().all():
        st.info("这个切片没有该指标的有效数据。")
        return
    if y == "曲线":
        fig = px.line(part.sort_values(x), x=x, y=metric, markers=True, labels=LABELS)
    elif part.duplicated([x, y]).any():
        st.info("相同坐标存在多组结果，请调整切片或查看明细。")
        return
    else:
        fig = px.imshow(
            part.pivot(index=y, columns=x, values=metric),
            aspect="auto",
            labels=dict(x=LABELS[x], y=LABELS[y], color=metric),
            origin="lower",
        )
    st.plotly_chart(fig, width="stretch")
    st.download_button("下载交互图 HTML", fig.to_html(include_plotlyjs=True), "response.html")


@st.fragment(run_every=3)
def progress(job, plan):
    state = jobs.read(job / "state.json", dict(done={}, errors={}, elapsed=0, status="等待启动"))
    running = jobs.active(job)
    keys = [r["key"] for r in plan["rows"]]
    n = sum(k in state["done"] for k in keys)
    failed = sum(k in state["errors"] for k in keys)
    left = len(keys) - n - failed
    elapsed = state["elapsed"] + (
        max(0, time.time() - state.get("updated", time.time())) if running else 0
    )
    eta = f"{elapsed*left/(n+failed):.0f} s" if n + failed else "估算中"
    status = state["status"]
    marker = "watch_" + job.name
    if running:
        st.session_state[marker] = True
    elif st.session_state.pop(marker, False):
        st.rerun()
    if not running and status == "运行中":
        status = "任务中断，可继续"
    st.progress(
        (n + failed) / len(keys),
        text=f"{status} · 成功 {n} · 失败 {failed} · 剩余 {left} · 用时 {elapsed:.0f} s · 预计剩余 {eta}",
    )
    if running:
        if st.button("暂停分派"):
            jobs.publish(job / "control.json", "pause")
        if st.button("停止任务"):
            jobs.publish(job / "control.json", "stop")
        cmd = jobs.read(job / "control.json")
        if cmd != "run":
            st.info("已请求暂停或停止，将在当前工况结束后保存进度。")
        st.caption("暂停或停止均等待在算工况结束，保留已完成结果。")
    elif (left or failed) and st.button("继续未完成项并重试失败项"):
        try:
            jobs.start(job)
        except (OSError, ValueError) as exc:
            st.error(str(exc))


def history():
    dirs = sorted([p.parent for p in jobs.ROOT.glob("*/plan.json")], reverse=True)
    if not dirs:
        st.info("提交第一批实验后，可以在这里恢复进度、分析和导出结果。")
        return False
    st.subheader("实验记录")
    ids = [d.name for d in dirs]
    selected = st.selectbox(
        "按时间选择实验",
        ids,
        index=ids.index(st.session_state["job_id"]) if st.session_state.get("job_id") in ids else 0,
    )
    job = jobs.ROOT / selected
    plan = jobs.read(job / "plan.json")
    st.caption(
        f"{plan['name']} · {plan['revision']} · {plan['commit'][:8]} · {plan['workers']} 进程 · "
        + ("完整" if plan["full"] else "精简")
    )
    progress(job, plan)
    st.button("刷新结果")
    state = jobs.read(job / "state.json", dict(done={}, errors={}))
    st.download_button("下载实验配置", (job / "plan.json").read_bytes(), selected + ".json")
    if not state["done"] and not state["errors"]:
        return False
    df = jobs.report(job, plan, state)
    st.dataframe(df, hide_index=True, width="stretch")
    st.download_button(
        "下载指标 CSV", df.to_csv(index=False).encode("utf-8-sig"), selected + ".csv"
    )
    if not state["done"]:
        return False
    valid = df.dropna(subset=["捕获"])
    st.caption("统计范围为已算完的有效行，包含重复行及关闭捕获的对照。参考条件仅用于后处理。")
    slip = st.radio("切向参考量", ["捕获前切向运动 mm", "累计实际滑移 mm"], horizontal=True)
    a, b, c = st.columns(3)
    force = a.number_input("力矩参考上限 N·m", min_value=0.0, value=15.0)
    travel = b.number_input("行程利用率上限 %", min_value=0.0, value=95.0)
    motion = c.number_input("切向参考上限 mm", min_value=0.0, value=3.0)
    ok = (
        (valid["捕获"] == 1)
        & (valid["碰撞力矩峰值 N·m"] <= force)
        & (valid["行程利用率 %"] <= travel)
        & (valid[slip] <= motion)
    )
    st.write(
        f"有效 {len(valid)}/{len(df)} · 捕获率 {valid['捕获'].mean():.1%} · 参考指标满足率 {ok.mean():.1%}"
    )
    df["满足参考指标"] = ok.astype(int)
    st.download_button(
        "下载含判定的 CSV",
        df.assign(力矩上限=force, 行程百分比上限=travel, 切向参考量=slip, 切向运动上限mm=motion)
        .to_csv(index=False)
        .encode("utf-8-sig"),
        selected + "-screen.csv",
    )
    keys = list(dict.fromkeys(k for row in plan["rows"] for k in row["params"]))
    charts(df, keys)
    rows = plan["rows"]
    indices = [i for i, r in enumerate(rows) if r["key"] in state["done"]]
    if st.checkbox("仅列出 B6 候选 · 未捕获且已分离"):
        indices = [
            i
            for i in indices
            if df.loc[i, "接触结果"] == "已分离" and rows[i]["config"]["enable_capture"]
        ]
        if not indices:
            st.info("本批未发现 B6 候选。")
    cache = job.parent / "cache"
    records = {str(i + 1): jobs.read(cache / (rows[i]["key"] + ".json"))["events"] for i in indices}
    st.download_button(
        "下载事件 JSON", json.dumps(records, ensure_ascii=False), selected + "-events.json"
    )
    picks = st.multiselect(
        "查看或叠加时程", indices, format_func=lambda i: f"{i+1} · {rows[i]['label']}", key=selected
    )
    extra = []
    with st.expander("从其他实验加入对比"):
        other_ids = [d.name for d in dirs if d != job]
        other = st.selectbox("另一批实验", ["无", *other_ids])
        if other != "无":
            directory = jobs.ROOT / other
            other_plan = jobs.read(directory / "plan.json")
            done = jobs.read(directory / "state.json", {"done": {}})["done"]
            if other_plan["signature"] == plan["signature"]:
                avail = {i: r for i, r in enumerate(other_plan["rows"]) if r["key"] in done}
                selection = st.multiselect(
                    "增加工况",
                    list(avail),
                    format_func=lambda i: f"{i+1} · {avail[i]['label']}",
                    key="other" + other,
                )
                extra = [dict(avail[i], label=other + " · " + avail[i]["label"]) for i in selection]
            else:
                st.info("请选择计算版本一致的实验。")
    if picks and st.button("载入所选时程"):
        chosen = [rows[i] for i in picks] + extra
        if plan["signature"] != jobs.signature():
            st.warning("当前代码已变化，请在原版本加载时程。")
            return False
        if any(not (cache / (r["key"] + ".csv.gz")).exists() for r in chosen):
            job = jobs.create(
                "按需复跑",
                [(r["label"], r["params"], jobs.ReferenceConfig(**r["config"])) for r in chosen],
                plan["workers"],
                True,
            )
            jobs.start(job)
            st.session_state.job_id = job.name
            st.rerun()
        st.session_state.last = ([jobs.restore(job, r) for r in chosen], {"experiment": selected})
        st.session_state.result_revision = jobs.MODEL_REVISION
        st.session_state.pop("archive", None)
    return st.session_state.get("last", ([], {}))[1].get("experiment") == selected
