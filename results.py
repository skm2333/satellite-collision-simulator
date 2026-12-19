"""Summaries, downloads and visualization for v3.5 simulation results."""

from dataclasses import asdict, dataclass
from io import BytesIO
import json
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from replay import replay_figure
from satellite_collision.reference import ReferenceResult
from satellite_collision.reference_config import MODEL_REVISION


import subprocess
from pathlib import Path

STATUS = {
    "not_captured": "未捕获",
    "engaging": "固定装置接入中",
    "insufficient": "连接保持 · 观测不足",
    "unstable": "末段未持续达标",
    "stable_safety_unverified": "末段达标 · 安全边界未验证",
}
EVENTS = dict(
    contact_start="开始接触",
    contact_end="分离",
    normal_zero="界面法向速度负向正过零",
    capture_rejected="过零时未满足捕获条件",
    capture="捕获",
    valve_complete="回程过渡完成",
    attachment_complete="固定装置完全接入",
    stable="持续达标",
    stability_lost="失去稳定",
    stroke_upper="机构压缩止挡",
    stroke_lower="机构零位",
    stroke_zero="机构越过零位",
    pad_upper="垫压缩上限",
    pad_lower="垫回弹至零",
    pad_locked="垫不可逆压缩",
    stroke_reverse="机构反向",
    pad_reverse="垫反向",
)


@dataclass
class Case:
    label: str
    overrides: dict
    result: ReferenceResult | None = None
    error: str = ""


def first_event(result, name):
    return next((event.time for event in result.events if event.name == name), None)


def measures(h):
    out = {
        "峰值压力 N": h.compression_n.max(),
        "峰值拉力 N": max(0.0, -h.normal_force_n.min()),
        "压入 mm": 1000 * h.penetration_m.max(),
        "垫压缩 mm": 1000 * h.pad_m.max(),
        "最大行程 mm": 1000 * h.stroke_m.max(),
        "最小行程 mm": 1000 * h.stroke_m.min(),
    }
    for k, label in [("contact", "串联"), ("connection", "固定"), ("total", "合")]:
        out[label + "力峰值 N"] = h[k + "_force_n"].max()
        impulse = h[[k + "_impulse_ns_" + a for a in "xyz"]]
        out[label + "冲量模 N·s"] = np.linalg.norm(impulse.iloc[-1] - impulse.iloc[0])
    return out


def summary(cases):
    rows = []
    for case in cases:
        row = {"工况": case.label, **case.overrides}
        rows.append(row)
        r = case.result
        if r is None:
            row.update(状态="计算失败", 错误=case.error)
            continue
        h = r.history
        tail = h[h.time_s >= r.config.end - r.config.window]
        row.update(状态=STATUS[r.status], 模型="自定义" if r.config.custom else "v3.5")
        row.update(
            {
                EVENTS[k] + " s": first_event(r, k)
                for k in ("contact_start", "capture", "attachment_complete", "stable")
            }
        )
        row.update(measures(h))
        row["最大线动量残差 kg·m/s"] = h.linear_balance_kgmps.max()
        row["最大角动量残差 N·m·s"] = h.angular_balance_nms.max()
        row["最大速率残差 m/s"] = h.root_residual_mps.abs().max()
        row["末段最大锚点误差 m"] = tail.loc[tail.bonded, "position_error_m"].max()
        row["最大能量残差 J"] = h.energy_balance_j.abs().max()
        row["末段最大相对角速度 rad/s"] = tail.relative_spin_radps.max()
    return pd.DataFrame(rows)


def phase_summary(h):
    rows = []
    for _, part in h.groupby(h.phase.ne(h.phase.shift()).cumsum()):
        stop = min(part.index[-1] + 1, len(h) - 1)
        rows.append(
            dict(
                phase=part.phase.iloc[0],
                start=part.time_s.iloc[0],
                end=h.time_s.iloc[stop],
                **measures(h.iloc[part.index[0] : stop + 1]),
            )
        )
    return pd.DataFrame(rows)


def revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).parent,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def case_archive(cases, common):
    stream = BytesIO()
    with ZipFile(stream, "w", ZIP_DEFLATED) as archive:
        archive.writestr("summary.csv", summary(cases).to_csv(index=False).encode("utf-8-sig"))
        archive.writestr("common_inputs.json", json.dumps(common, ensure_ascii=False, indent=2))
        for index, case in enumerate(cases, start=1):
            result = case.result
            folder = f"case_{index:02d}"
            manifest = {
                "model": "v3.5",
                "commit": revision(),
                "case_id": folder,
                "model_revision": MODEL_REVISION,
                "name": case.label,
                "overrides": case.overrides,
                "status": result.status if result else "error",
                "error": case.error,
            }
            if result:
                manifest.update(
                    config=asdict(result.config),
                    custom=result.config.custom,
                    frame="SI; position, velocity, force, moment in I; spins in body; anchor error in T; quaternion wxyz body to I",
                    normalized={
                        k: list(
                            np.asarray(getattr(result.config, k))
                            / np.linalg.norm(getattr(result.config, k))
                        )
                        for k in (
                            "guide_axis",
                            "target_normal",
                            "robot_quaternion",
                            "target_quaternion",
                        )
                    },
                )
                initial = result.history.iloc[0]
                manifest["initial_geometry"] = {
                    "robot_position_m": [initial[f"robot_position_m_{axis}"] for axis in "xyz"],
                    "target_position_m": [initial[f"target_position_m_{axis}"] for axis in "xyz"],
                    "gap_m": initial.gap_m,
                }
                archive.writestr(f"{folder}/history.csv", result.history.to_csv(index=False))
                archive.writestr(f"{folder}/uniform.csv", result.uniform().to_csv(index=False))
                archive.writestr(
                    f"{folder}/phases.csv",
                    phase_summary(result.history).to_csv(index=False).encode("utf-8-sig"),
                )
                events = pd.DataFrame(map(asdict, result.events), columns=["name", "time"])
                archive.writestr(f"{folder}/events.csv", events.to_csv(index=False))
            archive.writestr(f"{folder}/case.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    return stream.getvalue()


COLORS = ("#2478b5", "#c5542a", "#168e78", "#8b62bd", "#b07813", "#596579")


def history_chart(result, columns, y_label, scale=1.0):
    figure = go.Figure()
    for (key, label), color in zip(columns, COLORS):
        figure.add_scatter(
            x=result.history.time_s,
            y=result.history[key] * scale,
            name=label,
            mode="lines",
            line=dict(color=color, width=2),
        )
    for key in ("contact_start", "capture", "attachment_complete", "stable"):
        time = first_event(result, key)
        if time is not None:
            figure.add_vline(x=time, line_width=1, line_dash="dot", line_color="#7b8591")
    figure.update_layout(
        xaxis_title="时间 [s]",
        yaxis_title=y_label,
        hovermode="x unified",
        margin=dict(l=55, r=20, t=10, b=48),
        height=310,
        legend=dict(orientation="h", y=1.02, yanchor="bottom"),
    )
    return figure
