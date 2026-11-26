"""Summaries, downloads and visualization for v3 simulation results."""

from dataclasses import asdict, dataclass
from io import BytesIO
import json
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.spatial.transform import Rotation

from satellite_collision.reference import ReferenceResult
from satellite_collision.reference_config import MODEL_REVISION


STATUS = {
    "not_captured": "未捕获",
    "captured_not_stable": "已捕获，观察结束时尚未稳定",
    "stable_safety_unverified": "已稳定，安全边界未验证",
}

EVENTS = {
    "contact_start": "开始接触",
    "contact_end": "接触分离",
    "lower_limit": "到达零行程端",
    "lower_release": "离开零行程端",
    "upper_limit": "到达最大行程端",
    "upper_release": "离开最大行程端",
    "capture_gate_enter": "进入捕获门限",
    "capture_gate_exit": "离开捕获门限",
    "capture": "捕获",
    "handoff_complete": "交接完成",
    "stability_gate_enter": "进入稳定门限",
    "stability_gate_exit": "离开稳定门限",
    "stable": "达到稳定连接",
    "stability_lost": "失去稳定",
}


@dataclass
class Case:
    label: str
    overrides: dict
    result: ReferenceResult | None = None
    error: str = ""


def first_event(result, name):
    return next((event.time for event in result.events if event.name == name), None)


def summary(cases):
    rows = []
    for case in cases:
        row = {"工况": case.label, **case.overrides}
        if case.result is None:
            rows.append({**row, "状态": "计算失败", "错误": case.error})
            continue
        result = case.result
        history = result.history
        contact_phase = (history.phase == "C") | (history.in_handoff & history.connection_weight.eq(0))
        contact_depth = history.loc[contact_phase, "penetration_m"].max() if contact_phase.any() else 0.0
        impulse = history[[f"contact_impulse_ns_{axis}" for axis in "xyz"]].iloc[-1]
        rows.append({
            **row,
            "状态": STATUS[result.status],
            "首次接触 [s]": first_event(result, "contact_start"),
            "捕获 [s]": first_event(result, "capture"),
            "交接完成 [s]": first_event(result, "handoff_complete"),
            "首次稳定 [s]": first_event(result, "stable"),
            "峰值法向力 [N]": history.normal_force_n.max(),
            "峰值接触合力 [N]": history.contact_force_n.max(),
            "峰值连接合力 [N]": history.connection_force_n.max(),
            "接触缓冲最大界面压入 [mm]": contact_depth * 1000,
            "最大缓冲行程 [mm]": history.stroke_m.max() * 1000,
            "接触合冲量幅值 [N·s]": np.linalg.norm(impulse),
        })
    return pd.DataFrame(rows)


def case_archive(cases, common):
    stream = BytesIO()
    with ZipFile(stream, "w", ZIP_DEFLATED) as archive:
        archive.writestr("summary.csv", summary(cases).to_csv(index=False).encode("utf-8-sig"))
        archive.writestr("common_inputs.json", json.dumps(common, ensure_ascii=False, indent=2))
        for index, case in enumerate(cases, start=1):
            result = case.result
            folder = f"case_{index:02d}"
            manifest = {
                "model": "v3", "model_revision": MODEL_REVISION,
                "name": case.label, "overrides": case.overrides,
                "status": result.status if result else "error", "error": case.error,
            }
            if result:
                manifest.update(config=asdict(result.config), handoff_energy_j=result.handoff_energy_j)
                initial = result.history.iloc[0]
                manifest["initial_geometry"] = {
                    "robot_position_m": [initial[f"robot_position_m_{axis}"] for axis in "xyz"],
                    "target_position_m": [initial[f"target_position_m_{axis}"] for axis in "xyz"],
                    "gap_m": initial.gap_m,
                }
                archive.writestr(f"{folder}/history.csv", result.history.to_csv(index=False))
                events = pd.DataFrame(map(asdict, result.events), columns=["name", "time"])
                archive.writestr(f"{folder}/events.csv", events.to_csv(index=False))
            archive.writestr(f"{folder}/case.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    return stream.getvalue()


COLORS = ("#2478b5", "#c5542a", "#168e78", "#8b62bd", "#b07813", "#596579")


def history_chart(result, columns, y_label, scale=1.0):
    figure = go.Figure()
    for (key, label), color in zip(columns, COLORS):
        figure.add_scatter(
            x=result.history.time_s, y=result.history[key] * scale,
            name=label, mode="lines", line=dict(color=color, width=2),
        )
    for key in ("contact_start", "capture", "handoff_complete", "stable"):
        time = first_event(result, key)
        if time is not None:
            figure.add_vline(x=time, line_width=1, line_dash="dot", line_color="#7b8591")
    figure.update_layout(
        xaxis_title="时间 [s]", yaxis_title=y_label, hovermode="x unified",
        margin=dict(l=55, r=20, t=10, b=48), height=310,
        legend=dict(orientation="h", y=1.02, yanchor="bottom"),
    )
    return figure


def replay_figure(result):
    history = result.history
    time = history.time_s.to_numpy()
    samples = np.r_[np.linspace(0, time[-1], 75), [event.time for event in result.events]]
    indices = np.unique(np.searchsorted(time, samples).clip(0, len(time) - 1))
    data = history.iloc[indices]

    def positions(field):
        return data[[f"{field}_{axis}" for axis in "xyz"]].to_numpy()

    def axes_for(body, centers):
        quaternions = data[[f"{body}_q{axis}" for axis in "xyzw"]].to_numpy()
        axes = Rotation.from_quat(quaternions).as_matrix().transpose(0, 2, 1)
        return centers[:, None, :] + 0.12 * axes

    robot, target = positions("robot_position_m"), positions("target_position_m")
    head, surface = positions("contact_point_m"), positions("target_surface_m")
    robot_axes, target_axes = axes_for("robot", robot), axes_for("target", target)
    padding = 0.16
    extents = np.vstack((robot, target, head, surface))
    low = extents.min(axis=0) - padding
    high = extents.max(axis=0) + padding

    def body_trace(center, axes, label, color):
        coordinates = np.full((9, 3), np.nan)
        coordinates[0::3] = center
        coordinates[1::3] = axes
        return go.Scatter3d(
            x=coordinates[:, 0], y=coordinates[:, 1], z=coordinates[:, 2],
            mode="lines+markers", name=label, line=dict(color=color, width=6),
            marker=dict(color=color, size=[5, 2, 0] * 3),
        )

    def frame_traces(index):
        anchors = np.vstack((head[index], surface[index]))
        phase = data.phase.iloc[index]
        return [
            body_trace(robot[index], robot_axes[index], "机器人", COLORS[1]),
            body_trace(target[index], target_axes[index], "目标星", COLORS[0]),
            go.Scatter3d(
                x=anchors[:, 0], y=anchors[:, 1], z=anchors[:, 2],
                mode="lines+markers", name="接触头与目标面参考点",
                marker=dict(size=4), line=dict(width=5),
                line_color=COLORS[2] if phase in ("H", "S") else "#777f89",
                hovertemplate="%{x:.4f}, %{y:.4f}, %{z:.4f} m<extra></extra>",
            ),
        ]

    frames = [
        go.Frame(name=str(i), data=frame_traces(i)) for i in range(len(data))
    ]
    figure = go.Figure(data=frames[0].data, frames=frames)
    immediate = dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))
    play = {**immediate, "frame": dict(duration=70, redraw=True), "fromcurrent": True}
    figure.update_layout(
        height=490, margin=dict(l=0, r=0, t=15, b=55),
        scene=dict(
            aspectmode="data",
            **{f"{axis}axis": dict(title=f"{axis.upper()} [m]", range=[low[i], high[i]])
               for i, axis in enumerate("xyz")},
        ),
        legend=dict(orientation="h", y=1.0),
        updatemenus=[dict(type="buttons", direction="right", x=0, y=0, yanchor="top", buttons=[
            dict(label="播放", method="animate", args=[None, play]),
            dict(label="暂停", method="animate", args=[[None], immediate]),
        ])],
        sliders=[dict(
            x=0.23, len=0.75, y=0, currentvalue=dict(prefix="时刻 "),
            steps=[
                dict(label=f"{t:.4f} s · {phase}", method="animate", args=[[str(i)], immediate])
                for i, (t, phase) in enumerate(zip(data.time_s, data.phase))
            ],
        )],
    )
    return figure
