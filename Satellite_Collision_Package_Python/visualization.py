"""Offline Plotly figures and physically derived pose replay."""
from pathlib import Path
from io import BytesIO

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.spatial.transform import Rotation

from evaluation import METRICS, evaluate, number
from satellite_collision.simulation import quat_multiply, quat_to_rotm
from satellite_collision.io import result_figures


def python_result_images(data):
    """Render the original Python export plots from this case's saved histories."""
    if any(key not in data for key in ("contact", "attitude", "wheel")):
        return [], ["本记录缺少完整时程，无法重绘 Python 结果图。"]
    titles = {"02_force_signed": "接触力（法向力与第一切向力）",
              "03_displacement": "位移（法向变形与第一切向位移）",
              "04_relative_velocity": "相对速度（法向与第一切向）",
              "05_target_attitude": "目标星姿态（滚转、俯仰、偏航）"}
    images, notes = [], []
    try:
        for filename, figure in result_figures([tuple(data[k] for k in ("contact", "attitude", "wheel"))]):
            stream = BytesIO()
            figure.savefig(stream, format="png", dpi=150)
            figure.clear()
            images.append((titles[filename], stream.getvalue()))
    except (KeyError, ValueError) as error:
        notes.append(f"旧时程缺少绘图字段或含无效数据，部分原始结果图无法绘制：{error}")
    return images, notes


def motion_history(result):
    """Reconstruct rigid-stage poses using fixed body geometry and COM motion.

    After rigidization the model has zero net external force, so its COM moves
    at constant velocity. Its attitude is the target body's quaternion.
    """
    states = result.contact_state
    time = result.contact_time.copy()
    robot_r, robot_q = states[:, :3].copy(), states[:, 3:7].copy()
    target_r, target_q = states[:, 13:16].copy(), states[:, 16:20].copy()
    if result.captured and result.rigidization_s is not None:
        tail = result.attitude_time > result.rigidization_s
        t = result.attitude_time[tail]
        qt = result.attitude_quaternion[tail]
        mr, mt = result.params.robot_mass, result.params.target_mass
        com = (mr * robot_r[-1] + mt * target_r[-1]) / (mr + mt)
        velocity = (mr * states[-1, 7:10] + mt * states[-1, 20:23]) / (mr + mt)
        com_t = com + (t - result.rigidization_s)[:, None] * velocity
        reference = quat_to_rotm(target_q[-1])
        rotations = Rotation.from_quat(qt[:, [1, 2, 3, 0]]).as_matrix()
        rr = com_t + np.einsum("nij,j->ni", rotations, reference.T @ (robot_r[-1] - com))
        rt = com_t + np.einsum("nij,j->ni", rotations, reference.T @ (target_r[-1] - com))
        inverse = target_q[-1] * np.array([1, -1, -1, -1])
        relative = quat_multiply(inverse, robot_q[-1])
        qr = np.array([quat_multiply(q, relative) for q in qt])
        time = np.r_[time, t]
        robot_r, target_r = np.vstack([robot_r, rr]), np.vstack([target_r, rt])
        robot_q, target_q = np.vstack([robot_q, qr]), np.vstack([target_q, qt])
    return {"time": time, "robot_r": robot_r, "robot_q": robot_q,
            "target_r": target_r, "target_q": target_q}


def load_visual_data(case_dir):
    case = Path(case_dir)
    data, messages = {}, []
    for name in ("contact", "attitude", "wheel"):
        try:
            frame = pd.read_csv(case / f"{name}_history.csv")
            if frame.empty or "TimeGlobal_s" not in frame:
                raise ValueError("缺少时间列或数据为空")
            data[name] = frame
        except (OSError, ValueError) as error:
            messages.append(f"{name} 时程无法读取：{error}")
    if (case / "motion_history.npz").exists():
        try:
            with np.load(case / "motion_history.npz", allow_pickle=False) as raw:
                motion = {key: raw[key] for key in ("time", "robot_r", "robot_q", "target_r", "target_q")}
            n = len(motion["time"])
            if n < 2 or not np.all(np.diff(motion["time"]) > 0):
                raise ValueError("动画时间序列无效")
            for key, width in (("robot_r", 3), ("target_r", 3), ("robot_q", 4), ("target_q", 4)):
                if motion[key].shape != (n, width) or not np.isfinite(motion[key]).all():
                    raise ValueError("动画状态数据无效")
            data["motion"] = motion
        except (OSError, ValueError, KeyError) as error:
            messages.append(f"动画无法读取：{error}")
    return data, messages


def events(record):
    return [(label, number(record.get(key)), color) for label, key, color in (
        ("首次接触", "first_contact_s", "#d97706"),
        ("捕获", "capture_s", "#059669"),
        ("刚性化", "rigidization_s", "#7c3aed"))]


def sampling_indices(time, series, max_buckets=500):
    """Preserve endpoints and each curve's min/max per bucket, including peaks."""
    n = len(time)
    if n <= max_buckets * 2:
        return np.arange(n)
    selected = {0, n - 1}
    for block in np.array_split(np.arange(n), max_buckets):
        selected.update((int(block[0]), int(block[-1])))
        for values in series:
            finite = block[np.isfinite(np.asarray(values)[block])]
            if len(finite):
                selected.add(int(finite[np.argmin(np.asarray(values)[finite])]))
                selected.add(int(finite[np.argmax(np.asarray(values)[finite])]))
    return np.array(sorted(selected))


def history_figures(data, record):
    """Instantaneous quantities, rather than plotting scalar maxima as histories."""
    panels, notes = [], []

    def panel(frame, fields, title, unit, transform=None, code=None):
        if frame is None or any(field not in frame for field in fields):
            notes.append(f"{title}：旧记录缺少所需时程列。")
            return
        values = frame[fields].to_numpy(dtype=float)
        time = frame["TimeGlobal_s"].to_numpy(dtype=float)
        if transform:
            values = transform(values)
        if values.ndim == 1:
            values = values[:, None]
        code = code or ", ".join(fields)
        names = fields if values.shape[1] == len(fields) else [code]
        indices = sampling_indices(time, values.T)
        figure = go.Figure()
        for i, name in enumerate(names):
            figure.add_trace(go.Scatter(x=time[indices], y=values[indices, i], name=name,
                                       mode="lines", connectgaps=False))
        for label, event, color in events(record):
            if event is not None and time[0] <= event <= time[-1]:
                figure.add_vline(x=event, line_dash="dot", line_color=color,
                                 annotation_text=label,
                                 annotation_position="top right" if label == "捕获" else "top left")
        figure.update_layout(title=dict(text=f"{title}<br><sup>{code}</sup>", font=dict(size=15)),
                             xaxis_title="全局时间 TimeGlobal_s（s）", yaxis_title=unit,
                             template="plotly_white", height=360, margin=dict(t=85, b=40, l=55, r=20),
                             hovermode="x unified", showlegend=values.shape[1] > 1)
        panels.append((title, figure))

    contact, attitude = (data.get(key) for key in ("contact", "attitude"))

    def running_peak(values, mask):
        values = np.asarray(values, dtype=float).reshape(-1)
        valid = np.asarray(mask, dtype=bool) & np.isfinite(values)
        peak = np.maximum.accumulate(np.where(valid, np.abs(values), -np.inf))
        return np.where(np.isfinite(peak), peak, np.nan)

    def flag(frame, key):
        # CSVs may carry booleans as strings; bool("False") would be incorrect.
        return frame[key].astype(str).str.lower().isin(["true", "1", "1.0"]).to_numpy()

    if contact is not None and {"Impact", "NormalForceMagnitude_N"}.issubset(contact.columns):
        panel(contact, ["NormalForceMagnitude_N"], "峰值法向碰撞力（截至当前时刻）", "N",
              lambda v: running_peak(v, flag(contact, "Impact")), "objective_peak_normal_force")
        if not record.get("captured"):
            notes.append("未捕获工况的 objective_peak_normal_force 最终目标值为惩罚值 1e6；曲线仅展示实际碰撞力累计峰值，不把惩罚值画成物理力。")
    else:
        notes.append("峰值法向碰撞力：旧记录缺少 Impact 或 NormalForceMagnitude_N。")
    if contact is not None and "ContactActive" in contact:
        panel(contact, ["TangentDisplacement_mm"], "最大切向位移（截至当前时刻）", "mm",
              lambda v: running_peak(v, flag(contact, "ContactActive")), "max_tangent_displacement_mm")
    else:
        notes.append("最大切向位移：旧记录缺少 ContactActive。")
    panel(attitude, ["Yaw_deg"], "最大偏航角（截至当前时刻）", "°",
          lambda v: running_peak(v, np.ones(len(v), dtype=bool)), "max_yaw_deg")
    panel(contact, ["NormalForceMagnitude_N"], "法向力幅值", "N")
    panel(contact, ["TangentForceMagnitude_N"], "切向力幅值", "N")
    panel(contact, ["NormalDeformation_mm"], "压缩量", "mm", lambda v: np.maximum(v, 0))
    panel(contact, ["TangentDisplacementMagnitude_mm"], "切向错位模长", "mm")

    def angle(q):
        norm = np.linalg.norm(q, axis=1)
        if np.any(norm < 1e-12) or not np.isfinite(norm).all():
            return np.full(len(q), np.nan)
        q = q / norm[:, None]
        return np.rad2deg(2 * np.arccos(np.clip(np.abs(q @ q[0]), 0, 1)))

    panel(attitude, ["Qw", "Qx", "Qy", "Qz"], "相对初始姿态偏离", "°", angle, "metrics['attitude'] · Qw / Qx / Qy / Qz")
    panel(attitude, [f"BodyRate{a}_degps" for a in "XYZ"], "角速度模长", "°/s",
          lambda v: np.linalg.norm(v, axis=1), "metrics['rate'] · BodyRateX/Y/Z_degps")
    return panels, notes


def animation_window(time, record, focus="collision"):
    first, capture = number(record.get("first_contact_s")), number(record.get("capture_s"))
    if focus == "collision" and first is not None:
        start = max(float(time[0]), first - 0.12)
        end = min(float(time[-1]), capture + 0.18 if capture is not None else first + 0.8)
        if end > start:
            return start, end
    return float(time[0]), float(time[-1])


def animation_indices(time, record, focus="collision"):
    start, end = animation_window(time, record, focus)
    first, capture = number(record.get("first_contact_s")), number(record.get("capture_s"))
    breaks = sorted({start, end, *(t for _, t, _ in events(record) if t is not None and start < t < end)})
    samples = np.concatenate([np.linspace(a, b, 140 if first is not None and a >= first and
                                         (capture is None or b <= capture) else 55)
                              for a, b in zip(breaks, breaks[1:])])
    return np.unique(np.clip(np.searchsorted(time, samples), 0, len(time) - 1))


def contact_components(motion, record):
    """Signed (normal, tangent 1, tangent 2) coordinates in a right-handed contact frame, mm."""
    inputs = record["inputs"]
    rotations = {prefix: Rotation.from_quat(motion[f"{prefix}_q"][:, [1, 2, 3, 0]]).as_matrix()
                 for prefix in ("robot", "target")}
    endpoints = {prefix: motion[f"{prefix}_r"] + np.einsum("nij,j->ni", rotations[prefix], inputs[f"{prefix}_point_m"])
                 for prefix in rotations}
    angle = np.deg2rad(float(inputs["angle_deg"]))
    normal = np.einsum("nij,j->ni", rotations["target"], [-np.cos(angle), -np.sin(angle), 0.0])
    target_y = rotations["target"][:, :, 1]
    tangent = target_y - np.sum(target_y * normal, axis=1)[:, None] * normal
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    delta = endpoints["robot"] - endpoints["target"]
    tangent2 = np.cross(normal, tangent)
    return 1000 * np.column_stack([np.sum(delta * axis, axis=1) for axis in (normal, tangent, tangent2)])


def contact_coordinates(motion, record):
    """True target-contact-frame coordinates, in mm, with no motion scaling."""
    components = contact_components(motion, record)
    return components[:, 0], components[:, 1], np.linalg.norm(components[:, 1:], axis=1)


def animation_figure(motion, record, focus="collision"):
    time = motion["time"]
    indices = animation_indices(time, record, focus)
    gap, tangent_offset, slip = contact_coordinates(motion, record)
    target_point = np.asarray(record["inputs"]["target_point_m"], dtype=float)
    robot_point = np.asarray(record["inputs"]["robot_point_m"], dtype=float)
    # Small fixed wireframes are illustrative; no spacecraft dimensions were supplied.
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if np.sum(corners[i] != corners[j]) == 1]

    def phase(t):
        if record.get("rigidization_s") is not None and t >= record["rigidization_s"]:
            return "刚性连接与姿态控制", "#059669"
        if record.get("capture_s") is not None and t >= record["capture_s"]:
            return "已捕获 / 柔性连接", "#059669"
        if record.get("first_contact_s") is not None and t >= record["first_contact_s"]:
            return "碰撞 / 相对运动", "#d97706"
        return "接近", "#64748b"

    def geometry(index):
        traces, endpoints = [], []
        for prefix, point, half_size, label, color in (
            ("target", target_point, 0.24, "目标星", "#2563eb"),
            ("robot", robot_point, 0.13, "机器人星", "#ea580c"),
        ):
            # Translate the view with the target COM; preserve all relative geometry.
            position = motion[f"{prefix}_r"][index] - motion["target_r"][index]
            rotation = quat_to_rotm(motion[f"{prefix}_q"][index])
            vertices = position + (corners * half_size) @ rotation.T
            xyz = np.array([vertex for i, j in edges for vertex in (vertices[i], vertices[j], [np.nan] * 3)])
            traces.append(go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="lines",
                                      name=label, line=dict(color=color, width=5), hoverinfo="skip"))
            endpoint = position + rotation @ point
            endpoints.append(endpoint)
            xyz = np.vstack([position, endpoint])
            traces.append(go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="lines+markers",
                                      name=f"{label}质心—接触点", line=dict(color=color, width=3),
                                      marker=dict(size=[4, 6], color=color)))
        state, color = phase(time[index])
        xyz = np.array(endpoints)
        traces.append(go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="lines",
                                  name="接触点连线", line=dict(color=color, width=7), hoverinfo="skip"))
        traces.extend([
            go.Scatter(x=[gap[index]], y=[tangent_offset[index]], mode="markers", name="机器人接触点",
                       marker=dict(size=13, color="#ea580c", line=dict(color="white", width=2)),
                       hovertemplate="法向间隙 %{x:.4f} mm<br>第一切向位移 %{y:.4f} mm<extra></extra>"),
            go.Scatter(x=[0], y=[0], mode="markers", name="目标接触点",
                       marker=dict(size=11, symbol="diamond", color="#2563eb"), hoverinfo="name"),
            go.Scatter(x=[0, gap[index]], y=[0, tangent_offset[index]], mode="lines", showlegend=False,
                       line=dict(color=color, width=3, dash="dot"), hoverinfo="skip"),
        ])
        return traces, (f"t = {time[index]:.4f} s · {state}<br>"
                        f"<sup>法向间隙 {gap[index]:.3f} mm · 三维切向位移 {slip[index]:.3f} mm</sup>")

    frames = []
    for index in indices:
        traces, title = geometry(index)
        # 2D traces must retain the subplot axes during animation redraws.
        for trace in traces[5:]:
            trace.update(xaxis="x", yaxis="y")
        frames.append(go.Frame(name=str(index), data=traces, traces=list(range(8)), layout=go.Layout(title_text=title)))
    initial, title = geometry(indices[0])
    # Use fixed ranges across all frames, including contact point arms.
    positions = np.vstack([np.zeros((len(indices), 3)), (motion["robot_r"] - motion["target_r"])[indices]])
    # Include actual endpoints as well as the illustrative body extents.
    for prefix, point in (("target", target_point), ("robot", robot_point)):
        rotations = Rotation.from_quat(motion[f"{prefix}_q"][indices][:, [1, 2, 3, 0]]).as_matrix()
        endpoints = (motion[f"{prefix}_r"] - motion["target_r"])[indices] + np.einsum("nij,j->ni", rotations, point)
        positions = np.vstack([positions, endpoints])
    low, high = positions.min(axis=0) - 0.30, positions.max(axis=0) + 0.30
    figure = make_subplots(rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "xy"}]],
                           column_widths=[0.56, 0.44], horizontal_spacing=0.09,
                           subplot_titles=["两星姿态 · 跟随目标星", "接触点局部特写 · 毫米刻度"])
    for i, trace in enumerate(initial):
        figure.add_trace(trace, row=1, col=1 if i < 5 else 2)
    figure.add_trace(go.Scatter(x=gap[indices], y=tangent_offset[indices], mode="lines",
                               line=dict(color="rgba(100,116,139,0.28)", width=2), name="本段接触点轨迹",
                               hoverinfo="skip"), row=1, col=2)
    figure.frames = frames
    def limits(values, minimum):
        low, high = min(float(np.min(values)), 0.0), max(float(np.max(values)), 0.0)
        pad = max((high - low) * 0.15, minimum)
        return [low - pad, high + pad]
    figure.update_xaxes(title_text="法向间隙（mm；负值为压入）", range=limits(gap[indices], 0.5),
                        zeroline=True, zerolinecolor="#2563eb", zerolinewidth=2, row=1, col=2)
    figure.update_yaxes(title_text="第一切向位移（mm）", range=limits(tangent_offset[indices], 0.02),
                        zeroline=True, row=1, col=2)
    scene = {f"{axis}axis": dict(title=f"{axis}（m）", range=[float(low[i]), float(high[i])], autorange=False)
             for i, axis in enumerate("xyz")}
    scene.update(aspectmode="data", camera=dict(eye=dict(x=0.4, y=-3.6, z=1.8)), uirevision=f"camera_{focus}")
    duration = 130 if focus == "collision" else 55
    jumps = [dict(label=label, method="animate", args=[[str(int(indices[np.argmin(abs(time[indices] - event))]))],
                         {"frame": {"duration": 0, "redraw": True}, "transition": {"duration": 0}, "mode": "immediate"}])
             for label, event, _ in events(record) if event is not None and time[indices[0]] <= event <= time[indices[-1]]]
    figure.update_annotations(font=dict(size=12))
    figure.update_xaxes(tickfont=dict(size=10), title_font=dict(size=11))
    figure.update_yaxes(tickfont=dict(size=10), title_font=dict(size=11))
    figure.update_layout(title=dict(text=title, font=dict(size=15)), scene=scene, height=680, template="plotly_white",
                         margin=dict(l=5, r=20, t=100, b=145), showlegend=False,
                         updatemenus=[dict(type="buttons", direction="right", x=0, xanchor="left", font=dict(size=12), buttons=[
                             dict(label="播放", method="animate", args=[None, {"frame": {"duration": duration, "redraw": True}, "transition": {"duration": 0}, "fromcurrent": True}]),
                             dict(label="暂停", method="animate", args=[[None], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"}]),
                             dict(label="重播", method="animate", args=[[str(i) for i in indices], {"frame": {"duration": duration, "redraw": True}, "transition": {"duration": 0}, "mode": "immediate"}]),
                         ] + jumps, y=-0.27, yanchor="top")],
                         sliders=[dict(x=0, len=1.0, y=-0.13, currentvalue=dict(visible=False),
                                       font=dict(size=10), ticklen=0, minorticklen=0, steps=[
                             dict(label=f"{time[i]:.3f} s" if n in np.linspace(0, len(indices) - 1, 5, dtype=int) else "",
                                  method="animate", args=[[str(i)], {"frame": {"duration": 0, "redraw": True}, "transition": {"duration": 0}, "mode": "immediate"}])
                             for n, i in enumerate(indices)])])
    return figure


def batch_table(batch, records, profile):
    by_id = {record["id"]: record for record in records}
    rows = []
    for entry in batch["entries"]:
        record = by_id.get(entry.get("record_id"))
        score = evaluate(record, profile) if record is not None else None
        row = {"input_value": entry["value"], "工况": entry.get("record_id", "—"),
               "捕获": ("成功" if record["captured"] else "失败") if record else "—",
               "状态": score["status"] if score else entry.get("error", "未完成"),
               "score": score["score"] if score else None}
        row.update({key: record["metrics"].get(key) if record else None for key, *_ in METRICS})
        rows.append(row)
    return pd.DataFrame(rows).sort_values("input_value").reset_index(drop=True)


def batch_figure(table, label):
    fields = [(key, title, unit) for key, title, unit, *_ in METRICS] + [("score", "综合评分", "分")]
    fig = make_subplots(rows=5, cols=2, subplot_titles=[title for _, title, _ in fields], vertical_spacing=0.075)
    colors = ["#dc2626" if captured != "成功" else "#2563eb" for captured in table["捕获"]]
    for index, (key, title, unit) in enumerate(fields):
        row, col = divmod(index, 2)
        fig.add_trace(go.Scatter(x=table["input_value"].tolist(), y=[number(v) for v in table[key]],
                                mode="lines+markers", name=title, connectgaps=False,
                                marker=dict(color=colors, size=8), line=dict(color="#64748b"),
                                customdata=table[["捕获", "状态"]].to_numpy(),
                                hovertemplate="输入=%{x}<br>输出=%{y}<br>捕获=%{customdata[0]}<br>%{customdata[1]}<extra></extra>"),
                      row=row + 1, col=col + 1)
        fig.update_xaxes(title_text=label, row=row + 1, col=col + 1)
        fig.update_yaxes(title_text=unit, rangemode="tozero", row=row + 1, col=col + 1)
        if key == "score":
            fig.update_yaxes(range=[0, 100], row=row + 1, col=col + 1)
            if all(number(value) is None for value in table[key]):
                fig.add_annotation(text="暂无有效评分", x=0.5, y=0.5, xref="x10 domain", yref="y10 domain", showarrow=False)
    fig.update_layout(template="plotly_white", height=1550, showlegend=False, margin=dict(t=45, b=45), hovermode="closest")
    return fig
