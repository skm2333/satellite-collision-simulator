"""Synchronized inertial and buffer-local views of the numerical replay."""

import numpy as np
import plotly.graph_objects as go
from scipy.spatial.transform import Rotation

from satellite_collision.reference import ReferenceResult


ROBOT_COLOR = "#c4542a"
TARGET_COLOR = "#267fb1"
SPRING_COLOR = "#087b70"
AXIS_COLORS = ("#b7334d", "#1d7850", "#3460b2")
BOX_CORNERS = np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ]
)
BOX_TRIANGLES = np.array(
    [
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [1, 2, 6],
        [1, 6, 5],
        [2, 3, 7],
        [2, 7, 6],
        [3, 0, 4],
        [3, 4, 7],
    ]
)
BOX_EDGES = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)


def _columns(data, prefix, axes="xyz"):
    return data[[f"{prefix}{axis}" for axis in axes]].to_numpy()


def _frame_samples(result):
    history = result.history
    time = history.time_s.to_numpy()
    main_times = np.arange(time[0], time[-1], result.config.replay_step)
    contact = history.phase.eq("C") | history.phase.eq("E")
    # Allocate extra frames to contiguous contact/transfer intervals.
    contact_indices = np.flatnonzero(contact)
    if contact_indices.size:
        intervals = np.split(contact_indices, np.flatnonzero(np.diff(contact_indices) > 1) + 1)
        per_interval = max(2, 36 // len(intervals))
        main_times = np.concatenate(
            [
                main_times,
                *(np.linspace(time[run[0]], time[run[-1]], per_interval) for run in intervals),
            ]
        )
    important = [event.time for event in result.events]
    peak_stroke = time[np.argmax(history.stroke_m.to_numpy())]
    indices = np.searchsorted(
        time,
        np.r_[
            main_times,
            important,
            peak_stroke,
            time[-1],
            time[history.pad_m.idxmax()],
            time[history.stroke_m.idxmin()],
            time[history.contact_force_n.idxmax()],
            time[history.connection_force_n.idxmax()],
        ],
    )
    return history.iloc[np.unique(indices.clip(0, len(time) - 1))]


def _mesh(vertices, label, color, *, scene="scene", opacity=0.45):
    x, y, z = vertices.T
    i, j, k = BOX_TRIANGLES.T
    return go.Mesh3d(
        x=x,
        y=y,
        z=z,
        i=i,
        j=j,
        k=k,
        name=label,
        color=color,
        scene=scene,
        opacity=opacity,
        flatshading=True,
        lighting=dict(ambient=0.75, diffuse=0.65),
        hovertemplate="%{fullData.name}<extra></extra>",
        showlegend=False,
    )


def _line(points, label, color, *, scene="scene", width=4, dash="solid"):
    x, y, z = np.asarray(points).T
    return go.Scatter3d(
        x=x,
        y=y,
        z=z,
        mode="lines",
        name=label,
        scene=scene,
        line=dict(color=color, width=width, dash=dash),
        showlegend=False,
        hoverinfo="skip",
    )


def _craft_traces(vertices, center, attitude, axis_length, label, color, suffix):
    outline = np.full((len(BOX_EDGES), 3, 3), np.nan)
    outline[:, :2] = vertices[np.asarray(BOX_EDGES)]
    traces = [
        _mesh(vertices, label, color),
        _line(outline.reshape(-1, 3), label, color, width=3),
    ]
    for direction, axis_color, axis in zip(attitude.T, AXIS_COLORS, "XYZ"):
        trace = _line(
            [center, center + axis_length * direction], f"{axis}{suffix}", axis_color, width=5
        )
        trace.update(
            mode="lines+text", text=["", f"{axis}{suffix}"], textfont=dict(color=axis_color, size=12)
        )
        traces.append(trace)
    return traces


def _scene(low, high, titles, x_domain, camera):
    axes = {
        f"{axis}axis": dict(title=title, range=[lo, hi], nticks=5, zeroline=False)
        for axis, title, lo, hi in zip("xyz", titles, low, high)
    }
    return dict(
        **axes,
        aspectmode="data",
        domain=dict(x=x_domain, y=[0.19, 0.96]),
        camera=dict(eye=dict(zip("xyz", camera)), projection=dict(type="orthographic")),
    )


def replay_figure(result: ReferenceResult):
    data = _frame_samples(result)
    robot = _columns(data, "robot_position_m_")
    target = _columns(data, "target_position_m_")
    robot_rotation = Rotation.from_quat(_columns(data, "robot_q", "xyzw")).as_matrix()
    target_rotation = Rotation.from_quat(_columns(data, "target_q", "xyzw")).as_matrix()
    head = _columns(data, "contact_point_m_")
    surface = _columns(data, "target_surface_m_")
    stroke_mm = data.stroke_m.to_numpy() * 1000
    peak_mm = float(result.history.stroke_m.max()) * 1000

    # Illustrative hulls. Only centers, attitude, anchors and stroke use model data.
    robot_vertices = robot[:, None, :] + (BOX_CORNERS * [0.04, 0.065, 0.07]) @ robot_rotation.transpose(
        0, 2, 1
    )
    target_vertices = target[:, None, :] + (
        BOX_CORNERS * [1.80, 0.75, 0.72]
    ) @ target_rotation.transpose(0, 2, 1)
    guide_axis = np.asarray(result.config.guide_axis, dtype=float)
    guide_axis /= np.linalg.norm(guide_axis)
    mount_depth_m = 0.04
    mount_offset = np.asarray(result.config.robot_contact) + mount_depth_m * guide_axis
    mount = robot + robot_rotation @ mount_offset
    ar = _columns(data, "robot_anchor_m_")
    at = _columns(data, "target_anchor_m_")
    forces = _columns(data, "total_force_n_")
    normals = _columns(data, "normal_")
    guides = _columns(data, "guide_")
    pad = data.pad_m.to_numpy() * 1000
    extents = np.vstack(
        (robot_vertices.reshape(-1, 3), target_vertices.reshape(-1, 3), head, surface, mount, ar, at)
    )
    macro_low, macro_high = extents.min(axis=0) - 0.56, extents.max(axis=0) + 0.56

    # The local origin is the unloaded slider face, and the first coordinate is +stroke.
    thick = result.config.max_pad * 1200
    scale = max(5.0, peak_mm, thick, abs(min(stroke_mm)))
    radius = 0.38 * scale
    back = peak_mm + 1.8 * scale
    turns = np.linspace(0, 2 * np.pi * 6, 80)
    spring_transverse = np.column_stack((radius * np.cos(turns), radius * np.sin(turns)))
    measure_y = 2.15 * radius
    measure_z = 1.25 * radius
    local_low = [min(stroke_mm) - thick - 0.32 * scale, -2.65 * radius, -2.1 * radius]
    local_high = [back + 0.35 * scale, 3.0 * radius, 2.1 * radius]

    fixed_traces = [
        _mesh(
            BOX_CORNERS * [0.14 * scale, 1.4 * radius, 1.4 * radius] + [back, 0, 0],
            "固定端",
            "#607286",
            scene="scene2",
            opacity=0.58,
        ),
        _line(
            [
                [0, -1.55 * radius, 0],
                [back, -1.55 * radius, 0],
                [np.nan] * 3,
                [0, 1.55 * radius, 0],
                [back, 1.55 * radius, 0],
            ],
            "导轨",
            "#697887",
            width=3,
            scene="scene2",
        ),
        _line(
            [[0, -1.6 * radius, measure_z], [0, measure_y, measure_z]],
            "零行程参考线",
            "#697887",
            width=3,
            dash="dash",
            scene="scene2",
        ),
    ]

    def frame_traces(index):
        phase = data.phase.iloc[index]
        traces = _craft_traces(
            target_vertices[index],
            target[index],
            target_rotation[index],
            0.50,
            "目标星",
            TARGET_COLOR,
            "ₜ",
        )
        traces.extend(
            _craft_traces(
                robot_vertices[index],
                robot[index],
                robot_rotation[index],
                0.36,
                "机器人卫星",
                ROBOT_COLOR,
                "ᵣ",
            )
        )
        traces.append(
            _line([robot[index], mount[index], head[index]], "机器人缓冲导向", ROBOT_COLOR, width=6)
        )
        points = np.vstack([head[index], surface[index]])
        traces.append(
            go.Scatter3d(
                x=points[:, 0],
                y=points[:, 1],
                z=points[:, 2],
                mode="lines+markers",
                scene="scene",
                line=dict(width=3, color=SPRING_COLOR if phase in ("H", "E") else "#7d8996"),
                marker=dict(size=5, symbol=["circle", "diamond"], color=[ROBOT_COLOR, TARGET_COLOR]),
                text=["接触头", "目标面参考点"],
                hoverinfo="text",
                showlegend=False,
            )
        )
        stroke = stroke_mm[index]
        tip = stroke + pad[index] - thick
        load = forces[index]
        # Intersection of the moving target plane with the guide, in mm.
        cosine = normals[index] @ guides[index]
        plane = tip - 1000 * data.gap_m.iloc[index] / cosine if abs(cosine) > 1e-8 else np.nan
        if not local_low[0] <= plane <= local_high[0]:
            plane = np.nan
        traces.extend(
            [
                _line(
                    [[plane, -1.8 * radius, 0], [plane, 1.8 * radius, 0]],
                    "目标面与导轨交点",
                    TARGET_COLOR,
                    scene="scene2",
                    width=5,
                ),
                _line(
                    [ar[index], at[index]] if data.bonded.iloc[index] else [[np.nan] * 3] * 2,
                    "固定装置",
                    "#8149a4",
                    width=1 + 8 * data.connection_weight.iloc[index],
                ),
                _line(
                    [head[index], head[index] + 0.4 * load / max(np.linalg.norm(load), 1e-10)],
                    "机器人受力方向",
                    "#dc3320",
                    width=7,
                ),
                _mesh(
                    BOX_CORNERS * [(stroke - tip) / 2, radius * 1.25, radius * 1.25]
                    + [(stroke + tip) / 2, 0, 0],
                    "黏附缓冲垫",
                    "#a52a2a" if data.locked.iloc[index] else "#ecb548",
                    scene="scene2",
                    opacity=0.85,
                ),
                _line(
                    [[tip, 0, 0], [stroke - thick, 0, 0]], "垫压缩", "#cd6839", scene="scene2", width=8
                ),
            ]
        )
        spring = np.column_stack((np.linspace(stroke, back, len(turns)), spring_transverse))
        traces.extend(
            [
                _line([[stroke, 0, 0], [back, 0, 0]], "滑杆", "#758393", width=5, scene="scene2"),
                _line(spring, "缓冲弹簧", SPRING_COLOR, width=6, scene="scene2"),
                _mesh(
                    BOX_CORNERS * [0.01 * scale, 1.10 * radius, 1.10 * radius] + [stroke, 0, 0],
                    "接触头",
                    ROBOT_COLOR,
                    scene="scene2",
                    opacity=0.74,
                ),
                go.Scatter3d(
                    x=[0, stroke],
                    y=[measure_y, measure_y],
                    z=[measure_z, measure_z],
                    mode="lines+markers",
                    name="缓冲行程",
                    scene="scene2",
                    line=dict(color=ROBOT_COLOR, width=5),
                    marker=dict(size=4, color=ROBOT_COLOR),
                    text=["零行程", f"行程 {stroke:.3f} mm"],
                    hoverinfo="text",
                    showlegend=False,
                ),
            ]
        )
        return traces

    frames = [go.Frame(name=str(index), data=frame_traces(index)) for index in range(len(data))]
    figure = go.Figure(data=[*frames[0].data, *fixed_traces], frames=frames)
    jump = dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))
    play = dict(jump, frame=dict(duration=75, redraw=True), fromcurrent=True)
    figure.update_layout(
        height=560,
        margin=dict(l=10, r=20, t=40, b=18),
        scene=_scene(
            macro_low, macro_high, ["X [m]", "Y [m]", "Z [m]"], [0.02, 0.52], (1.35, 1.87, 0.95)
        ),
        scene2=_scene(
            local_low, local_high, ["压缩轴 [mm]", "Y [mm]", "Z [mm]"], [0.56, 0.98], (0.74, -2.0, 0.89)
        ),
        annotations=[
            dict(x=0.26, y=1.01, text="两星整体运动", font=dict(size=16)),
            dict(x=0.785, y=1.01, text="缓冲机构近景", font=dict(size=16)),
        ],
        updatemenus=[
            dict(
                type="buttons",
                direction="right",
                x=0.0,
                y=0.11,
                yanchor="top",
                buttons=[
                    dict(label="播放", method="animate", args=[None, play]),
                    dict(label="暂停", method="animate", args=[[None], jump]),
                ],
            )
        ],
        sliders=[
            dict(
                x=0.21,
                len=0.77,
                y=0.10,
                yanchor="top",
                pad=dict(t=0),
                ticklen=0,
                minorticklen=0,
                currentvalue=dict(prefix="仿真时刻  "),
                steps=[
                    dict(
                        label=f"{t:.4f} s · s {s:.3f} mm · q {pad[index]:.3f} mm · {data.phase.iloc[index]}",
                        method="animate",
                        args=[[str(index)], jump],
                    )
                    for index, (t, s) in enumerate(zip(data.time_s, stroke_mm))
                ],
            )
        ],
    )
    figure.update_annotations(xref="paper", yref="paper", xanchor="center", showarrow=False)
    return figure
