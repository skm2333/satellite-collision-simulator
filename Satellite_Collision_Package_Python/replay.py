"""Independent, offline pose replays with physical-time playback controls."""
import json

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.spatial.transform import Rotation

from visualization import animation_indices, contact_components, events, sampling_indices


def replay_series(data):
    """Recorded instantaneous signals; retain extrema without extrapolating missing tails."""
    panels = []
    for source, field, title, unit, color in (
        ("contact", "NormalForceMagnitude_N", "法向力", "N", "#2563eb"),
        ("contact", "TangentDisplacement_mm", "切向位移（T₁）", "mm", "#d97706"),
        ("attitude", "Yaw_deg", "偏航角", "°", "#7c3aed"),
        ("contact", "NormalDeformation_mm", "压缩量", "mm", "#059669"),
    ):
        panel = dict(field=field, title=title, unit=unit, color=color, time=[], values=[])
        frame = data.get(source)
        if frame is not None and {field, "TimeGlobal_s"}.issubset(frame.columns):
            time = frame["TimeGlobal_s"].to_numpy(dtype=float)
            values = frame[field].to_numpy(dtype=float)
            valid = np.isfinite(time)
            time, values = time[valid], values[valid]
            order = np.argsort(time, kind="stable")
            time, values = time[order], values[order]
            if field == "NormalDeformation_mm":
                values = np.maximum(values, 0)
            # Keep gaps explicit rather than connecting across invalid records.
            selected = sampling_indices(time, [values], max_buckets=300)
            gaps = np.flatnonzero(~np.isfinite(values))
            selected = np.unique(np.r_[selected, gaps, np.maximum(gaps-1, 0),
                                       np.minimum(gaps+1, len(time)-1)])
            panel.update(time=time[selected].tolist(),
                         values=[float(v) if np.isfinite(v) else None for v in values[selected]])
        panels.append(panel)
    return panels


def peak_markers(data):
    """Locate real recorded peaks for exact frame inclusion and event jumps."""
    markers = []
    for source, field, label, impact_only in (
        ("contact", "NormalForceMagnitude_N", "碰撞法向力峰值", True),
        ("contact", "NormalDeformation_mm", "最大压缩", False),
        ("contact", "TangentDisplacementMagnitude_mm", "最大切向错位", False),
        ("attitude", "Yaw_deg", "最大偏航", False),
    ):
        frame = data.get(source)
        if frame is None or field not in frame or "TimeGlobal_s" not in frame:
            continue
        values = frame[field].to_numpy(dtype=float)
        valid = np.isfinite(values)
        if impact_only:
            if "Impact" not in frame:
                continue
            valid &= frame["Impact"].astype(str).str.lower().isin(["true", "1", "1.0"]).to_numpy()
        elif field == "TangentDisplacementMagnitude_mm":
            if "ContactActive" not in frame:
                continue
            valid &= frame["ContactActive"].astype(str).str.lower().isin(["true", "1", "1.0"]).to_numpy()
        values = np.maximum(values, 0) if field == "NormalDeformation_mm" else np.abs(values)
        if np.any(valid) and np.max(values[valid]) > 0:
            index = int(np.argmax(np.where(valid, values, -np.inf)))
            markers.append((label, float(frame["TimeGlobal_s"].iloc[index]), "#7c3aed"))
    return markers


def replay_events(record):
    return events(record) + record.get("replay_peak_events", [])


def replay_indices(time, record, focus):
    if focus == "collision":
        # Retain dense first-impact frames, then cover flexible and rigid motion to the recorded end.
        closeup = animation_indices(time, record, focus)
        split = min(float(time[-1]), record.get("rigidization_s") or float(time[-1]))
        samples = np.r_[time[closeup], np.linspace(time[closeup[-1]], max(time[closeup[-1]], split), 241),
                        np.linspace(max(time[closeup[-1]], split), time[-1], 141)]
        first_index = closeup[0]
    else:
        samples = np.linspace(time[0], time[-1], 301)
        first_index = 0
    samples = np.r_[samples, [t for _, t, _ in replay_events(record)
                             if t is not None and time[0] <= t <= time[-1]]]
    return np.unique(np.r_[first_index, np.clip(np.searchsorted(time, samples), first_index, len(time) - 1), len(time) - 1])


def display_rotations(quaternions, indices, gain=1):
    """Magnify relative rotation only in the separately labelled attitude view."""
    reference = Rotation.from_quat(quaternions[0, [1, 2, 3, 0]])
    rotations = Rotation.from_quat(quaternions[indices][:, [1, 2, 3, 0]])
    delta = rotations * reference.inv()
    true_angles = np.rad2deg(delta.magnitude())
    shown = Rotation.from_rotvec(delta.as_rotvec() * gain) * reference
    return shown.as_matrix(), true_angles


def replay_figure(motion, record, focus="full", rotation_gain=1):
    if focus not in ("full", "collision"):
        raise ValueError("Unknown replay focus")
    if rotation_gain not in (1, 10, 100, 1000):
        raise ValueError("Unsupported rotation gain")
    time = motion["time"]
    indices = replay_indices(time, record, focus)
    components = contact_components(motion, record)
    gap, tangent, tangent2 = components.T
    slip = np.linalg.norm(components[:, 1:], axis=1)
    rotations, angles = {}, {}
    for body in ("target", "robot"):
        rotations[body], angles[body] = display_rotations(
            motion[f"{body}_q"], indices, rotation_gain if focus == "collision" else 1)
    # Display-only spheres; the solver defines mass/inertia/contact offsets, not a shell radius.
    longitude = np.arange(20) * (2 * np.pi / 20)
    latitude = np.linspace(-np.pi / 2, np.pi / 2, 11)
    corners = np.array([[np.cos(v) * np.cos(u), np.cos(v) * np.sin(u), np.sin(v)]
                        for v in latitude for u in longitude])
    faces = np.array([(a, b, c) for row in range(10) for col in range(20)
                      for a, b, c in ((row*20+col, row*20+(col+1)%20, (row+1)*20+col),
                                      (row*20+(col+1)%20, (row+1)*20+(col+1)%20, (row+1)*20+col))])
    edges = [(row*20+col, row*20+(col+1)%20) for row in (3, 5, 7) for col in range(20)]
    edges += [(row*20+col, (row+1)*20+col) for col in (0, 5, 10, 15) for row in range(10)]
    detail_half_height = max(float(np.max(np.abs(components[indices, 1:]))) * 0.6, 0.008)

    def body_traces(position, rotation, size, color, name):
        vertices = position + (corners * size) @ rotation.T
        xyz = np.array([v for i, j in edges for v in (vertices[i], vertices[j], [np.nan] * 3)])
        traces = [go.Mesh3d(x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
                           i=faces[:, 0], j=faces[:, 1], k=faces[:, 2], color=color,
                           opacity=0.40, flatshading=False, name=f"{name}（球形示意）", hoverinfo="name"),
                  go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="lines",
                               line=dict(color=color, width=2), hoverinfo="skip")]
        # RGB body axes make roll, pitch and yaw changes distinguishable.
        for axis, axis_color in enumerate(("#ef4444", "#22c55e", "#3b82f6")):
            end = position + rotation[:, axis] * size * 1.8
            xyz = np.vstack([position, end])
            traces.append(go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2],
                                      mode="lines+markers", line=dict(color=axis_color, width=4),
                                      marker=dict(size=[2, 3]), name=f"{name} · {'XYZ'[axis]}轴", hoverinfo="name"))
        return traces

    def stage(t):
        if record.get("rigidization_s") is not None and t >= record["rigidization_s"]:
            return "刚性连接 / 姿态控制", "#16a34a"
        if record.get("capture_s") is not None and t >= record["capture_s"]:
            return "已捕获 / 柔性连接", "#16a34a"
        if record.get("first_contact_s") is not None and t >= record["first_contact_s"]:
            return "接触后运动", "#d97706"
        return "接触前", "#64748b"

    def geometry(frame_index):
        index = indices[frame_index]
        traces, endpoints = [], []
        state, state_color = stage(time[index])
        if focus == "collision":
            traces.extend([
                go.Scatter3d(x=[0, gap[index]], y=[0, tangent[index]], z=[0, tangent2[index]], mode="lines",
                           line=dict(color=state_color, width=3, dash="dot")),
                go.Scatter3d(x=[0], y=[0], z=[0], mode="markers+text", name="目标接触点 Pₜ",
                           text=["Pₜ"], textposition="top left",
                           marker=dict(size=12, color="#2563eb", symbol="diamond")),
                go.Scatter3d(x=[gap[index]], y=[tangent[index]], z=[tangent2[index]], mode="markers+text", name="机器人接触点 Pᵣ",
                           text=["Pᵣ"], textposition="bottom right",
                           marker=dict(size=13, color="#ea580c"),
                           hovertemplate="法向 %{x:.6f} mm<br>切向 T₁ %{y:.6f} mm<br>切向 T₂ %{z:.6f} mm<extra></extra>"),
            ])
        for body, color, size, name, slot in (
            ("target", "#2563eb", 0.24, "目标星", -0.65),
            ("robot", "#ea580c", 0.13, "机器人星", 0.65),
        ):
            rotation = rotations[body][frame_index]
            if focus == "full":
                position = motion[f"{body}_r"][index] - motion["target_r"][index]
            else:
                position, size = np.array([slot, 0.0, 0.0]), 0.3
            traces.extend(body_traces(position, rotation, size, color, name))
            if focus == "full":
                endpoint = position + rotation @ np.asarray(record["inputs"][f"{body}_point_m"])
                endpoints.append(endpoint)
                xyz = np.vstack([position, endpoint])
                point_label = "Pₜ" if body == "target" else "Pᵣ"
                traces.append(go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="lines+markers+text",
                                          line=dict(color=color, width=3, dash="dash"), marker=dict(size=[3, 7]),
                                          text=[f"{name}质心", point_label], textposition="top center",
                                          name=f"{name}质心→接触点位置向量（非实体杆）", hoverinfo="name"))
        if focus == "full":
            xyz = np.array(endpoints)
            traces.append(go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="lines",
                                      line=dict(color=state_color, width=6), name="两接触点间相对位移（非实体杆）", hoverinfo="name"))
        else:
            # Display-only patches locate the true 3D points; no shell geometry is inferred.
            h, g, s, t = detail_half_height, float(gap[index]), float(tangent[index]), float(tangent2[index])
            for x, y, z, color, name in ((0, 0, 0, "#2563eb", "目标侧局部界面（示意）"),
                                          (g, s, t, "#ea580c", "机器人侧局部界面（示意）")):
                traces.append(go.Mesh3d(x=[x]*4, y=[y-h, y+h, y+h, y-h], z=[z-h, z-h, z+h, z+h],
                                       i=[0, 0], j=[1, 2], k=[2, 3], color=color, opacity=0.35,
                                       name=name, hoverinfo="name"))
            box = np.array([[x, y, z] for x in (min(g, 0), 0) for y in (-h*.5, h*.5) for z in (-h*.5, h*.5)])
            traces.append(go.Mesh3d(x=box[:, 0], y=box[:, 1], z=box[:, 2],
                                     i=[0,0,4,4,0,0,2,2,0,0,1,1], j=[1,3,6,7,4,5,3,7,2,6,5,7],
                                     k=[3,2,7,5,5,1,7,6,6,4,7,3], color="#ef4444", opacity=0.2,
                                     name="等效压入量区域（非实体穿透）", hoverinfo="name"))
            traces.append(go.Scatter3d(x=[g/2], y=[min(0, s)-1.5*h], z=[0], mode="text",
                                     text=[f"{'间隙' if g >= 0 else '等效压入量'} {abs(g):.4f} mm"],
                                     textfont=dict(color=state_color, size=12), hoverinfo="skip"))
        return traces, dict(time=float(time[index]), stage=state, color=state_color,
                            gap=float(gap[index]), slip=float(slip[index]),
                            tangent1=float(tangent[index]), tangent2=float(tangent2[index]),
                            target_angle=float(angles["target"][frame_index]),
                            robot_angle=float(angles["robot"][frame_index]))

    if focus == "full":
        figure = make_subplots(rows=1, cols=1, specs=[[{"type": "scene"}]])
    else:
        figure = make_subplots(rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "scene"}]],
                               horizontal_spacing=0.06, column_widths=[0.62, 0.38],
                               subplot_titles=["三维接触点特写 · N / T₁ / T₂", f"两星姿态 · ×{rotation_gain}"])
    initial, _ = geometry(0)
    for trace_index, trace in enumerate(initial):
        figure.add_trace(trace, row=1, col=2 if focus == "collision" and 3 <= trace_index < 13 else 1)
    if focus == "collision":
        figure.add_trace(go.Scatter3d(x=gap[indices], y=tangent[indices], z=tangent2[indices], mode="lines",
                                   line=dict(color="#7c3aed", width=8), opacity=1,
                                   name="接触点三维轨迹", hovertemplate="N %{x:.4f} mm<br>T₁ %{y:.6f} mm<br>T₂ %{z:.6f} mm<extra>接触点轨迹</extra>"), row=1, col=1)
        def limits(values, floor):
            low, high = min(0, float(np.min(values))), max(0, float(np.max(values)))
            pad = max((high - low) * 0.12, floor)
            return [low - pad, high + pad]
        scene = dict(xaxis=dict(title="法向 N（mm）", range=limits(gap[indices], 0.5)),
                     yaxis=dict(title="切向 T₁（mm）", range=limits(np.r_[tangent[indices]-detail_half_height*2, tangent[indices]+detail_half_height*2], 0.002)),
                     zaxis=dict(title="切向 T₂（mm）", range=limits(np.r_[tangent2[indices]-detail_half_height*2, tangent2[indices]+detail_half_height*2], 0.002)),
                     aspectmode="cube", camera=dict(eye=dict(x=1.6, y=-1.8, z=1.3)))
        figure.update_layout(scene2=dict(xaxis=dict(range=[-1.2, 1.2], visible=False), yaxis=dict(range=[-0.6, 0.6], visible=False),
                     zaxis=dict(range=[-0.6, 0.6], visible=False), aspectmode="data",
                     camera=dict(eye=dict(x=0.3, y=-2.6, z=1.6)), uirevision="contact_pose"))
    else:
        bounds = []
        for body, size in (("target", 0.24), ("robot", 0.13)):
            positions = (motion[f"{body}_r"] - motion["target_r"])[indices]
            vertices = positions[:, None, :] + np.einsum("nij,kj->nki", rotations[body], corners * size * 1.8)
            endpoints = positions + np.einsum("nij,j->ni", rotations[body], record["inputs"][f"{body}_point_m"])
            bounds.extend([vertices.reshape(-1, 3), endpoints])
        bounds = np.vstack(bounds)
        low, high = bounds.min(axis=0) - 0.12, bounds.max(axis=0) + 0.12
        scene = {f"{axis}axis": dict(title=f"{axis}（m）", range=[low[i], high[i]], autorange=False)
                 for i, axis in enumerate("xyz")}
        # Freeze the physical scale, not merely axis limits: Plotly's data aspect
        # can recompute the 3D box proportions as animated trace extents change.
        spans = high - low
        scene.update(aspectmode="manual", aspectratio=dict(zip("xyz", spans / spans.max())),
                     camera=dict(eye=dict(x=0.6, y=-2.2, z=1.3), projection=dict(type="orthographic")))
    scene.update(uirevision=f"replay_{focus}")
    frames, metadata = [], []
    for n in range(len(indices)):
        traces, meta = geometry(n)
        for trace_index, trace in enumerate(traces):
            trace.update(scene="scene2" if focus == "collision" and 3 <= trace_index < 13 else "scene")
        frame_layout = None
        if focus == "full":
            # Keep user-selected viewing direction, but reassert fixed scale on every frame.
            frame_layout = dict(scene={key: value for key, value in scene.items() if key != "camera"})
        frames.append(go.Frame(name=str(n), data=traces, traces=list(range(len(traces))), layout=frame_layout))
        metadata.append(meta)
    figure.frames = frames
    figure.update_annotations(font=dict(size=12))
    figure.update_layout(scene=scene, height=450 if focus == "collision" else 480, template="plotly_white",
                         margin=dict(l=45 if focus == "collision" else 0, r=10, t=45, b=45), showlegend=False)
    figure.update_xaxes(tickfont=dict(size=10), title_font=dict(size=11))
    figure.update_yaxes(tickfont=dict(size=10), title_font=dict(size=11))
    return figure, metadata


def replay_html(motion, record, focus="full", rotation_gain=1, history=None):
    figure, metadata = replay_figure(motion, record, focus, rotation_gain)
    start, end = metadata[0]["time"], metadata[-1]["time"]
    jumps = [{"label": label, "index": int(np.argmin([abs(m["time"] - t) for m in metadata]))}
             for label, t, _ in replay_events(record) if t is not None and start <= t <= end]
    payload = json.dumps(dict(frames=metadata, jumps=jumps, speed=4 if focus == "full" else 1,
                              series=replay_series(history) if history is not None else []), allow_nan=False)
    controls = """<style>
    body{margin:0;font:14px system-ui,'Microsoft YaHei',sans-serif;color:#172b4d;background:#fff}
    .bar,.status{display:flex;align-items:center;gap:8px;flex-wrap:wrap;padding:10px 12px;background:#f1f5f9;border-radius:10px}
    button,select{border:1px solid #cbd5e1;background:white;padding:6px 10px;border-radius:6px;color:#172b4d;cursor:pointer}
    button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid #2563eb}
    #play{background:#2563eb;color:white;border-color:#2563eb} #status{font-weight:600}
    .readout{padding:8px 12px;font-size:12px;line-height:1.8;color:#475569;font-variant-numeric:tabular-nums}
    .timeline{display:flex;align-items:center;gap:8px;padding:4px 14px 10px}input[type=range]{flex:1;min-width:60px;accent-color:#2563eb}
    .replay-grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:12px}
    .replay-grid>div{min-width:0}#live-curves{height:510px}
    .curve-note{font-size:12px;color:#475569;padding:6px 12px;line-height:1.6}
    @media(max-width:950px){.replay-grid{grid-template-columns:minmax(0,1fr)}}
    </style><div class="bar">
    <button id="play">播放</button><button id="pause">暂停</button><button id="restart">重播</button>
    <button id="prev" aria-label="上一帧">◀ 帧</button><button id="next" aria-label="下一帧">帧 ▶</button>
    <label>速度 <select id="speed" aria-label="播放速度"></select></label><span id="jumps"></span>
    </div><div class="readout"><strong id="status"></strong><br><span id="numbers"></span></div>
    <div class="timeline"><span id="begin"></span><input id="seek" aria-label="仿真时间" type="range" min="0" step="1"><span id="end"></span></div>"""
    script = r"""
    const data=PAYLOAD, gd=document.getElementById('{plot_id}');
    const $=id=>document.getElementById(id), frames=data.frames;
    let curves=null, curveLayout=null;
    // One clock drives both the pose and all four instantaneous histories.
    function upperBound(a,t){let lo=0,hi=a.length;while(lo<hi){const m=(lo+hi)>>1;if(a[m]<=t)lo=m+1;else hi=m;}return lo;}
    if(data.series.length){
      const grid=document.createElement('div');grid.className='replay-grid';gd.parentNode.insertBefore(grid,gd);grid.append(gd);
      const side=document.createElement('div');grid.append(side);
      curves=document.createElement('div');curves.id='live-curves';side.append(curves);
      const note=document.createElement('div');note.className='curve-note';
      note.textContent='曲线随动画时间逐步展开，圆点为最近已记录值，虚线为播放时刻。切向位移为带符号的 T₁ 分量；压缩量取非负值。各图仅展示已有时程，接触记录结束后不外推。';side.append(note);
      curveLayout={height:510,margin:{l:55,r:18,t:65,b:40},paper_bgcolor:'#fff',plot_bgcolor:'#fff',
        font:{family:'system-ui, Microsoft YaHei',size:10,color:'#334155'},showlegend:false,annotations:[],shapes:[]};
      data.series.forEach((s,i)=>{
        const col=i%2,row=Math.floor(i/2),suffix=i?String(i+1):'',xd=col?[.60,1]:[0,.40],yd=row?[0,.36]:[.64,1];
        const finite=s.values.filter(v=>v!==null),low=finite.length?Math.min(0,...finite):0,high=finite.length?Math.max(0,...finite):1,pad=Math.max((high-low)*.10,.001);
        curveLayout['xaxis'+suffix]={domain:xd,anchor:'y'+suffix,range:s.time.length?[s.time[0],Math.max(s.time.at(-1),s.time[0]+.001)]:[frames[0].time,frames.at(-1).time],title:{text:'时间（s）'},gridcolor:'#e2e8f0',zeroline:false};
        curveLayout['yaxis'+suffix]={domain:yd,anchor:'x'+suffix,range:[low-pad,high+pad],title:{text:s.unit},gridcolor:'#e2e8f0',zerolinecolor:'#cbd5e1'};
        curveLayout.annotations.push({xref:'paper',yref:'paper',x:xd[0],y:yd[1],xanchor:'left',yanchor:'bottom',yshift:8,showarrow:false,
          text:'<b>'+s.title+'</b><br>'+s.field+(s.time.length?'':'<br>缺少时程数据'),font:{size:11}});
      });
      Plotly.Plots.resize(gd);
    }
    async function drawCurves(t){
      if(!curves)return;
      const traces=[],shapes=[];
      data.series.forEach((s,i)=>{
        const count=upperBound(s.time,t),suffix=i?String(i+1):'',axis={xaxis:'x'+suffix,yaxis:'y'+suffix};
        traces.push({...axis,x:s.time.slice(0,count),y:s.values.slice(0,count),mode:'lines',type:'scatter',connectgaps:false,
          line:{color:s.color,width:2},name:s.title,hovertemplate:'%{x:.4f} s<br>%{y:.5g} '+s.unit+'<extra>'+s.field+'</extra>'});
        const active=count>0&&t<=s.time.at(-1)&&s.values[count-1]!==null;
        traces.push({...axis,x:active?[s.time[count-1]]:[],y:active?[s.values[count-1]]:[],mode:'markers',type:'scatter',
          marker:{color:s.color,size:7},hoverinfo:'skip'});
        if(s.time.length&&t>=s.time[0]&&t<=s.time.at(-1))shapes.push({type:'line',xref:'x'+suffix,yref:'y'+suffix+' domain',x0:t,x1:t,y0:0,y1:1,line:{color:'#ef4444',width:1,dash:'dot'}});
      });
      await Plotly.react(curves,traces,{...curveLayout,shapes},{displayModeBar:false,responsive:true});
    }
    let index=0, playing=false, timer=null, ticket=0, chain=Promise.resolve();
    $('seek').max=frames.length-1;
    $('begin').textContent=frames[0].time.toFixed(3)+' s';
    $('end').textContent=frames.at(-1).time.toFixed(3)+' s';
    for(const value of [0.02,0.05,0.1,0.25,0.5,1,2,4,8]){
      const option=document.createElement('option');option.value=value;option.textContent=value+'×';$('speed').append(option);
    }
    $('speed').value=data.speed;
    function readout(){const f=frames[index];$('seek').value=index;
      $('status').textContent='t = '+f.time.toFixed(4)+' s · '+f.stage;$('status').style.color=f.color;
      $('numbers').textContent='法向间隙 '+f.gap.toFixed(4)+' mm · T₁ '+f.tangent1.toFixed(6)+' mm · T₂ '+f.tangent2.toFixed(6)+' mm · 切向合位移 '+f.slip.toFixed(6)+' mm · 真实转角：目标星 '+f.target_angle.toFixed(6)+'° / 机器人 '+f.robot_angle.toFixed(6)+'°';
    }
    function stop(){playing=false;clearTimeout(timer);ticket++;$('play').textContent='播放';}
    function show(n,token){chain=chain.catch(()=>{}).then(async()=>{
      if(token!==ticket)return;
      await Plotly.animate(gd,[String(n)],{mode:'immediate',frame:{duration:0,redraw:true},transition:{duration:0}});
      if(token===ticket){await drawCurves(frames[n].time);index=n;readout();}
    });return chain;}
    function seek(n){stop();show(Math.max(0,Math.min(frames.length-1,n)),ticket);}
    async function advance(token){
      if(!playing||token!==ticket)return;
      if(index>=frames.length-1){stop();return;}
      const next=index+1, delay=1000*(frames[next].time-frames[index].time)/Number($('speed').value), started=performance.now();
      timer=setTimeout(async()=>{if(!playing||token!==ticket)return;await show(next,token);advance(token);},Math.max(0,delay));
    }
    async function play(restart=false){stop();playing=true;$('play').textContent='播放中';const token=ticket;
      if(restart||index>=frames.length-1)await show(0,token);advance(token);
    }
    $('play').onclick=()=>play();$('pause').onclick=stop;$('restart').onclick=()=>play(true);
    $('prev').onclick=()=>seek(index-1);$('next').onclick=()=>seek(index+1);$('seek').oninput=()=>seek(Number($('seek').value));
    $('speed').onchange=()=>{if(playing)play();};
    for(const jump of data.jumps){const button=document.createElement('button');button.textContent=jump.label;button.onclick=()=>seek(jump.index);$('jumps').append(button);}
    readout();chain=drawCurves(frames[0].time);
    """.replace("PAYLOAD", payload)
    plot = figure.to_html(include_plotlyjs=True, full_html=False, auto_play=False, post_script=script,
                          config={"displaylogo": False, "responsive": True, "scrollZoom": False})
    return controls + plot
