"""Metrics on accepted steps; interval ownership follows the state at the left end."""

import numpy as np
from scipy.spatial.transform import Rotation


def evaluate(result):
    h = result.history
    t = h.time_s.to_numpy()
    dt = np.diff(t)
    contact = (h.phase == "C").to_numpy()
    collision = contact | np.r_[False, contact[:-1]]
    c = h.loc[collision]
    events = {}
    for e in result.events:
        events.setdefault(e.name, e.time)

    def integral(s, mask):
        y = s.to_numpy()
        return 500 * np.sum((y[1:] + y[:-1]) * dt * mask[:-1])

    def vec(key, axes="xyz"):
        return h[[key + "_" + i for i in axes]].to_numpy()

    def norm(x):
        return np.linalg.norm(x, axis=-1)

    impulses = np.diff(vec("contact_impulse_ns"), axis=0)
    omega = Rotation.from_quat(h[["target_q" + a for a in "xyzw"]].to_numpy()).apply(
        vec("target_spin_radps")
    )
    tc = events.get("capture", np.nan)
    touch = events.get("contact_start", np.nan)
    join = events.get("attachment_complete", np.nan)
    peak = h.stroke_m.max()
    limits = sum(e.name == "stroke_upper" for e in result.events)
    state = (
        "已捕获"
        if np.isfinite(tc)
        else "终点仍接触" if contact[-1] else "已分离" if np.isfinite(touch) else "无接触"
    )
    stability = result.stability
    out = {
        "接触结果": state,
        "捕获": int(np.isfinite(tc)),
        "进入连接保持": int(np.isfinite(join)),
        "稳定连接": int(stability.stable),
        "稳定连接时刻 s": stability.stable_time_s if stability.stable else np.nan,
        "末段连续达标时长 s": stability.final_duration_s,
        "捕获历时 s": tc - touch,
        "首次分离 s": events.get("contact_end", np.nan),
        "首次触限 s": events.get("stroke_upper", np.nan),
        "回程过渡完成 s": events.get("valve_complete", np.nan),
        "垫锁止 s": events.get("pad_locked", np.nan),
        "碰撞压力峰值 N": c.compression_n.max(),
        "碰撞切向力峰值 N": c.tangent_force_n.max(),
        "碰撞力矩峰值 N·m": norm(vec("target_contact_nm")[collision]).max(initial=0),
        "碰撞冲量模 N·s": norm(impulses[contact[:-1]].sum(axis=0)),
        "捕获前切向运动 mm": integral(h.tangent_speed_mps, contact),
        "捕获前实际滑移 mm": integral(h.slip_mps, contact),
        "累计实际滑移 mm": integral(h.slip_mps, np.ones(len(t), bool)),
        "轴向载荷最大 N": h.axial_n.max(),
        "轴向载荷最小 N": h.axial_n.min(),
        "行程利用率 %": 100 * peak / result.config.max_stroke,
        "剩余行程 mm": 1000 * (result.config.max_stroke - peak),
        "上限触发次数": limits,
        "触限反力峰值 N": h.stroke_reaction_n.clip(lower=0).max(),
        "最大拉伸 mm": 1000 * h.extension_m.max(),
        "最大回程速率 m/s": max(0, -h.stroke_rate_mps.min()),
        "垫速率峰值 m/s": h.pad_rate_mps.abs().max(),
        "目标星角速度变化峰值 rad/s": norm(omega - omega[0]).max(),
        "相对姿态变化峰值 rad": h.relative_angle_rad.max(),
        "最大约束功率 W": h.constraint_power_w.abs().max(),
        "最大轴向平衡残差 N": h[["pad_balance_n", "stroke_balance_n"]].abs().max().max(),
        "耗散 J": h.dissipated_energy_j.iloc[-1],
    }
    for event, tag in [("contact_start", "初触"), ("capture", "捕获"), ("contact_end", "分离")]:
        if event in events:
            at = h.iloc[np.abs(t - events[event]).argmin()]
            out[tag + "间隙 mm"] = 1000 * at.gap_m
            out[tag + "切向偏差 mm"] = 1000 * at.tangent_offset_m
            out[tag + "切向速率 m/s"] = at.tangent_speed_mps
            out[tag + "法向速度 m/s"] = at.normal_speed_mps
    for key in ("surface", "pad", "buffer", "tangent", "slip", "decay", "attachment", "switch"):
        out[key + " J"] = h[key + "_integral_j"].iloc[-1]
    for phase in "EH":
        part = h[h.phase == phase]
        out[phase + " 总力峰值 N"] = part.total_force_n.max()
        out[phase + " 目标星力矩峰值 N·m"] = part.target_moment_nm.max()
        out[phase + " 连接力峰值 N"] = part.connection_force_n.max()
    window = h[(h.time_s >= join) & (h.time_s <= join + 1) & (t[-1] >= join + 1)]
    out["接入后首秒锚点误差峰值 mm"] = 1000 * window.position_error_m.max()
    out["接入后首秒相对角速率峰值 rad/s"] = window.relative_spin_radps.max()
    return out
