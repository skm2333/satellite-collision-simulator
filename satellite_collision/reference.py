"""v3.5 reference API, diagnostics and CLI."""

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from scipy.spatial.transform import Rotation
import numpy as np
import pandas as pd
from .reference_config import ReferenceConfig, MODEL_REVISION
from .integration import integrate
from .dynamics import R, A, V, W, T, D, U, H, S, P, POWER, cross, norm, quat_normalize


@dataclass(frozen=True)
class Stability:
    stable: bool
    stable_time_s: float | None
    final_duration_s: float


def assess_stability(h, c):
    """Section 2.8.3, eq. (2-47a). Only the final run of accepted H samples counts."""
    ok = (
        h.phase.eq("H")
        & (h.normal_error_m.abs() <= c.stable_normal_tol)
        & (h.tangent_error_m <= c.stable_tangent_tol)
        & (h.error_rate_mps <= c.stable_speed_tol)
        & (h.relative_spin_radps <= c.stable_spin_tol)
    ).to_numpy()
    if not ok[-1]:
        return Stability(False, None, 0.0)
    outside = np.flatnonzero(~ok)
    first = int(outside[-1] + 1) if outside.size else 0
    start = float(h.time_s.iloc[first])
    end = float(h.time_s.iloc[-1])
    duration = end - start
    stable = duration >= c.stable_duration
    return Stability(stable, start if stable else None, duration)


@dataclass
class ReferenceResult:
    config: ReferenceConfig
    history: pd.DataFrame
    events: tuple
    status: str

    @property
    def stability(self):
        return assess_stability(self.history, self.config)

    def uniform(self):
        h = self.history
        c = self.config
        times = np.arange(c.start, c.end, c.output_step)
        times = np.r_[times[times < c.end - 1e-13], c.end]
        out = {}
        for k, s in h.items():
            if k in ("phase", "locked", "bonded", "certified"):
                out[k] = s.to_numpy()[h.time_s.searchsorted(times, side="right") - 1]
            else:
                out[k] = np.interp(times, h.time_s, s)
        df = pd.DataFrame(out)
        for name in ("robot", "target"):
            cols = [name + "_q" + a for a in "wxyz"]
            df[cols] = df[cols].div(norm(df[cols], axis=1), axis=0)
        return df


def diagnostic(v, m):
    c = m.c
    x, g, b = v.x, v.g, v.b
    pr, pt = c.robot_mass * x[V], c.target_mass * x[U]
    jr, jt = m.jr @ x[W], m.jt @ x[H]
    angular = cross(x[R], pr) + cross(x[T], pt) + g.r @ jr + g.t @ jt
    kinetic = ((pr @ x[V]) / 2, (jr @ x[W]) / 2, (pt @ x[U]) / 2, (jt @ x[H]) / 2)
    energy = dict(
        kinetic_j=sum(kinetic),
        surface_j=c.normal_stiffness * (b.d + b.e) * abs(g.gap) / (1 + c.normal_exponent),
        pad_j=c.pad_stiffness * x[P] ** (1 + c.pad_exponent) / (1 + c.pad_exponent),
        buffer_j=c.buffer_stiffness * x[S] ** 2 / 2,
        tangent_j=(1 - v.lam) * v.vt,
        attachment_j=v.lam * v.va,
    )
    en = v.err @ m.n
    et = norm(v.err - en * m.n)
    spin = g.wr - g.wt
    rate = norm(g.rate)
    phase = ("H" if v.lam >= 1 else "E") if v.bond else ("A" if m.free else "C")
    row = dict(
        time_s=v.time,
        phase=phase,
        bonded=v.bond,
        locked=v.locked,
        B=v.B,
        connection_weight=v.lam,
        friction_weight=1 - v.lam,
        gap_m=g.gap,
        penetration_m=max(-g.gap, 0.0),
        extension_m=max(g.gap, 0.0) if v.bond else 0.0,
        stroke_m=x[S],
        pad_m=x[P],
        stroke_rate_mps=b.ds,
        pad_rate_mps=b.dq,
        total_rate_mps=b.u,
        root_residual_mps=b.res,
        certified=bool(b.certified),
        pad_reaction_n=b.drive[1] if b.dq == 0 else 0.0,
        stroke_reaction_n=b.drive[0] if b.ds == 0 else 0.0,
        guide_projection=g.n @ g.a,
        pad_elastic_n=b.Q - b.drive[1],
        pad_damping_n=b.drive[1] if b.dq != 0 else 0.0,
        stroke_elastic_n=b.Q - b.drive[0],
        stroke_damping_n=b.drive[0] if b.ds != 0 else 0.0,
        axial_n=b.Q,
        normal_force_n=b.F,
        compression_n=b.N,
        tangent_force_n=norm(b.ff),
        contact_force_n=norm(b.fc),
        connection_force_n=norm(v.fa),
        total_force_n=norm(b.fc + v.fa),
        slip_mps=norm(b.slip),
        tangent_speed_mps=norm(b.vt),
        normal_speed_mps=b.vn,
        local_speed_mps=norm(b.rel),
        tangent_offset_m=norm(g.offset),
        normal_error_m=en,
        tangent_error_m=et,
        position_error_m=norm(v.err),
        error_rate_mps=rate if v.bond else np.nan,
        relative_spin_radps=norm(spin),
        robot_moment_nm=norm(v.mr + v.ma),
        target_moment_nm=norm(v.mt + v.mb),
        mechanical_energy_j=sum(energy.values()),
        dissipated_energy_j=sum(x[31:38]),
        **energy
    )
    for name, val in zip(
        ("robot_linear", "robot_rotation", "target_linear", "target_rotation"), kinetic
    ):
        row[name + "_j"] = val
    for i, key in enumerate(POWER, 31):
        row[key + "_power_w"] = v.dx[i]
        row[key + "_integral_j"] = x[i]
    for key, vec in dict(
        robot_position_m=x[R],
        target_position_m=x[T],
        robot_velocity_mps=x[V],
        target_velocity_mps=x[U],
        robot_spin_radps=x[W],
        target_spin_radps=x[H],
        momentum=pr + pt,
        angular=angular,
        contact_point_m=g.point,
        target_surface_m=g.center,
        robot_anchor_m=g.ar,
        target_anchor_m=g.at,
        normal=g.n,
        guide=g.a,
        contact_force_n=b.fc,
        connection_force_n=v.fa,
        total_force_n=b.fc + v.fa,
        relative_velocity_mps=b.rel,
        contact_impulse_ns=x[39:42],
        connection_impulse_ns=x[42:],
        total_impulse_ns=x[39:42] + x[42:],
        robot_contact_nm=v.mr,
        target_contact_nm=v.mt,
        robot_connection_nm=v.ma,
        target_connection_nm=v.mb,
        tangent_force_n=b.ff,
        slip_mps=b.slip,
        tangent_deformation_m=v.xi,
        anchor_error_m=v.err,
        relative_position_m=g.t.T @ (x[R] - x[T]),
        relative_spin_radps=spin,
    ).items():
        row.update(zip([key + "_" + a for a in "xyz"], vec))
    for key, sl in [("robot", A), ("target", D)]:
        row.update(zip([key + "_q" + a for a in "wxyz"], quat_normalize(x[sl])))
    return row


def run_reference(config=None):
    c = config or ReferenceConfig()
    rows = []
    for v, events, m in integrate(c):
        rows.append(diagnostic(v, m))
    h = pd.DataFrame(rows).drop_duplicates("time_s", keep="last").reset_index(drop=True)
    h["energy_balance_j"] = (
        h.mechanical_energy_j - h.mechanical_energy_j[0] + h.dissipated_energy_j - h.switch_integral_j
    )
    for key, col in [("momentum", "linear_balance_kgmps"), ("angular", "angular_balance_nms")]:
        a = h[[key + "_" + i for i in "xyz"]].to_numpy()
        h[col] = norm(a - a[0], axis=1)

    def rotation(name):
        return Rotation.from_quat(h[[name + "_q" + a for a in "xyzw"]].to_numpy())

    relative = rotation("target").inv() * rotation("robot")
    rotvec = (relative * relative[0].inv()).as_rotvec()
    for i, axis in enumerate("xyz"):
        h["relative_rotation_rad_" + axis] = rotvec[:, i]
    h["relative_angle_rad"] = norm(rotvec, axis=1)
    h["constraint_power_w"] = (
        h.pad_reaction_n * h.pad_rate_mps + h.stroke_reaction_n * h.stroke_rate_mps
    )
    h["stroke_balance_n"] = h.axial_n - h.stroke_elastic_n - h.stroke_damping_n - h.stroke_reaction_n
    h["pad_balance_n"] = h.axial_n - h.pad_elastic_n - h.pad_damping_n - h.pad_reaction_n
    status = {"E": "engaging", "H": "connected"}.get(h.phase.iloc[-1], "not_captured")
    return ReferenceResult(c, h, tuple(sorted(events, key=lambda e: e.time)), status)


def load_config(data):
    if data.get("model") != "v3.5" or data.get("model_revision") != MODEL_REVISION:
        raise ValueError("仅支持当前 v3.5 的 case.json")
    return ReferenceConfig(**data["config"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--method", choices=("BDF", "Radau"))
    parser.add_argument("--duration", type=float)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--zip", type=Path)
    parser.add_argument("--angle-deg", type=float)
    args = parser.parse_args()
    c = (
        load_config(json.loads(args.config.read_text(encoding="utf-8-sig")))
        if args.config
        else ReferenceConfig()
    )
    params = asdict(c)
    if args.duration is not None:
        params["end"] = c.start + args.duration
    if args.method:
        params["method"] = args.method
    if args.angle_deg is not None:
        a = np.deg2rad(args.angle_deg)
        params["target_normal"] = (-np.cos(a), -np.sin(a), 0.0)
    r = run_reference(ReferenceConfig(**params))
    if args.csv:
        r.history.to_csv(args.csv, index=False)
    if args.zip:
        from results import Case, case_archive

        args.zip.write_bytes(case_archive([Case("CLI", {}, r)], params))
    print(
        json.dumps(
            dict(
                model_revision=MODEL_REVISION,
                status=r.status,
                stability=asdict(r.stability),
                events=[asdict(e) for e in r.events],
                peak_n=r.history.contact_force_n.max(),
                energy_error_j=r.history.energy_balance_j.abs().max(),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
