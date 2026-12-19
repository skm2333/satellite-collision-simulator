"""Instantaneous interface and massless serial branch, (2-18)–(2-36)."""

import numpy as np
from scipy.optimize import brentq
from types import SimpleNamespace as NS


def root(fun, certified, previous, c):
    f0 = fun(0.0)
    if certified and abs(f0) < c.residual_tol * 0.01:
        return 0.0
    h = max(abs(f0) * 2, 1e-6)
    for _ in range(80):
        if fun(-h) <= 0 <= fun(h):
            break
        h *= 2
    else:
        raise RuntimeError("串联残差无法括根")

    def solve(a, b):
        r = brentq(fun, a, b, xtol=c.root_tol)
        if abs(fun(r)) > c.residual_tol:
            r = brentq(fun, a, b, xtol=1e-16)
        return r

    if certified:
        return solve(-h, h)
    # Numerical branch survey, including the neighbourhood of the accepted root.
    span = np.geomspace(max(c.root_tol, 1e-15), h * 8, 96)
    mid = previous or 0.0
    grid = np.unique(np.r_[np.linspace(-8 * h, 8 * h, 257), mid, mid - span, mid + span])
    vals = [fun(z) for z in grid]
    candidates = [solve(a, b) for a, b, l, r in zip(grid, grid[1:], vals, vals[1:]) if l * r < 0]
    candidates.extend(a for a, l in zip(grid, vals) if l == 0)
    candidates.sort(key=lambda x: abs(x - mid))
    if (
        not candidates
        or len(candidates) > 1
        and (
            previous is None
            or abs(abs(candidates[0] - mid) - abs(candidates[1] - mid)) <= c.residual_tol
        )
    ):
        raise RuntimeError(f"分支不明，候选根与残差 {[(float(u),float(fun(u))) for u in candidates]}")
    return candidates[0]


def branch(c, g, s, q, xi, locked, bond, B, w, previous):
    d = max(-g.gap, 0.0) ** c.normal_exponent
    e = max(g.gap, 0.0) ** c.normal_exponent if bond else 0.0
    cg = g.n @ g.a
    at = g.a - cg * g.n
    vn0 = g.n @ g.V
    vt0 = g.V - vn0 * g.n
    trial0 = -c.tangent_stiffness * xi - c.tangent_damping * vt0
    slope = -c.tangent_damping * at
    fs = c.buffer_stiffness * s
    fq = c.pad_stiffness * q**c.pad_exponent
    eta = c.pad_base + c.pad_damping * q**c.pad_exponent
    m = c.mobility
    qp, qm = (0.0, 0.0) if locked else ((1 - q / c.max_pad) ** m, (q / c.max_pad) ** m)
    sp = (1 - max(s, 0.0) / c.max_stroke) ** m
    sm = B + (1 - B) * (max(s, 0.0) / c.max_stroke) ** m

    def evaluate(u, full=False):
        vn = vn0 + cg * u
        N = d * (c.normal_stiffness + c.normal_damping * max(-vn, 0.0))
        F = N - e * (c.normal_stiffness + c.normal_damping * vn)
        trial = trial0 + slope * u
        mag = (trial @ trial) ** 0.5
        L = c.friction * N
        ft = trial if mag <= L else trial * (L / mag)
        Q = cg * F + w * (at @ ft)
        ds = (sp if Q > fs else sm) * (Q - fs) / c.buffer_damping
        dq = (qp if Q > fq else qm) * (Q - fq) / eta
        res = u - ds - dq
        if not full:
            return res
        if abs(res) > c.residual_tol:
            raise RuntimeError(f"速率残差 {res} m/s")
        vt = vt0 + u * at
        active = N > 0 and w > 0
        slip = (ft - trial) / c.tangent_damping if active else np.zeros(3)
        ve = vt - slip if active else -xi / c.tangent_decay
        return NS(
            u=u,
            Q=Q,
            ds=ds,
            dq=dq,
            F=F,
            N=N,
            fc=F * g.n + w * ft,
            ff=w * ft,
            slip=slip,
            ve=ve,
            rel=g.V + u * g.a,
            vn=vn,
            vt=vt,
            active=active,
            L=L,
            d=d,
            e=e,
            eta=eta,
            drive=(Q - fs, Q - fq),
            res=res,
            certified=cert,
        )

    cert = (max(sp, sm) / c.buffer_damping + max(qp, qm) / eta) * c.normal_damping * d * abs(cg) * max(
        w * c.friction * np.linalg.norm(at) - abs(cg), 0
    ) < 1
    u = -evaluate(0.0) if not (d or e) else root(evaluate, cert, previous, c)
    return evaluate(u, True)
