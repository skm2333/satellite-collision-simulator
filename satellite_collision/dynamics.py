"""Physical state (2-1), geometry, attachment and rigid body equations."""

from types import SimpleNamespace as NS
import numpy as np
from numpy.linalg import norm
from .rotation import normalize, quat_normalize, quat_to_rotm, quat_derivative
from .reference_config import inertia
from .series import branch

R, A, V, W, T, D, U, H = map(
    lambda p: slice(*p), [(0, 3), (3, 7), (7, 10), (10, 13), (13, 16), (16, 20), (20, 23), (23, 26)]
)
S, P, X = 26, 27, slice(28, 31)
POWER = ("surface", "pad", "buffer", "tangent", "slip", "decay", "attachment", "switch")
SIZE = 45


def cross(a, b):
    x, y, z = a
    l, m, n = b
    return np.array((y * n - z * m, z * l - x * n, x * m - y * l))


class Model:
    def __init__(self, c):
        self.c = c
        self.a = normalize(np.array(c.guide_axis))
        self.n = normalize(np.array(c.target_normal))
        self.jr, self.jt = inertia(c.robot_inertia), inertia(c.target_inertia)
        self.ir, self.it = np.linalg.inv(self.jr), np.linalg.inv(self.jt)
        self.tc = self.previous = None
        self.free = False
        self.locked = c.initial_pad == c.max_pad
        self.rest = np.zeros(3)

    def initial(self):
        c = self.c
        x = np.zeros(SIZE)
        x[A], x[D] = quat_normalize(np.array(c.robot_quaternion)), quat_normalize(
            np.array(c.target_quaternion)
        )
        x[T], x[V], x[U], x[W], x[H] = (
            c.target_position,
            c.robot_velocity,
            c.target_velocity,
            c.robot_omega,
            c.target_omega,
        )
        x[S], x[P], x[X] = c.initial_stroke, c.initial_pad, c.initial_tangent_deformation
        g = self.geometry(x)
        if abs(g.n @ x[X]) > 1e-12:
            raise ValueError("切向变形须在目标切平面内")
        off = np.array(c.initial_offset)
        x[R] = (
            c.robot_position
            if c.robot_position is not None
            else g.center - g.point + c.initial_gap * g.n + off - (off @ g.n) * g.n
        )
        return x

    def geometry(self, x):
        c = self.c
        r, t = quat_to_rotm(x[A]), quat_to_rotm(x[D])
        a, n = r @ self.a, t @ self.n
        wr, wt = r @ x[W], t @ x[H]
        point = x[R] + r @ c.robot_contact + (x[S] + x[P]) * a
        center = x[T] + t @ c.target_contact
        gap = n @ (point - center)
        ar = x[R] + r @ c.robot_anchor
        at = x[T] + t @ c.target_anchor

        def velocity(p):
            return x[V] - x[U] + cross(wr, p - x[R]) - cross(wt, p - x[T])

        return NS(
            r=r,
            t=t,
            a=a,
            n=n,
            wr=wr,
            wt=wt,
            point=point,
            center=center,
            gap=gap,
            offset=point - center - gap * n,
            V=velocity(point),
            ar=ar,
            at=at,
            pos=t.T @ (ar - at),
            rate=t.T @ velocity(ar),
        )

    def evaluate(self, time, x):
        c = self.c
        g = self.geometry(x)
        bond = self.tc is not None
        elapsed = max(time - self.tc, 0.0) if bond else 0.0
        B = 1.0 if bond and time >= self.tc + c.valve_time else min(elapsed / c.valve_time, 1.0)
        lam = (
            1.0
            if bond and time >= self.tc + c.attachment_time
            else min(elapsed / c.attachment_time, 1.0)
        )
        w = 1 - lam
        xi = x[X] - (x[X] @ g.n) * g.n
        s, q = x[S], x[P]
        gap = g.gap
        if self.free:
            g.gap = max(0.0, gap)
        try:
            b = branch(c, g, s, q, xi, self.locked, bond, B, w, self.previous)
        except RuntimeError as err:
            raise RuntimeError(f"{err} t={time}, x={x[:31].tolist()}") from err
        g.gap = gap
        err = g.pos - self.rest if bond else np.zeros(3)
        fa = -lam * (g.t @ (c.translation_stiffness * err + c.translation_damping * g.rate))
        # (2-43) target moment includes Fa × (ar-at).
        mr, mt = cross(g.point - x[R], b.fc), cross(g.point - x[T], -b.fc)
        ma = cross(g.ar - x[R], fa)
        mb = cross(g.at - x[T], -fa) + cross(fa, g.ar - g.at)
        dx = np.zeros(SIZE)
        dx[R], dx[T] = x[V], x[U]
        dx[V], dx[U] = (b.fc + fa) / c.robot_mass, -(b.fc + fa) / c.target_mass
        dx[A], dx[D] = quat_derivative(x[A], x[W]), quat_derivative(x[D], x[H])
        dx[W] = self.ir @ (g.r.T @ (mr + ma) - cross(x[W], self.jr @ x[W]))
        dx[H] = self.it @ (g.t.T @ (mt + mb) - cross(x[H], self.jt @ x[H]))
        dx[S], dx[P], dx[X] = b.ds, b.dq, cross(g.wt, xi) + b.ve
        # (2-49)–(2-55). Last channel is signed work, not dissipation.
        vt = c.tangent_stiffness * (xi @ xi) / 2
        va = c.translation_stiffness * (err @ err) / 2
        dx[31:39] = (
            c.normal_damping * (b.d * min(b.vn, 0.0) ** 2 + b.e * b.vn**2),
            b.drive[1] * b.dq,
            b.drive[0] * b.ds,
            w * c.tangent_damping * (b.ve @ b.ve) if b.active else 0.0,
            w * b.L * norm(b.slip),
            0.0 if b.active else w * 2 * vt / c.tangent_decay,
            lam * c.translation_damping * (g.rate @ g.rate),
            (va - vt) / c.attachment_time if bond and time < self.tc + c.attachment_time else 0.0,
        )
        dx[39:42], dx[42:45] = b.fc, fa
        gate = (
            max(
                norm(b.rel) / c.capture_speed,
                norm(g.offset) / c.capture_offset,
                2 + g.gap / c.capture_depth,
            )
            - 1
        )
        return NS(
            time=time,
            x=x,
            g=g,
            b=b,
            dx=dx,
            fa=fa,
            mr=mr,
            mt=mt,
            ma=ma,
            mb=mb,
            gate=gate,
            err=err,
            B=B,
            lam=lam,
            vt=vt,
            va=va,
            xi=xi,
            bond=bond,
            locked=self.locked,
        )
