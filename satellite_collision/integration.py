"""Accepted-step integration, directional end coordinates and event restarts."""

from dataclasses import dataclass
import numpy as np
from scipy.integrate import BDF, Radau
from scipy.optimize import brentq
from .dynamics import Model, S, P, A, D, SIZE
from .rotation import quat_normalize


@dataclass(frozen=True)
class Event:
    name: str
    time: float


def integrate(c):
    m = Model(c)
    t = c.start
    y = m.initial()
    limits = (c.max_stroke, c.max_pad)
    labels = ("stroke", "pad")
    power = 1 - c.mobility
    chart = [0, 0]
    events = []

    def log(name):
        events.append(Event(name, float(t)))
        if len(events) > 20000 or len(events) > 24 and t - events[-24].time < c.event_time_tol:
            raise RuntimeError(f"事件重复 t={t} {events[-5:]}")

    def state(z):
        x = z.copy()
        for i, L in enumerate(limits):
            k = S + i
            if chart[i]:
                rem = L * min(1.0, max(z[k], 0.0)) ** (1 / power)
                x[k] = L - rem if chart[i] > 0 else rem
            else:
                x[k] = min(L, z[k] if i == 0 and m.tc is not None else max(0.0, z[k]))
        if m.locked:
            x[P] = c.max_pad
        return x

    def calc(t, z):
        return m.evaluate(t, state(z))

    def rhs(time, z):
        v = calc(time, z)
        dx = v.dx
        for i, L in enumerate(limits):
            if chart[i]:
                # (2-35) extended through z=0 for locating the event only.
                dx[S + i] = (
                    -power * chart[i] * v.b.drive[i] / (L * (v.b.eta if i else c.buffer_damping))
                )
        if m.tc is not None and t < m.tc + c.attachment_time <= time:
            dx[38] = (v.va - v.vt) / c.attachment_time
        return dx

    def jacobian(time, z):
        # Limit differencing increments even for zero-sensitivity quaternion
        # columns. Accumulated energies and impulses do not feed back.
        base = rhs(time, z)
        J = np.zeros((SIZE, SIZE))
        for k in range(31):
            trial = z.copy()
            trial[k] += np.sqrt(np.finfo(float).eps) * max(abs(z[k]), 1e-4)
            J[:, k] = (rhs(time, trial) - base) / (trial[k] - z[k])
        return J

    v = calc(t, y)
    contact = v.g.gap < -1e-14 or abs(v.g.gap) <= 1e-14 and v.b.vn < 0
    m.free = not contact
    if contact:
        log("contact_start")
    if m.locked:
        log("pad_locked")
    since = None
    solver = None
    atol = np.full(SIZE, c.atol)
    if c.component_atol:
        atol[:31] = c.component_atol
    deadlines = {}
    while True:
        v = calc(t, y)
        if m.tc is None and c.enable_capture:
            if (
                since is None
                and contact
                and v.gate <= 0
                and not (events and events[-1].name == "gate_exit" and events[-1].time == t)
            ):
                since = t
                log("gate_enter")
            if since is not None and (not contact or v.gate > 1e-8):
                since = None
                log("gate_exit")
            if since is not None and (
                t >= since + c.capture_hold
                or (
                    events
                    and events[-1].name == "pad_locked"
                    and events[-1].time == t
                    and t > since
                    and t + c.event_time_tol >= since + c.capture_hold
                )
            ):
                m.tc = t
                m.rest = v.g.pos.copy()
                log("capture")
                deadlines = {
                    "valve_complete": t + c.valve_time,
                    "attachment_complete": t + c.attachment_time,
                }
                since = None
                if chart[0] < 0:
                    y = v.x.copy()
                    chart[0] = 0
                    if chart[1]:
                        y[P] = ((c.max_pad - v.x[P] if chart[1] > 0 else v.x[P]) / c.max_pad) ** power
                solver = None
                v = calc(t, y)
        for key, when in list(deadlines.items()):
            if t >= when:
                log(key)
                del deadlines[key]
                solver = None
        m.previous = v.b.u
        yield v, events, m
        if t >= c.end:
            return
        # Enter an end chart only while moving toward the corresponding end.
        for i, L in enumerate(limits):
            if chart[i] or i and m.locked:
                continue
            k = S + i
            if 0 <= y[k] < L and v.b.drive[i] > 1e-10:
                chart[i] = 1
                y[k] = ((L - y[k]) / L) ** power
                solver = None
            elif y[k] > 0 and (i or m.tc is None) and v.b.drive[i] < -1e-10:
                chart[i] = -1
                y[k] = (y[k] / L) ** power
                solver = None
        bound = min(c.end, *deadlines.values(), since + c.capture_hold if since is not None else c.end)
        if solver is None or solver.t_bound != bound:
            solver = (BDF if c.method == "BDF" else Radau)(
                rhs, t, y.copy(), bound, max_step=c.max_step, rtol=c.rtol, atol=atol, jac=jacobian
            )
        msg = solver.step()
        if solver.status == "failed":
            raise RuntimeError(f"{t}: {msg}")
        end = solver.t
        z = solver.y
        nxt = calc(end, z)
        hits = []

        def detect(name, left, right, signal):
            if left > 0 and right <= 0 or left == 0 and right < 0:
                interp = solver.dense_output()
                rt = (
                    t
                    if left == 0
                    else brentq(
                        lambda a: signal(a, interp(a)) if a != end else right, t, end, xtol=1e-14
                    )
                )
                hits.append((rt, name))

        if m.tc is None:
            side = -1 if contact else 1
            detect(
                "contact_end" if contact else "contact_start",
                max(0.0, side * v.g.gap),
                side * nxt.g.gap,
                lambda a, b: side * calc(a, b).g.gap if a != t else max(0.0, side * v.g.gap),
            )
            if contact and c.enable_capture:
                sign = 1 if since is None else -1
                detect(
                    "gate_enter" if sign == 1 else "gate_exit",
                    max(0.0, sign * v.gate),
                    sign * nxt.gate,
                    lambda a, b: sign * calc(a, b).gate if a != t else max(0.0, sign * v.gate),
                )
        for i, direction in enumerate(chart):
            k = S + i
            if direction:
                detect(
                    labels[i] + ("_upper" if direction > 0 else "_lower"), y[k], z[k], lambda a, b: b[k]
                )
                detect(
                    labels[i] + "_reverse",
                    direction * v.b.drive[i],
                    direction * nxt.b.drive[i],
                    lambda a, b: direction * calc(a, b).b.drive[i],
                )
            elif i == 0 and m.tc is not None and y[k] * z[k] < 0:
                sign = np.sign(y[k])
                detect("stroke_zero", abs(y[k]), sign * z[k], lambda a, b: sign * b[k])
        if end == bound and since is not None and chart[1] == 1 and z[P] > 0:
            speed = power * nxt.b.drive[1] / (c.max_pad * nxt.b.eta)
            if speed > 0 and z[P] <= speed * c.event_time_tol:
                hits.append((end, "pad_upper"))
        if not hits:
            for i, L in enumerate(limits):
                if not chart[i] and (
                    z[S + i] > L + c.constraint_tol
                    or (i or m.tc is None)
                    and z[S + i] < -c.constraint_tol
                ):
                    raise RuntimeError(f"行程越界 t={end}，请减小最大步长")
            t, y = end, z.copy()
            if solver.status == "finished":
                solver = None
            continue
        t = min(h[0] for h in hits)
        y = state(solver.dense_output()(t))
        chart = [0, 0]
        solver = None
        for when, name in sorted(hits):
            if when - t > c.event_time_tol:
                continue
            log(name)
            if name == "contact_start":
                contact = True
            if name == "contact_end":
                contact = False
            if name == "gate_enter":
                since = t
            if name == "gate_exit":
                since = None
            if name == "pad_upper":
                y[P] = c.max_pad
                m.locked = True
                log("pad_locked")
            if name == "pad_lower":
                y[P] = 0.0
            if name == "stroke_upper":
                y[S] = c.max_stroke
            if name in ("stroke_lower", "stroke_zero"):
                y[S] = 0.0
        m.free = not contact
        y[A], y[D] = quat_normalize(y[A]), quat_normalize(y[D])
