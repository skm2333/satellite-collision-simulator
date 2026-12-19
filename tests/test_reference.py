from unittest import TestCase
from dataclasses import replace
from io import BytesIO
from zipfile import ZipFile
import json
import numpy as np
from case_inputs import CAP, BASELINE, build_config, PRESETS
from satellite_collision.reference import ReferenceConfig, run_reference, load_config
from satellite_collision.dynamics import Model
from satellite_collision.series import root
from results import case_archive, Case


class PhysicsTests(TestCase):
    def test_geometry(self):
        c = ReferenceConfig(
            initial_pad=0.001,
            initial_stroke=0.002,
            robot_position=None,
            initial_offset=(0, 0.002, 0),
            target_omega=(0, 0, 0.02),
            robot_omega=(0, 0.01, 0),
            robot_inertia=((1, 0.1, 0), (0.1, 2, 0), (0, 0, 3)),
        )
        m = Model(c)
        x = m.initial()
        v = m.evaluate(0, x)
        self.assertAlmostEqual(v.g.gap, 0.05)
        self.assertAlmostEqual(np.linalg.norm(v.g.offset), 0.002)
        self.assertAlmostEqual((m.geometry(x + 1e-7 * v.dx).gap - v.g.gap) / 1e-7, v.b.vn, places=6)
        with self.assertRaises(ValueError):
            replace(c, target_inertia=(1, -1, 2))

    def test_branch(self):
        f = lambda u: u * (u - 1) * (u + 1)
        with self.assertRaises(RuntimeError):
            root(f, False, None, ReferenceConfig())
        self.assertAlmostEqual(root(f, False, 0.9, ReferenceConfig()), 1)

    def test_baseline(self):
        r = run_reference(ReferenceConfig(end=0.95))
        h = r.history
        ev = {e.name: e.time for e in r.events}
        self.assertAlmostEqual(ev["contact_start"], 1 / 6, places=8)
        self.assertLess(ev["pad_locked"], ev["contact_end"])
        self.assertEqual(r.status, "not_captured")
        self.assertTrue(h.loc[h.locked, "pad_m"].eq(0.005).all())
        self.assertLess(h.robot_moment_nm.max(), 1e-12)
        self.assertLess(h.energy_balance_j.abs().max(), 1e-5)
        self.assertLess(h.root_residual_mps.abs().max(), 1e-10)
        self.assertTrue(h.time_s.is_monotonic_increasing)
        self.assertAlmostEqual(h.stroke_m.max(), 0.04797, places=4)

    def test_endstop(self):
        r = run_reference(ReferenceConfig(end=0.55, max_stroke=0.01))
        h = r.history
        self.assertGreater(h.stroke_reaction_n.max(), 0)
        self.assertLessEqual(h.stroke_m.max(), 0.01)
        self.assertLess(h.stroke_m.iloc[-1], 0.01)
        self.assertEqual((h.stroke_reaction_n * h.stroke_rate_mps).abs().max(), 0)

    def test_oblique(self):
        r = run_reference(build_config(dict(BASELINE, end=0.4), dict(yaw=15)))
        h = r.history
        self.assertGreater(h.slip_power_w.max(), 0)
        self.assertLess((h.tangent_force_n - 0.35 * h.compression_n).max(), 1e-9)
        self.assertLess(h.angular_balance_nms.max(), 1e-6)
        self.assertLess(h.linear_balance_kgmps.max(), 1e-9)
        self.assertLess(h.energy_balance_j.abs().max(), 1e-5)

    def test_capture(self):
        for tv in (0.01, 0.05, 0.08):
            c = ReferenceConfig(
                **CAP,
                valve_time=tv,
                attachment_time=0.05,
                end=0.4,
                stable_hold=0.05,
                target_anchor=(-1.8, 0.02, 0),
                robot_anchor=(0.05, 0.01, 0),
                target_omega=(0, 0, 0.001)
            )
            r = run_reference(c)
            ev = {e.name: e.time for e in r.events}
            self.assertAlmostEqual(ev["capture"] - ev["gate_enter"], c.capture_hold)
            self.assertAlmostEqual(ev["valve_complete"] - ev["capture"], tv)
            self.assertAlmostEqual(ev["attachment_complete"] - ev["capture"], 0.05)
            h = r.history
            self.assertTrue(h.energy_balance_j.notna().all())
            self.assertLess(h.energy_balance_j.abs().max(), 2e-5)
            self.assertLess(h.angular_balance_nms.max(), 1e-6)
            self.assertGreater(h[h.phase == "H"].contact_force_n.max(), 0)
            self.assertLess(h[h.phase == "H"].tangent_force_n.max(), 1e-12)

    def test_unload_and_return(self):
        c = ReferenceConfig(
            initial_pad=0.005,
            robot_position=None,
            initial_gap=-0.00001,
            initial_stroke=0.02,
            robot_velocity=(0.0, 0.0, 0.0),
            capture_speed=1.0,
            capture_depth=1e-7,
            capture_hold=0.00002,
            end=0.01,
        )
        r = run_reference(c)
        self.assertTrue(r.history.locked.all())
        self.assertTrue(r.history.bonded.any())
        self.assertLess(r.history.stroke_rate_mps.min(), 0)

    def test_interrupted(self):
        c = build_config(dict(BASELINE, end=0.95), PRESETS["附着与连接"]["保持中断"])
        r = run_reference(c)
        self.assertIn("gate_exit", [e.name for e in r.events])
        self.assertFalse(r.history.bonded.any())

    def test_archive(self):
        c = ReferenceConfig(end=0.195, method="Radau")
        r = run_reference(c)
        with ZipFile(
            BytesIO(case_archive([Case("a", {}, r), Case("b", {}, error="invalid")], BASELINE))
        ) as z:
            data = json.loads(z.read("case_01/case.json"))
            self.assertIn("case_01/uniform.csv", z.namelist())
            self.assertEqual(c, load_config(data))
            np.testing.assert_allclose(
                run_reference(load_config(data)).history.stroke_m, r.history.stroke_m
            )
            with self.assertRaises(ValueError):
                load_config(dict(data, model="v3"))

    def test_recontact(self):
        r = run_reference(
            ReferenceConfig(
                robot_position=(-1.849, 0, 0),
                robot_velocity=(0, 0, 0),
                robot_omega=(0, 0, 15),
                normal_stiffness=5.0,
                normal_damping=0.0,
                friction=0.0,
                enable_capture=False,
                end=0.43,
            )
        )
        self.assertEqual(
            [e.name for e in r.events if e.name.startswith("contact")],
            ["contact_start", "contact_end", "contact_start"],
        )

    def test_simultaneous(self):
        params = dict(CAP, capture_hold=0.1961938412109 - 0.166700763334, event_time_tol=1e-8, end=0.23)
        r = run_reference(ReferenceConfig(**params))
        times = {e.name: e.time for e in r.events}
        self.assertEqual(times["capture"], times["pad_locked"])
        self.assertTrue(r.history.iloc[-1].locked)

    def test_tension_negative_stroke(self):
        r = run_reference(ReferenceConfig(**CAP, end=1.2))
        self.assertGreater(r.history.extension_m.max(), 0.0)
        self.assertLess(r.history.stroke_m.min(), 0.0)
        self.assertLess(r.history.energy_balance_j.abs().max(), 1e-5)
