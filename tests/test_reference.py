from unittest import TestCase
from dataclasses import replace
from io import BytesIO
from zipfile import ZipFile
import json
import numpy as np
from case_inputs import BASELINE, build_config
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
        r = run_reference(ReferenceConfig(end=0.95, enable_capture=False))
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

    def test_engaging(self):
        r = run_reference(ReferenceConfig(end=0.4))
        self.assertEqual(r.status, "engaging")
        self.assertEqual(r.history.phase.iloc[-1], "E")

    def test_capture(self):
        for tv in (0.01, 0.05, 0.08):
            c = ReferenceConfig(
                valve_time=tv,
                attachment_time=0.05,
                end=0.55,
                target_anchor=(-1.8, 0.02, 0),
                robot_anchor=(0.05, 0.01, 0),
                target_omega=(0, 0, 0.001)
            )
            r = run_reference(c)
            ev = {e.name: e.time for e in r.events}
            self.assertEqual(r.status, "connected")
            self.assertEqual(r.history.phase.iloc[-1], "H")
            self.assertEqual(ev["capture"], ev["normal_zero"])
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
            end=0.01,
        )
        r = run_reference(c)
        self.assertTrue(r.history.locked.all())
        self.assertTrue(r.history.bonded.any())
        self.assertLess(r.history.stroke_rate_mps.min(), 0)

    def test_strict_tangent_limit(self):
        c = build_config(dict(BASELINE, end=0.45), {"yaw": 10})
        r = run_reference(c)
        tc = next(e.time for e in r.events if e.name == "capture")
        speed = r.history.loc[r.history.time_s == tc, "tangent_speed_mps"].item()
        self.assertTrue(0 < speed < 0.01)
        rejected = run_reference(replace(c, capture_tangent_speed=speed))
        self.assertIn("capture_rejected", [e.name for e in rejected.events])
        self.assertFalse(rejected.history.bonded.any())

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

    def test_interface_crossing(self):
        r = run_reference(ReferenceConfig(end=0.45, initial_offset=(0, 0.02, 0), robot_position=None))
        tc = next(e.time for e in r.events if e.name == "capture")
        h = r.history
        i = h.index[h.time_s == tc][0]
        self.assertAlmostEqual(tc, 0.3837, places=3)
        self.assertLess(h.normal_speed_mps[i-1], 0)
        self.assertAlmostEqual(h.normal_speed_mps[i], 0, places=9)
        self.assertGreater(h.normal_speed_mps[i+1], 0)
        self.assertLess(h.gap_m[i], 0)
        self.assertGreater(h.tangent_offset_m[i], 0.008)

    def test_stationary_surface_has_no_crossing(self):
        c = ReferenceConfig(robot_position=None, initial_gap=0, robot_velocity=(0,0,0), end=0.01)
        self.assertFalse(run_reference(c).history.bonded.any())

    def test_tension_negative_stroke(self):
        r = run_reference(ReferenceConfig(max_stroke=0.01, end=1.2))
        self.assertGreater(r.history.extension_m.max(), 0.0)
        self.assertLess(r.history.stroke_m.min(), 0.0)
        self.assertLess(r.history.energy_balance_j.abs().max(), 1e-5)
