import unittest
from dataclasses import replace
from io import BytesIO
import json
import zipfile

import pandas as pd

from results import Case, case_archive, summary
from satellite_collision.reference import ReferenceConfig, assess_stability, run_reference


class StabilityTests(unittest.TestCase):
    def setUp(self):
        self.c = c = ReferenceConfig()
        self.h = pd.DataFrame(dict(
            time_s=[0., .75, 1., 1.6, 2.], phase=list("EHHHH"),
            normal_error_m=-c.stable_normal_tol,
            tangent_error_m=c.stable_tangent_tol,
            error_rate_mps=c.stable_speed_tol,
            relative_spin_radps=c.stable_spin_tol,
        ))

    def test_thresholds_and_duration_inclusive(self):
        self.h.loc[1, "normal_error_m"] = -.002
        s = assess_stability(self.h, self.c)
        self.assertTrue(s.stable)
        self.assertEqual(s.stable_time_s, 1.)
        self.assertEqual(s.final_duration_s, 1.)

    def test_each_violation_at_end(self):
        for key in self.h.columns[2:]:
            with self.subTest(key=key):
                h = self.h.copy()
                h.loc[4, key] *= 1.01
                s = assess_stability(h, self.c)
                self.assertFalse(s.stable)
                self.assertIsNone(s.stable_time_s)
                self.assertEqual(s.final_duration_s, 0)

    def test_final_run_only(self):
        self.h.loc[2, "error_rate_mps"] = .01
        s = assess_stability(self.h, self.c)
        self.assertFalse(s.stable)
        self.assertAlmostEqual(s.final_duration_s, .4)
        self.assertIsNone(s.stable_time_s)

    def test_only_h_counts(self):
        self.assertEqual(assess_stability(self.h, self.c).stable_time_s, .75)
        self.h.phase = list("ACEEE")
        self.assertFalse(assess_stability(self.h, self.c).stable)
        with self.assertRaises(ValueError):
            replace(self.c, stable_duration=0)

    def test_export_and_dynamics(self):
        c = replace(self.c, attachment_time=.05, end=.6, stable_duration=.1,
                    stable_speed_tol=1., stable_normal_tol=1.)
        r = run_reference(c)
        self.assertTrue(r.stability.stable)
        self.assertEqual(r.status, "connected")
        self.assertEqual(r.stability.stable_time_s, r.history.loc[r.history.phase=="H", "time_s"].iloc[0])
        other = run_reference(replace(c, stable_duration=1.))
        self.assertFalse(other.stability.stable)
        pd.testing.assert_frame_equal(r.history, other.history)
        cases = [Case("test", {}, r)]
        self.assertEqual(summary(cases)["稳定连接"].iloc[0], 1)
        with zipfile.ZipFile(BytesIO(case_archive(cases, {}))) as z:
            m = json.loads(z.read("case_01/case.json"))
            self.assertEqual(m["stability"]["stable_time_s"], r.stability.stable_time_s)
