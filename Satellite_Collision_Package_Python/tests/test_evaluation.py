import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from evaluation import (
    METRICS, default_profile, evaluate, extract_record, load_history,
    load_profile, save_run, score_value, validate_profile, write_json,
)
from satellite_collision import CollisionConfig, run_case

ROOT = Path(__file__).resolve().parents[1]


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_case(CollisionConfig(contact_end_s=0.8, total_end_s=1.0))
        cls.profile = default_profile()
        cls.profile.update(contact_end_s=0.8, total_end_s=1.0)
        with tempfile.TemporaryDirectory() as directory:
            cls.record = save_run(cls.result, directory, cls.profile)

    def calibrated(self):
        profile = copy.deepcopy(self.profile)
        for rule in profile["rules"].values():
            rule.update(a=0.0, b=200.0)
        return profile

    def test_piecewise_and_exact_weighted_sum(self):
        self.assertEqual([score_value(v, 2, 12) for v in (0, 2, 7, 12, 20)], [100, 100, 50, 0, 0])
        record = copy.deepcopy(self.record)
        for key, *_ in METRICS:
            record["metrics"][key] = 1.0
        record["metrics"]["speed"] = record["limits"]["speed"] * 0.01
        record["metrics"]["current"] = record["limits"]["current"] * 0.01
        profile = self.calibrated()
        for rule in profile["rules"].values():
            rule.update(a=0.0, b=2.0)
        result = evaluate(record, profile)
        self.assertAlmostEqual(result["score"], 50.0)
        self.assertAlmostEqual(result["contributions"]["normal"], 15.0)
        self.assertEqual(result["contributions"]["tangent"], 0)

    def test_unconfigured_or_invalid_weights_do_not_score(self):
        self.assertEqual(evaluate(self.record, self.profile)["status"], "待标定")
        profile = self.calibrated()
        profile["rules"]["normal"]["weight"] = 0
        self.assertTrue(validate_profile(profile))
        self.assertIsNone(evaluate(self.record, profile)["score"])
        profile = self.calibrated()
        profile["rules"]["normal"].update(a=2, b=2)
        self.assertTrue(validate_profile(profile))

    def test_failure_missing_data_and_short_horizon_cannot_rank(self):
        record = copy.deepcopy(self.record)
        record["captured"] = False
        self.assertEqual(evaluate(record, self.calibrated())["status"], "不可行")
        record = copy.deepcopy(self.record)
        record["metrics"]["rate"] = None
        self.assertEqual(evaluate(record, self.calibrated())["status"], "评价无效")
        record["metrics"]["rate"] = np.nan
        self.assertIsNone(evaluate(record, self.calibrated())["score"])
        self.assertEqual(evaluate(self.record, default_profile())["status"], "观察时长不一致")

    def test_limits_are_independent_from_score_boundaries(self):
        record = copy.deepcopy(self.record)
        profile = self.calibrated()
        # Capturing at 2 mm does not make 2 mm a maximum compression.
        self.assertIsNotNone(evaluate(record, profile)["score"])
        record["metrics"]["compression"] = 121
        self.assertEqual(evaluate(record, profile)["status"], "不可行")
        record = copy.deepcopy(self.record)
        profile["rules"]["normal"]["limit"] = 1
        self.assertEqual(evaluate(record, profile)["status"], "不可行")
        profile = self.calibrated()
        record["metrics"]["current"] = record["limits"]["current"] * (1 + 1e-6)
        self.assertIsNotNone(evaluate(record, profile)["score"])
        record["metrics"]["current"] = record["limits"]["current"] * 1.001
        self.assertEqual(evaluate(record, profile)["status"], "不可行")

    def test_quaternion_sign_invariance_and_missing_norm_data(self):
        contact, attitude, wheel = self.result.history()
        attitude.loc[::2, ["Qw", "Qx", "Qy", "Qz"]] *= -1
        summary = {"Captured": True, "FirstContactGlobal_s": self.result.first_contact_s,
                   "CaptureGlobal_s": self.result.capture_s, "RigidizationGlobal_s": self.result.rigidization_s}
        record = extract_record(self.record["inputs"], summary, contact, attitude, wheel, "test")
        self.assertAlmostEqual(record["metrics"]["attitude"], self.record["metrics"]["attitude"], places=8)
        record = extract_record(self.record["inputs"], summary, contact.drop(columns="TangentDisplacementMagnitude_mm"), attitude, wheel, "test")
        self.assertIsNone(record["metrics"]["slip"])
        self.assertEqual(evaluate(record, self.calibrated())["status"], "评价无效")
        record = extract_record(self.record["inputs"], summary, contact, attitude.iloc[:-1], wheel, "test")
        self.assertEqual(evaluate(record, self.calibrated())["status"], "评价无效")

    def test_disk_roundtrip_and_legacy_values(self):
        with tempfile.TemporaryDirectory() as directory:
            saved = save_run(self.result, directory, self.calibrated())
            records, errors = load_history(directory)
            self.assertFalse(errors)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["metrics"], saved["metrics"])
            before = copy.deepcopy(records[0]["saved_evaluation"])
            evaluate(records[0], default_profile())
            self.assertEqual(records[0]["saved_evaluation"], before)
            # Reconstruct the legacy CSV-only format from a self-contained fixture.
            marker = next(Path(directory).rglob("evaluation.json"))
            marker.unlink()
            legacy, errors = load_history(directory)
            self.assertFalse(errors)
            for key in ("normal", "slip", "attitude", "rate"):
                self.assertAlmostEqual(legacy[0]["metrics"][key], saved["metrics"][key], places=7)
            write_json(marker, saved)
            file = Path(directory) / "settings.json"
            write_json(file, self.calibrated())
            self.assertEqual(load_profile(file), self.calibrated())
            broken = next(Path(directory).rglob("evaluation.json"))
            write_json(broken, {})
            records, errors = load_history(directory)
            self.assertFalse(records)
            self.assertEqual(len(errors), 1)

    def test_solver_failure_is_not_returned_as_a_result(self):
        with patch("satellite_collision.simulation.solve_ivp") as solver:
            solver.return_value.success = False
            solver.return_value.message = "test failure"
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                run_case(CollisionConfig())


if __name__ == "__main__":
    unittest.main()
