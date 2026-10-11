import json
import tempfile
import unittest
from dataclasses import asdict, replace
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from openpyxl import load_workbook
from streamlit.testing.v1 import AppTest

from bo_objective_example import evaluate as bo_evaluate, objective_outputs
from evaluation import default_profile, load_history, save_run
from sampling import COLUMNS, DEFAULT_RADII, excel_bytes, expanding_candidates, run_expanding
from satellite_collision import CollisionConfig, run_case

ROOT = Path(__file__).resolve().parents[1]


class SamplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = CollisionConfig(contact_end_s=0.8, total_end_s=1.0)
        cls.result = run_case(cls.config)
        cls.profile = default_profile()
        cls.profile.update(contact_end_s=0.8, total_end_s=1.0)

    def test_expanding_combinations_reproducible_and_unclipped(self):
        base = CollisionConfig()
        candidates = expanding_candidates(base, rounds=5, per_round=8)
        self.assertEqual(candidates, expanding_candidates(base, rounds=5, per_round=8))
        self.assertEqual(len(candidates), 41)
        center = np.array([0.1, 0, 40, 35])
        np.testing.assert_array_equal(candidates[0]["values"], center)
        self.assertEqual(len({tuple(c["values"]) for c in candidates}), 41)
        for entry in candidates[1:]:
            radii = np.array(DEFAULT_RADII) * 2 ** (entry["round"] - 1)
            normalized = np.abs((entry["values"] - center) / radii)
            self.assertLessEqual(normalized.max(), 1)
            self.assertGreater(normalized.max(), 0.5 if entry["round"] > 1 else 0)
            self.assertTrue((normalized > 0).all())
        self.assertTrue(any(c["values"][0] < 0 for c in candidates))
        with self.assertRaises(ValueError):
            expanding_candidates(base, radii=(0, 1, 1, 1))

    def test_excel_exact_columns_numeric_cells_and_missing_values(self):
        record = {"inputs": asdict(self.config), "objective_outputs": objective_outputs(self.result.summary(), True)}
        missing = {**record, "objective_outputs": {**record["objective_outputs"], "max_tangent_displacement_mm": None, "captured": 0.0}}
        book = load_workbook(BytesIO(excel_bytes([record, missing])))
        self.assertEqual(book.sheetnames, ["输入输出库"])
        sheet = book.active
        self.assertEqual(sheet.max_column, 8)
        self.assertEqual(sheet.max_row, 3)
        self.assertEqual([c.value for c in sheet[1]], COLUMNS)
        self.assertIsInstance(sheet["A2"].value, (float, int))
        self.assertIsNone(sheet["F3"].value)
        self.assertEqual(sheet["H3"].value, 0)
        self.assertEqual(sheet.freeze_panes, "A2")

    def test_function_saved_and_legacy_outputs_match(self):
        with patch("bo_objective_example.run_case", return_value=self.result):
            expected = bo_evaluate(0.1, 0, 40, 35)
        with tempfile.TemporaryDirectory() as directory:
            record = save_run(self.result, directory, self.profile)
            self.assertEqual(record["objective_outputs"], expected)
            marker = Path(record["_case_dir"]) / "evaluation.json"
            legacy = json.loads(marker.read_text(encoding="utf-8"))
            del legacy["objective_outputs"]
            marker.write_text(json.dumps(legacy), encoding="utf-8")
            records, errors = load_history(directory)
            self.assertFalse(errors)
            for key in expected:
                self.assertAlmostEqual(records[0]["objective_outputs"][key], expected[key])

    def test_failed_trial_skips_and_uncaptured_trial_is_retained(self):
        # One solver error, one validation error, then a completed uncaptured run.
        candidates = [{"round": 0, "values": [0.1, 0, 40, 35]},
                      {"round": 1, "values": [-0.1, 0, 40, 35]},
                      {"round": 1, "values": [0.12, 1, 45, 30]}]
        calls = []
        progress = []
        def simulator(config):
            calls.append(config)
            if len(calls) == 1:
                raise RuntimeError("deliberate solver error")
            return replace(self.result, config=config, captured=False)
        with tempfile.TemporaryDirectory() as directory, patch("sampling.expanding_candidates", return_value=candidates):
            batch, records = run_expanding(self.config, directory, self.profile, simulator,
                                           on_progress=lambda done, total, entry: progress.append(done))
            self.assertEqual([e["status"] for e in batch["entries"]], ["failed", "failed", "complete"])
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["objective_outputs"]["captured"], 0)
            self.assertEqual(records[0]["objective_outputs"]["objective_peak_normal_force"], 1e6)
            self.assertEqual(calls[-1].target_mass_kg, self.config.target_mass_kg)
            self.assertEqual(calls[-1].target_point_m, self.config.target_point_m)
            self.assertEqual(progress, [0, 1, 2, 3])
            book = load_workbook(batch["excel_path"])
            self.assertEqual(book.active.max_row, 2)
            self.assertEqual(book.active.max_column, 8)
            self.assertTrue((Path(directory) / "输入输出库.xlsx").exists())

    def test_all_failed_still_has_empty_eight_column_workbook(self):
        with tempfile.TemporaryDirectory() as directory:
            def fail(config):
                raise RuntimeError("failure")
            batch, records = run_expanding(self.config, directory, self.profile, fail, rounds=1, per_round=1)
            self.assertFalse(records)
            self.assertEqual(batch["status"], "partial_failure")
            book = load_workbook(batch["excel_path"])
            self.assertEqual(book.active.max_row, 1)
            self.assertEqual(book.active.max_column, 8)

    def test_removed_web_features_and_old_navigation_state(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
        app.session_state["profile"] = self.profile
        app.session_state["run_mode"] = "逐步扩半径采样"
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(app.sidebar.radio[0].options, ["仿真与结果", "评分设置", "历史结果"])
        self.assertEqual(app.sidebar.radio[1].options, ["单次仿真", "单变量多工况"])
        self.assertEqual(app.sidebar.radio[1].value, "单次仿真")
        self.assertEqual([w.disabled for w in app.number_input], [False] * 12)
        legacy = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
        legacy.session_state["page"] = "输入输出库"
        legacy.run()
        self.assertFalse(legacy.exception)
        self.assertEqual(legacy.sidebar.radio[0].value, "历史结果")


if __name__ == "__main__":
    unittest.main()
