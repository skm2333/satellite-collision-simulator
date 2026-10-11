import unittest
from unittest.mock import patch

import numpy as np

from satellite_collision import CollisionConfig, run_case
from satellite_collision import simulation


class CorrectedEngineTests(unittest.TestCase):
    def test_original_failure_case_completes_with_constant_inertia(self):
        original_solver = simulation.solve_ivp
        stage_sizes = []

        def tracked_solver(fun, span, initial, **kwargs):
            stage_sizes.append(len(initial))
            return original_solver(fun, span, initial, **kwargs)

        with patch.object(simulation, "solve_ivp", side_effect=tracked_solver):
            result = run_case(CollisionConfig(relative_speed_mps=0.4, device_damping_nspm=50.0))
        self.assertEqual(stage_sizes, [38, 38, 16])
        self.assertTrue(result.captured)
        self.assertAlmostEqual(result.contact_time[-1], 12.0)
        self.assertAlmostEqual(result.attitude_time[-1], 60.0)
        self.assertTrue(np.isfinite(result.summary().to_numpy(dtype=float)).all())
        contact, attitude, wheel = result.history()
        self.assertIn("TangentDisplacementMagnitude_mm", contact)
        self.assertTrue({"Qw", "Qx", "Qy", "Qz"}.issubset(attitude.columns))
        for frame in (contact, attitude, wheel):
            self.assertTrue(np.isfinite(frame.select_dtypes(include=[np.number]).to_numpy()).all())


if __name__ == "__main__":
    unittest.main()
