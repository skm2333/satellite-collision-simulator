from dataclasses import replace
from unittest import TestCase

import numpy as np

from satellite_collision.reference import ReferenceConfig, run_reference


class ReferenceSimulationTests(TestCase):
    def test_capture_holds_and_frozen_load_is_weighted_once(self):
        config = ReferenceConfig()
        result = run_reference(config)
        events = {event.name: event.time for event in result.events}
        capture, handoff = events["capture"], events["handoff_complete"]
        self.assertEqual(result.status, "stable_safety_unverified")
        self.assertAlmostEqual(events["contact_start"], 0.5, places=9)
        self.assertAlmostEqual(capture - events["capture_gate_enter"], config.capture_hold)
        self.assertAlmostEqual(handoff - capture, config.handoff_time)
        self.assertAlmostEqual(events["stable"] - events["stability_gate_enter"], config.stable_hold)
        self.assertLess(events["handoff_complete"], events["stability_gate_enter"])

        history = result.history
        transfer = history.loc[(history.time_s >= capture) & (history.time_s <= handoff)]
        weights = (transfer.time_s - capture) / config.handoff_time
        np.testing.assert_allclose(transfer.connection_weight, weights, atol=1e-12)
        np.testing.assert_allclose(
            transfer.contact_force_n, (1 - weights) * transfer.contact_force_n.iloc[0],
            atol=1e-12,
        )
        np.testing.assert_allclose(transfer.stroke_m, transfer.stroke_m.iloc[0], atol=1e-12)
        self.assertTrue(history.loc[history.in_handoff, "energy_balance_j"].isna().all())
        self.assertLess(history.loc[~history.in_handoff, "energy_balance_j"].abs().max(), 1e-6)
        np.testing.assert_allclose(history.mechanical_energy_j, history[[
            "kinetic_energy_j", "tangent_elastic_energy_j", "buffer_elastic_energy_j",
            "weighted_contact_energy_j", "weighted_connection_energy_j",
        ]].sum(axis=1))
        self.assertLess(result.handoff_energy_j, 0)
        self.assertAlmostEqual(capture, 0.589049, places=5)
        self.assertAlmostEqual(events["stable"], 3.599586, places=4)
        self.assertAlmostEqual(history.contact_force_n.max(), 2.8705, places=3)
        self.assertAlmostEqual(history.stroke_m.max() * 1000, 4.413, places=3)

    def test_stop_release_and_aborted_hold(self):
        config = ReferenceConfig(max_stroke=0.001, capture_hold=2.0, duration=1.0)
        result = run_reference(config)
        events = {event.name: event.time for event in result.events}
        self.assertEqual(result.status, "not_captured")
        self.assertLess(events["capture_gate_enter"], events["capture_gate_exit"])
        self.assertLess(events["upper_limit"], events["upper_release"])
        self.assertLess(events["upper_release"], events["contact_end"])
        self.assertLessEqual(result.history.stroke_m.max(), config.max_stroke + 1e-12)
        self.assertGreater(result.history.stop_force_n.max(), 0)
        self.assertEqual(result.history.stop_force_n.iloc[-1], 0)

    def test_rotating_offset_contact_and_connection_conserve_momentum(self):
        config = replace(
            ReferenceConfig(duration=1.0), target_contact=(-0.48, 0.01, 0.0),
            initial_offset=(0.0, 0.001, 0.0), target_omega=(0.0, 0.0, 0.015),
            robot_omega=(0.0, 0.0, -0.005),
        )
        result = run_reference(config)
        history = result.history
        events = {event.name: event.time for event in result.events}
        self.assertIn("handoff_complete", events)
        self.assertLess(history.angular_balance_nms.max(), 1e-6)
        momentum = history[[f"momentum_kgmps_{axis}" for axis in "xyz"]].to_numpy()
        self.assertLess(np.linalg.norm(momentum - momentum[0], axis=1).max(), 1e-10)
        after = history.time_s >= events["handoff_complete"]
        self.assertLess(history.loc[after, "energy_balance_j"].abs().max(), 1e-5)
        before = history.time_s < events["capture"]
        self.assertLess(history.loc[before, "energy_balance_j"].abs().max(), 1e-5)

    def test_oblique_contact_slips_and_remains_dissipative(self):
        angle = np.deg2rad(20.0)
        config = ReferenceConfig(
            target_normal=(-np.cos(angle), -np.sin(angle), 0.0), duration=2.0,
        )
        result = run_reference(config)
        history = result.history
        self.assertEqual(result.status, "not_captured")
        self.assertIn("contact_end", {event.name for event in result.events})
        self.assertGreater(history.slip_velocity_mps_y.abs().max(), 0.01)
        self.assertGreaterEqual(history.tangent_dissipation_w.min(), 0.0)
        self.assertGreater(history.slip_dissipation_w.max(), 0.0)
        np.testing.assert_allclose(
            history.tangent_dissipation_w, history.tangent_damping_dissipation_w + history.slip_dissipation_w,
        )
        self.assertLess(history.energy_balance_j.abs().max(), 1e-6)
        self.assertLess(history.angular_balance_nms.max(), 1e-7)

    def test_oblique_axis_load_can_hold_the_lower_stop(self):
        angle = np.deg2rad(75.0)
        config = ReferenceConfig(
            target_normal=(-np.cos(angle), -np.sin(angle), 0.0),
            robot_velocity=(0.05, 0.25, 0.0), initial_gap=0.0, duration=0.08,
        )
        result = run_reference(config)
        history = result.history
        release = next(event.time for event in result.events if event.name == "lower_release")
        held = history.time_s < release
        self.assertGreater(history.loc[held, "lower_stop_force_n"].max(), 0.5)
        np.testing.assert_allclose(history.loc[held, "stroke_m"], 0.0, atol=1e-12)
        self.assertGreater(history.loc[~held, "stroke_m"].max(), 0.0)
        self.assertEqual(history.loc[~held, "lower_stop_force_n"].max(), 0.0)

    def test_initial_positions_match_geometry_placement_with_nonzero_target_position(self):
        by_gap = ReferenceConfig(
            target_position=(2.0, 0.0, 0.0), initial_gap=0.125, initial_offset=(0.0, 0.01, 0.0),
            initial_stroke=0.02, initial_tangent_deformation=(0.0, 0.0001, 0.0),
            target_omega=(0.1, 0.0, 0.0), duration=0.05,
        )
        direct = replace(by_gap, robot_position=(0.795, 0.01, 0.0))
        history = run_reference(by_gap).history
        supplied = run_reference(direct).history
        self.assertTrue(history.phase.eq("A").all())
        self.assertAlmostEqual(supplied.gap_m.iloc[0], by_gap.initial_gap)
        self.assertAlmostEqual(supplied.tangent_offset_m.iloc[0], 0.01)
        self.assertAlmostEqual(supplied.zero_stroke_gap_m.iloc[0], 0.105)
        self.assertAlmostEqual(history.gap_m.iloc[-1], supplied.gap_m.iloc[-1], places=8)
        decay = 0.0001 * np.exp(-by_gap.duration / by_gap.tangent_decay)
        self.assertAlmostEqual(
            supplied.tangent_deformation_m_y.iloc[-1], decay * np.cos(0.005), places=9,
        )
        self.assertGreater(supplied.tangent_decay_dissipation_w.iloc[0], 0.0)

    def test_initial_overlap_applies_contact_even_when_separating(self):
        config = ReferenceConfig(
            robot_position=(-1.099, 0.0, 0.0), robot_velocity=(-0.1, 0.0, 0.0),
            duration=0.03,
        )
        result = run_reference(config)
        self.assertEqual(result.events[0].name, "contact_start")
        self.assertEqual(result.events[0].time, 0.0)
        self.assertGreater(result.history.normal_force_n.iloc[0], 0.0)
        self.assertEqual(result.history.normal_dissipation_w.iloc[0], 0.0)
        self.assertIn("contact_end", {event.name for event in result.events})
