import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from batching import configurations, load_batches, parse_values, run_batch
from evaluation import default_profile, load_history, save_run
from satellite_collision import CollisionConfig, run_case
from satellite_collision.simulation import quat_to_rotm
from visualization import (
    animation_figure, batch_figure, batch_table, history_figures, load_visual_data,
    motion_history, sampling_indices,
    contact_coordinates, animation_indices, animation_window, python_result_images,
)


class VisualizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = CollisionConfig(contact_end_s=0.8, total_end_s=1.0)
        cls.result = run_case(cls.config)
        cls.profile = default_profile()
        cls.profile.update(contact_end_s=0.8, total_end_s=1.0)

    def test_motion_matches_solver_and_preserves_rigid_geometry(self):
        result = self.result
        motion = motion_history(result)
        n = len(result.contact_time)
        np.testing.assert_array_equal(motion["time"], result.attitude_time)
        np.testing.assert_allclose(motion["robot_r"][:n], result.contact_state[:, :3])
        np.testing.assert_allclose(motion["target_q"], result.attitude_quaternion)
        mass_r, mass_t = result.params.robot_mass, result.params.target_mass
        total_mass = mass_r + mass_t
        com = (motion["robot_r"] * mass_r + motion["target_r"] * mass_t) / total_mass
        velocity = (result.contact_state[-1, 7:10] * mass_r + result.contact_state[-1, 20:23] * mass_t) / total_mass
        expected = com[n - 1] + (motion["time"][n:] - result.rigidization_s)[:, None] * velocity
        np.testing.assert_allclose(com[n:], expected, atol=1e-12)
        reference = quat_to_rotm(motion["target_q"][n - 1])
        relative_r = reference.T @ (motion["robot_r"][n - 1] - motion["target_r"][n - 1])
        relative_rotation = reference.T @ quat_to_rotm(motion["robot_q"][n - 1])
        for i in (n, len(motion["time"]) - 1):
            rotation = quat_to_rotm(motion["target_q"][i])
            np.testing.assert_allclose(rotation.T @ (motion["robot_r"][i] - motion["target_r"][i]), relative_r, atol=1e-12)
            np.testing.assert_allclose(rotation.T @ quat_to_rotm(motion["robot_q"][i]), relative_rotation, atol=1e-12)

    def test_animation_storage_frames_and_all_eight_history_charts(self):
        with tempfile.TemporaryDirectory() as directory:
            record = save_run(self.result, directory, self.profile)
            data, errors = load_visual_data(record["_case_dir"])
            self.assertFalse(errors)
            figure = animation_figure(data["motion"], record, focus="full")
            self.assertGreater(len(figure.frames), 10)
            self.assertEqual(len(figure.frames[-1].data), 8)
            self.assertIn("1.0000", figure.frames[-1].layout.title.text)
            self.assertGreaterEqual(len(figure.layout.updatemenus[0].buttons), 5)
            charts, notes = history_figures(data, record)
            self.assertFalse(notes)
            self.assertEqual(len(charts), 9)
            self.assertAlmostEqual(max(charts[7][1].data[0].y), record["metrics"]["attitude"], places=9)
            for index, key in enumerate(("objective_peak_normal_force", "max_tangent_displacement_mm", "max_yaw_deg")):
                self.assertAlmostEqual(charts[index][1].data[0].y[-1], record["objective_outputs"][key], places=9)
                self.assertIn(key, charts[index][1].layout.title.text)
            self.assertFalse(any("WheelSpeed" in fig.layout.title.text or "MotorCurrent" in fig.layout.title.text for _, fig in charts))
            self.assertTrue(charts[0][1].layout.shapes)
            # The iframe HTML includes the installed Plotly bundle, not a CDN.
            html = figure.to_html(include_plotlyjs=True, auto_play=False)
            self.assertNotIn('<script src="https://cdn.plot.ly', html)

    def test_independent_replays_preserve_positions_rotation_and_endpoints(self):
        from replay import replay_figure, replay_html, display_rotations
        motion = motion_history(self.result)
        with tempfile.TemporaryDirectory() as directory:
            record = save_run(self.result, directory, self.profile)
        full, metadata = replay_figure(motion, record)
        self.assertEqual(metadata[0]["time"], 0.0)
        self.assertEqual(metadata[-1]["time"], self.config.total_end_s)
        self.assertEqual(full.layout.scene.aspectmode, "manual")
        self.assertEqual(full.layout.scene.camera.projection.type, "orthographic")
        spans = np.array([np.ptp(full.layout.scene[f"{axis}axis"].range) for axis in "xyz"])
        np.testing.assert_allclose([full.layout.scene.aspectratio[axis] for axis in "xyz"], spans / spans.max())
        for frame in full.frames:
            self.assertEqual(frame.layout.scene.aspectratio, full.layout.scene.aspectratio)
            for axis in "xyz":
                self.assertFalse(frame.layout.scene[f"{axis}axis"].autorange)
                self.assertEqual(frame.layout.scene[f"{axis}axis"].range, full.layout.scene[f"{axis}axis"].range)
        for event in (self.result.first_contact_s, self.result.capture_s, self.result.rigidization_s):
            self.assertTrue(any(abs(frame["time"] - event) < 1e-9 for frame in metadata))
        for body, mesh_index in (("target", 0), ("robot", 6)):
            mesh = full.frames[-1].data[mesh_index]
            center = motion[f"{body}_r"][-1] - motion["target_r"][-1]
            np.testing.assert_allclose([np.mean(mesh.x), np.mean(mesh.y), np.mean(mesh.z)], center, atol=1e-12)
            radius = 0.24 if body == "target" else 0.13
            np.testing.assert_allclose(np.linalg.norm(np.c_[mesh.x, mesh.y, mesh.z] - center, axis=1), radius)
        actual, actual_meta = replay_figure(motion, record, "collision", 1)
        enlarged, enlarged_meta = replay_figure(motion, record, "collision", 100)
        self.assertEqual(actual_meta, enlarged_meta)
        self.assertEqual(actual_meta[-1]["time"], self.config.total_end_s)
        self.assertEqual(actual.data[-1].name, "接触点三维轨迹")
        self.assertEqual(actual.data[-1].line.color, "#7c3aed")
        self.assertEqual(actual.data[-1].opacity, 1)
        np.testing.assert_allclose(actual.frames[-1].data[2].x, enlarged.frames[-1].data[2].x)
        self.assertFalse(np.allclose(actual.frames[-1].data[3].x, enlarged.frames[-1].data[3].x))
        # The symbolic interface follows the real contact point, unaffected by attitude magnification.
        for frame, meta in zip(actual.frames, actual_meta):
            interfaces = {trace.name: trace for trace in frame.data}
            robot_interface = interfaces["机器人侧局部界面（示意）"]
            np.testing.assert_allclose(robot_interface.x, meta["gap"])
            self.assertAlmostEqual(np.mean(robot_interface.y), frame.data[2].y[0])
            self.assertAlmostEqual(np.mean(robot_interface.z), meta["tangent2"])
            self.assertEqual(robot_interface.scene, "scene")
            self.assertEqual(frame.data[3].scene, "scene2")
            penetration = interfaces["等效压入量区域（非实体穿透）"]
            self.assertAlmostEqual(max(penetration.x) - min(penetration.x), max(0, -meta["gap"]))
        rotations, angles = display_rotations(motion["target_q"], [0, len(motion["time"]) - 1])
        np.testing.assert_allclose(rotations[-1], quat_to_rotm(motion["target_q"][-1]), atol=1e-12)
        html = replay_html(motion, record)
        self.assertIn('aria-label="仿真时间"', html)
        self.assertIn('aria-label="播放速度"', html)
        self.assertNotIn('<script src="https://cdn.plot.ly', html)

    def test_contact_coordinates_include_signed_out_of_plane_motion(self):
        from visualization import contact_components
        from scipy.spatial.transform import Rotation
        inputs = {"angle_deg": 0, "target_point_m": [0, 0, 0], "robot_point_m": [0, 0, 0]}
        motion = {"target_r": np.array([[0., 0., 0.]]), "robot_r": np.array([[-0.01, 0.002, 0.003]]),
                  "target_q": np.array([[1., 0., 0., 0.]]), "robot_q": np.array([[1., 0., 0., 0.]])}
        np.testing.assert_allclose(contact_components(motion, {"inputs": inputs}), [[10, 2, -3]])
        rotation = Rotation.from_euler("xyz", [20, 30, 40], degrees=True)
        for body in ("target", "robot"):
            motion[f"{body}_r"] = rotation.apply(motion[f"{body}_r"])
            motion[f"{body}_q"] = rotation.as_quat()[[3, 0, 1, 2]][None, :]
        np.testing.assert_allclose(contact_components(motion, {"inputs": inputs}), [[10, 2, -3]])
        self.assertAlmostEqual(contact_coordinates(motion, {"inputs": inputs})[2][0], np.sqrt(13))

    def test_extended_replay_includes_late_peaks_and_filters_inactive_slip(self):
        from replay import peak_markers, replay_indices
        import pandas as pd
        time = np.array([0., .1, .2, .5, .7, 1.067, 1.393, 12., 45.004, 60.])
        contact = pd.DataFrame({"TimeGlobal_s": time[:8], "Impact": [False, False, True, True, False, False, False, False],
                                "ContactActive": [False, False, True, True, True, True, True, True],
                                "NormalForceMagnitude_N": [0,0,10,100,3,2,1,0],
                                "NormalDeformation_mm": [-50,-20,0,54,59,63,58,0],
                                "TangentDisplacementMagnitude_mm": [200,100,0,1,6,10,16,5]})
        attitude = pd.DataFrame({"TimeGlobal_s": time, "Yaw_deg": [0,0,0,1,2,3,4,20,-50,-45]})
        markers = peak_markers({"contact": contact, "attitude": attitude})
        self.assertEqual([t for _, t, _ in markers], [.5, 1.067, 1.393, 45.004])
        record = dict(first_contact_s=.2, capture_s=.5, rigidization_s=12., replay_peak_events=markers)
        indices = replay_indices(time, record, "collision")
        self.assertEqual(time[indices[-1]], 60.)
        for _, t, _ in markers:
            self.assertIn(t, time[indices])

    def test_failed_capture_peak_is_not_plotted_as_penalty(self):
        failed = run_case(replace(self.config, capture_penetration_m=0.5))
        with tempfile.TemporaryDirectory() as directory:
            record = save_run(failed, directory, self.profile)
            data, _ = load_visual_data(record["_case_dir"])
        charts, notes = history_figures(data, record)
        self.assertEqual(record["objective_outputs"]["objective_peak_normal_force"], 1e6)
        self.assertLess(np.nanmax(charts[0][1].data[0].y), 1e6)
        self.assertTrue(any("惩罚值" in note for note in notes))

    def test_collision_closeup_matches_physics_and_contains_events(self):
        result = self.result
        motion = motion_history(result)
        with tempfile.TemporaryDirectory() as directory:
            record = save_run(result, directory, self.profile)
        contact = result.history()[0]
        gap, tangent, slip = contact_coordinates(motion, record)
        n = len(contact)
        np.testing.assert_allclose(gap[:n], -contact["NormalDeformation_mm"], atol=1e-10)
        np.testing.assert_allclose(tangent[:n], contact["TangentDisplacement_mm"], atol=1e-10)
        np.testing.assert_allclose(slip[:n], contact["TangentDisplacementMagnitude_mm"], atol=1e-10)
        start, end = animation_window(motion["time"], record)
        self.assertGreater(start, 0)
        self.assertLess(end, result.config.total_end_s)
        indices = animation_indices(motion["time"], record)
        for event in (result.first_contact_s, result.capture_s):
            self.assertLess(np.min(abs(motion["time"][indices] - event)), 1e-9)
        figure = animation_figure(motion, record)
        self.assertEqual(len(figure.data), 9)
        np.testing.assert_allclose(figure.frames[0].data[5].x, [gap[indices[0]]])
        self.assertEqual(figure.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"], 130)

    def test_python_result_plots_keep_original_data_and_all_four_images(self):
        from satellite_collision.io import result_figures
        history = self.result.history()
        figures = list(result_figures([history]))
        self.assertEqual([name for name, _ in figures], ["02_force_signed", "03_displacement", "04_relative_velocity", "05_target_attitude"])
        np.testing.assert_array_equal(figures[0][1].axes[0].lines[0].get_ydata(), history[0]["NormalForceSigned_N"])
        np.testing.assert_array_equal(figures[3][1].axes[2].lines[0].get_ydata(), history[1]["Yaw_deg"])
        images, notes = python_result_images(dict(zip(("contact", "attitude", "wheel"), history)))
        self.assertFalse(notes)
        self.assertEqual(len(images), 4)
        self.assertTrue(all(png.startswith(b"\x89PNG\r\n\x1a\n") for _, png in images))
        for _, figure in figures:
            figure.clear()

    def test_uncaptured_motion_and_extreme_preserving_downsample(self):
        failed = run_case(replace(self.config, capture_penetration_m=0.5))
        self.assertFalse(failed.captured)
        motion = motion_history(failed)
        np.testing.assert_array_equal(motion["time"], failed.contact_time)
        time = np.arange(10000)
        y = np.zeros(10000)
        y[513] = 100
        y[714] = -200
        indices = sampling_indices(time, [y])
        self.assertIn(513, indices)
        self.assertIn(714, indices)
        self.assertEqual(indices[-1], 9999)

    def test_parse_and_scalar_or_vector_component_sweep(self):
        self.assertEqual(parse_values("0.05，0.1；0.15\n0.2"), [0.05, 0.1, 0.15, 0.2])
        for text in ("1", "1,1", "1,nan", "1,inf", "1,apple"):
            with self.assertRaises(ValueError):
                parse_values(text)
        with self.assertRaises(ValueError):
            configurations(self.config, "target_mass_kg", [10, -1])
        with self.assertRaises(ValueError):
            configurations(self.config, "device_damping_nspm", [1, -1])
        configs = configurations(self.config, "robot_point_m.z", [-0.1, 0.1])
        self.assertEqual(configs[0].robot_point_m, (0.62, 0, -0.1))
        self.assertEqual(configs[1].robot_point_m, (0.62, 0, 0.1))
        self.assertEqual(configs[1].target_point_m, self.config.target_point_m)

    def test_batch_failure_is_persisted_as_a_gap_and_history_recovers(self):
        received = []
        def simulator(config):
            received.append(config.device_stiffness_npm)
            if config.device_stiffness_npm == 40:
                raise RuntimeError("intentional test failure")
            return run_case(config)
        progress = []
        with tempfile.TemporaryDirectory() as directory:
            batch, records = run_batch(self.config, "device_stiffness_npm", [60, 40, 20], directory,
                                       self.profile, simulator, lambda *args: progress.append(args))
            self.assertEqual(received, [60, 40, 20])
            self.assertEqual(len(records), 2)
            self.assertEqual(batch["status"], "partial_failure")
            batches, errors = load_batches(directory)
            self.assertFalse(errors)
            self.assertEqual(len(batches), 1)
            loaded, errors = load_history(directory)
            self.assertFalse(errors)
            self.assertEqual(len(loaded), 2)
            table = batch_table(batches[0], loaded, self.profile)
            self.assertEqual(table["input_value"].tolist(), [20, 40, 60])
            figure = batch_figure(table, batch["label"])
            self.assertIsNone(figure.data[0].y[1])
            self.assertFalse(figure.data[0].connectgaps)
            self.assertTrue(all(value is None for value in figure.data[-1].y))
            self.assertEqual(progress[-1][0:2], (3, 3))
            self.assertEqual(loaded[0]["sweep"]["id"], batch["id"])
            self.assertTrue(Path(loaded[0]["_case_dir"], "motion_history.npz").exists())


if __name__ == "__main__":
    unittest.main()
