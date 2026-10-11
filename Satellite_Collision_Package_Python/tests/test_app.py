import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest
from evaluation import default_profile, save_run, load_history
from satellite_collision import CollisionConfig, run_case
from batching import run_batch

ROOT = Path(__file__).resolve().parents[1]


class InterfaceTests(unittest.TestCase):
    def test_batch_input_charts_and_selected_case(self):
        profile = default_profile()
        profile.update(contact_end_s=0.8, total_end_s=1.0)
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
        app.session_state["profile"] = profile
        app.run()
        app.sidebar.radio[1].set_value("单变量多工况").run()
        app.text_area[0].set_value("0.10, 0.12").run()
        with tempfile.TemporaryDirectory() as directory:
            def temporary_batch(base, parameter, values, root, settings, simulator, progress):
                return run_batch(base, parameter, values, directory, settings, simulator, progress)
            with patch("batching.run_batch", side_effect=temporary_batch):
                app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertEqual(len(app.session_state["latest_batch_records"]), 2)
            self.assertEqual(len(app.get("plotly_chart")), 10)
            self.assertEqual(len(app.get("iframe")), 2)
            selector = next(w for w in app.selectbox if w.label == "选择工况查看动画和时程")
            self.assertEqual(len(selector.options), 2)
            selector.set_value(1).run()
            self.assertFalse(app.exception)
            self.assertEqual(next(w for w in app.selectbox if w.label == "选择工况查看动画和时程").value, 1)
            app.sidebar.radio[0].set_value("评分设置").run()
            app.sidebar.radio[0].set_value("仿真与结果").run()
            self.assertFalse(app.exception)
            self.assertEqual(app.sidebar.radio[1].value, "单变量多工况")
            self.assertEqual(app.text_area[0].value, "0.10, 0.12")

    def test_navigation_history_and_restore(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.number_input), 12)
        app.number_input[0].set_value(0.12).run()
        app.sidebar.radio[0].set_value("评分设置").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.number_input), 2)
        # Saving valid, uncalibrated settings is allowed and persists all weights.
        with patch("evaluation.write_json") as writer:
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertTrue(writer.called)
        app.sidebar.radio[0].set_value("仿真与结果").run()
        self.assertEqual(app.number_input[0].value, 0.12)
        fixture_dir = tempfile.TemporaryDirectory()
        self.addCleanup(fixture_dir.cleanup)
        fixture_profile = default_profile()
        fixture_profile.update(contact_end_s=0.8, total_end_s=1.0)
        fixture = save_run(run_case(CollisionConfig(contact_end_s=0.8, total_end_s=1.0)),
                           fixture_dir.name, fixture_profile)
        import streamlit as st
        st.cache_data.clear()
        reader = patch("evaluation.load_history", return_value=load_history(fixture_dir.name))
        reader.start()
        self.addCleanup(reader.stop)
        self.addCleanup(st.cache_data.clear)
        app.sidebar.radio[0].set_value("历史结果").run()
        self.assertFalse(app.exception)
        self.assertTrue(app.selectbox)
        next(w for w in app.selectbox if w.label == "查看单次结果").set_value(fixture["id"]).run()
        self.assertTrue(app.multiselect[0].value)
        original_count = len(app.multiselect[0].options)
        app.multiselect[0].set_value([]).run()
        self.assertFalse(app.exception)
        self.assertGreater(original_count, 0)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.sidebar.radio[0].value, "仿真与结果")
        self.assertEqual(len(app.number_input), 12)
        self.assertEqual(app.number_input[0].value, 0.1)

    def test_run_persists_result_when_weights_change(self):
        profile = default_profile()
        profile.update(contact_end_s=0.8, total_end_s=1.0)
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
        app.session_state["profile"] = profile
        app.run()
        edited = CollisionConfig(relative_speed_mps=0.12, angle_deg=2.0,
                                 device_stiffness_npm=45.0, device_damping_nspm=38.0,
                                 target_mass_kg=900.0, robot_mass_kg=12.0,
                                 target_point_m=(-0.5, 0.38, 0.01), robot_point_m=(0.6, 0.01, 0.02),
                                 contact_end_s=0.8, total_end_s=1.0)
        from evaluation import INPUTS
        for key in INPUTS:
            value = getattr(edited, key)
            if key.endswith("point_m"):
                for axis, component in zip("xyz", value):
                    app.number_input(key=f"input_{key}_{axis}").set_value(component)
                self.assertTrue(any(key in item.value for item in app.markdown))
            else:
                widget = app.number_input(key=f"input_{key}")
                self.assertIn(f"（{key}）", widget.label)
                widget.set_value(value)
        self.assertTrue(all(not widget.disabled for widget in app.number_input))
        actual = run_case(edited)
        with tempfile.TemporaryDirectory() as directory:
            with patch("satellite_collision.run_case", return_value=actual) as runner, patch(
                "evaluation.save_run", side_effect=lambda result, root, settings: save_run(result, directory, settings)
            ):
                app.button[0].click().run()
                self.assertFalse(app.exception)
                self.assertTrue(runner.called)
                for key in INPUTS:
                    self.assertEqual(getattr(runner.call_args.args[0], key), getattr(edited, key))
                self.assertEqual(len(app.metric), 3)
                self.assertEqual(app.metric[1].value, "待标定")
                self.assertTrue(list(Path(directory).rglob("evaluation.json")))
                self.assertFalse(app.tabs)
                self.assertEqual(len(app.get("image")), 0)
                headings = [item.value for item in app.subheader]
                ordered = ["两星运动动画 · 全过程", "碰撞细节动画 · 毫米位移与两星旋转", "关键输出随时间变化", "仿真评分指标"]
                self.assertEqual(sorted(ordered, key=headings.index), ordered)
                self.assertTrue(any("全过程动画说明" in item.value for item in app.markdown))
                gain = next(w for w in app.selectbox if w.label == "微小转角显示倍数")
                self.assertEqual(gain.value, 100)
                gain.set_value(1).run()
                self.assertFalse(app.exception)
                self.assertEqual(len(app.get("iframe")), 2)
            for rule in profile["rules"].values():
                rule.update(a=0.0, b=200.0)
            app.session_state["profile"] = profile
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(app.metric[1].value, "可行（已配置约束）")
            self.assertNotEqual(app.metric[2].value, "—")


if __name__ == "__main__":
    unittest.main()
