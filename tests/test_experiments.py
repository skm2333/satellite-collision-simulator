from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import time
import subprocess
import sys

from streamlit.testing.v1 import AppTest
import numpy as np
from case_inputs import BASELINE
from experiments import catalog as cat, runner
from experiments.metrics import evaluate
from satellite_collision.dynamics import Model, R
from satellite_collision.reference import run_reference, ReferenceConfig


class Experiments(TestCase):
    def test_catalog(self):
        common = dict(BASELINE, robot_position=None)
        for name in cat.PLANS[:-1]:
            for _, params in cat.plan(name):
                config = cat.configure(common, params)
                m = Model(config)
                x = m.initial()
                self.assertAlmostEqual(m.geometry(x).gap, 0.05)
                self.assertEqual(config.target_anchor, config.target_contact)
                if not name.startswith("C1-6"):
                    self.assertLess(np.linalg.norm(m.geometry(x).offset), 1e-12)
        self.assertEqual([len(cat.plan(k)) for k in [*cat.COMBOS, *cat.PERTURB]], [30, 75, 24, 24])
        p = cat.plan(cat.PERTURB[1])[0][1]
        c = cat.configure(common, p, False)
        self.assertAlmostEqual(c.robot_velocity[0], 0.15 * 1.05)
        self.assertAlmostEqual(c.buffer_stiffness, 105)
        self.assertAlmostEqual(c.buffer_damping, 19)
        self.assertEqual(c.target_anchor[1], 0)
        np.testing.assert_allclose(cat.sequence("等间隔", 0.1, 0.3, 0.1), [0.1, 0.2, 0.3])
        np.testing.assert_allclose(cat.sequence("对数", 1, 100, 3), [1, 10, 100])
        with self.assertRaises(ValueError):
            cat.sequence("对数", 0, 1, 5)
        with self.assertRaises(ValueError):
            cat.plan("自定义组合", {"yaw": [1, 1]})

    def test_collision_metrics(self):
        r = run_reference(cat.configure(dict(BASELINE, robot_position=None, end=0.42), cat.TILT))
        o = evaluate(r)
        self.assertGreater(o["捕获前切向运动 mm"], o["捕获前实际滑移 mm"])
        self.assertGreater(o["累计实际滑移 mm"], 0)
        self.assertAlmostEqual(o["捕获历时 s"], 0.216, places=3)
        self.assertLess(o["捕获切向速率 m/s"], 0.01)

    def test_jobs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = ReferenceConfig(end=0.01)
            cases = [("first", {}, a), ("copy", {}, a), ("other", {}, ReferenceConfig(end=0.02))]
            job = runner.create("test", cases, 2, True, root)
            runner.publish(job / "control.json", "pause")
            subprocess.run(
                [sys.executable, "-m", "experiments.runner", str(job)], cwd=runner.BASE, check=True
            )
            self.assertEqual(runner.read(job / "state.json")["status"], "已暂停")
            runner.publish(job / "control.json", "run")
            subprocess.run(
                [sys.executable, "-m", "experiments.runner", str(job)], cwd=runner.BASE, check=True
            )
            plan = runner.read(job / "plan.json")
            state = runner.read(job / "state.json")
            self.assertEqual(len(state["done"]), 2, state)
            self.assertEqual(len(runner.report(job, plan, state)), 3)
            case = runner.restore(job, plan["rows"][0])
            self.assertEqual(case.result.status, "not_captured")
            self.assertEqual(case.result.history.time_s.iloc[-1], 0.01)
            job = runner.create("reuse", cases, 1, False, root)
            subprocess.run(
                [sys.executable, "-m", "experiments.runner", str(job)], cwd=runner.BASE, check=True
            )
            self.assertEqual(set(runner.read(job / "state.json")["done"].values()), {"复用"})

    def test_background_ui(self):
        with TemporaryDirectory() as tmp, patch.object(runner, "ROOT", Path(tmp)):
            app = AppTest.from_file(str(runner.BASE / "app.py"), default_timeout=45).run()
            app.sidebar.radio[0].set_value("正式工况与扫描").run()
            next(b for b in app.selectbox if b.label == "实验方案").set_value("C1-2 偏航").run()
            next(n for n in app.number_input if n.label.startswith("终止")).set_value(0.01)
            next(b for b in app.button if b.label.startswith("提交后台")).click().run()
            job = next(Path(tmp).glob("*/plan.json")).parent
            for _ in range(120):
                time.sleep(0.25)
                if runner.read(job / "state.json", {}).get(
                    "status"
                ) == "已完成" and not runner.active(job):
                    break
            app.sidebar.radio[0].set_value("实验记录").run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertEqual(len(app.dataframe[0].value), 10)
            next(m for m in app.multiselect if m.label == "查看或叠加时程").set_value([0, 1]).run()
            next(b for b in app.button if b.label == "载入所选时程").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.session_state.last[0]), 2)
