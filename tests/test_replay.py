from unittest import TestCase

import numpy as np

from replay import replay_figure
from satellite_collision.reference import ReferenceConfig, run_reference


class ReplayTests(TestCase):
    def test_two_views_share_samples_and_show_peak_stroke(self):
        result = run_reference(ReferenceConfig(duration=0.67))
        figure = replay_figure(result)
        slider = figure.layout.sliders[0]
        self.assertEqual(len(figure.frames), len(slider.steps))
        self.assertEqual(figure.layout.scene.xaxis.title.text, "X [m]")
        self.assertEqual(figure.layout.scene2.xaxis.title.text, "压缩轴 [mm]")

        history = result.history
        peak = history.loc[history.stroke_m.idxmax()]
        time_label = f"{peak.time_s:.4f} s · 行程 {peak.stroke_m * 1000:.3f} mm"
        step = next(step for step in slider.steps if step.label == time_label)
        frame = figure.frames[int(step.args[0][0])]
        self.assertEqual(frame.name, step.args[0][0])

        macro = next(trace for trace in frame.data if trace.name == "机器人卫星")
        axes = next(trace for trace in frame.data if trace.name == "Xᵣ")
        micro = next(trace for trace in frame.data if trace.name == "缓冲行程")
        spring = next(trace for trace in frame.data if trace.name == "缓冲弹簧")
        self.assertEqual(macro.scene, "scene")
        self.assertEqual(micro.scene, "scene2")
        self.assertLess(macro.opacity, 1)
        center = [peak[f"robot_position_m_{axis}"] for axis in "xyz"]
        np.testing.assert_allclose([np.mean(macro.x), np.mean(macro.y), np.mean(macro.z)], center)
        np.testing.assert_allclose([axes.x[0], axes.y[0], axes.z[0]], center)
        np.testing.assert_allclose(micro.x, [0, peak.stroke_m * 1000])
        self.assertAlmostEqual(spring.x[0], peak.stroke_m * 1000)
        first_spring = next(trace for trace in figure.frames[0].data if trace.name == "缓冲弹簧")
        self.assertEqual(first_spring.x[-1], spring.x[-1])
