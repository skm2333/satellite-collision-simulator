from unittest import TestCase
from replay import replay_figure
from satellite_collision.reference import ReferenceConfig, run_reference


class ReplayTests(TestCase):
    def test_views(self):
        r = run_reference(ReferenceConfig(end=0.23))
        fig = replay_figure(r)
        steps = fig.layout.sliders[0].steps
        self.assertEqual(len(steps), len(fig.frames))
        for e in r.events:
            self.assertTrue(any(s.label.startswith(f"{e.time:.4f} s") for s in steps))
        self.assertEqual({t.scene for t in fig.frames[-1].data}, {"scene", "scene2"})
        self.assertTrue(any(t.name == "黏附缓冲垫" for t in fig.frames[-1].data))
