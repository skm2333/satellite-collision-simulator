from unittest import TestCase
from pathlib import Path
from streamlit.testing.v1 import AppTest


class Workbench(TestCase):
    def test_web(self):
        a = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60
        ).run()

        def click(label):
            next(b for b in a.button if b.label == label).click().run()
            self.assertFalse(a.exception)
            self.assertFalse(a.error)

        next(n for n in a.number_input if n.label.startswith("终止")).set_value(0.22)
        click("开始仿真")
        self.assertEqual(len(a.metric), 4)
        for view in next(w for w in a.radio if w.label == "分析视图").options:
            next(w for w in a.radio if w.label == "分析视图").set_value(view).run()
            self.assertFalse(a.exception)
        click("生成完整 ZIP")
        self.assertIn("archive", a.session_state)
        a.sidebar.radio[0].set_value("多参数批量").run()
        click("开始仿真")
        self.assertEqual(len(a.dataframe[0].value), 3)
        a.sidebar.radio[0].set_value("单变量扫描").run()
        click("开始仿真")
        self.assertEqual(len(a.dataframe[0].value), 3)
        click("恢复默认参数")
        self.assertNotIn("last", a.session_state)
        self.assertEqual(next(n for n in a.number_input if n.label.startswith("终止")).value, 10.0)
