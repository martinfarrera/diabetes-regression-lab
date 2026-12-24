import ast
import unittest
from pathlib import Path


class TestDashboardSource(unittest.TestCase):
    def test_dashboard_has_public_controls_and_metrics(self):
        source = Path(__file__).resolve().parents[1] / "app.py"
        tree = ast.parse(source.read_text())
        self.assertGreater(len(tree.body), 5)
        contents = source.read_text()
        for expected in ("st.sidebar.selectbox", ".metric", "st.bar_chart", "st.dataframe"): 
            with self.subTest(expected=expected):
                self.assertIn(expected, contents)
