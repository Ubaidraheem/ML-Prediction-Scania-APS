"""Smoke-test every dashboard module and a few meaningful interactions."""

from __future__ import annotations

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


PAGES = ["✦  Control Center", "▣  Inspection Planner", "◈  Budget & Cost Lab",
         "◇  Model Arena", "⌁  Error Explorer", "◎  Data Observatory",
         "↗  Batch Studio", "⬡  Model Registry"]


class DashboardChecks(unittest.TestCase):
    def test_modules_and_decision_controls(self) -> None:
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"),
                                default_timeout=90).run()
        self.assertFalse(app.exception)
        for page in PAGES[1:]:
            app.radio[0].set_value(page).run()
            self.assertFalse(app.exception, page)
        app.radio[0].set_value("▣  Inspection Planner").run()
        before = int(app.metric[1].value.replace(",", ""))
        app.number_input[0].set_value(30).run()
        self.assertFalse(app.exception)
        self.assertGreaterEqual(int(app.metric[1].value.replace(",", "")), before)
        app.radio[0].set_value("↗  Batch Studio").run()
        app.get("segmented_control")[0].set_value("Unlabeled sample").run()
        self.assertFalse(app.exception)
        labels = [metric.label for metric in app.metric]
        self.assertIn("Inspection queue", labels)
        self.assertNotIn("Faults caught", labels)

    def test_scenario_threshold_and_error_controls(self) -> None:
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"),
                                default_timeout=90).run()
        app.radio[0].set_value("◈  Budget & Cost Lab").run()
        app.slider[0].set_value(500).run()
        app.number_input[1].set_value(20).run()
        self.assertFalse(app.exception)
        self.assertEqual(int(app.dataframe[0].value.iloc[0]["Cost"]), 20700)
        app.radio[0].set_value("◇  Model Arena").run()
        app.slider[0].set_value(0.5).run()
        self.assertFalse(app.exception)
        costs = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(costs["Exploratory cost"], "15,750")
        app.radio[0].set_value("⌁  Error Explorer").run()
        app.selectbox[1].set_value("Top-K budget").run()
        self.assertFalse(app.exception)
        costs = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(costs["Official cost"], "177,500")


if __name__ == "__main__":
    unittest.main()
