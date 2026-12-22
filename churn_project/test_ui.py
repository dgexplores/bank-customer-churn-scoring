"""Streamlit smoke test; requires the app runtime dependencies."""
import importlib.util
from pathlib import Path
import unittest

@unittest.skipUnless(importlib.util.find_spec("streamlit"), "Streamlit is not installed")
class DashboardSmokeTest(unittest.TestCase):
    def test_dashboard_and_score(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=60)
        app.run()
        self.assertFalse(app.exception, str(app.exception))
        self.assertEqual(len(app.tabs), 4)
        app.button[0].click().run()
        self.assertFalse(app.exception, str(app.exception))
        self.assertTrue(any("Risk Analysis Summary" in x.value for x in app.markdown))

if __name__ == "__main__":
    unittest.main()
