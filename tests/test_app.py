"""Render every page of the Streamlit app against results/ and fail on any exception."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

PAGES = ["Overview", "Benchmark", "Significance", "Ablation", "Uncertainty", "Country explorer",
         "2030 outlook", "Explainability", "Equity audit", "Data & methods"]


@pytest.mark.skipif(not (ROOT / "results" / "summary.json").exists(), reason="run scripts/run_all.py first")
@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=120)
    at.run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]
