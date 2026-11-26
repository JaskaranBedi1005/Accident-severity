from pathlib import Path
import datetime as dt

from streamlit.testing.v1 import AppTest


def test_app_switches_modes_and_accepts_changed_accident_inputs(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    app = AppTest.from_file(str(root / 'app.py')).run(timeout=60)
    assert not app.exception
    assert app.segmented_control[0].value == 'Balanced'
    app.segmented_control[0].set_value('Safety-first').run(timeout=60)
    assert not app.exception
    app.selectbox[0].select('Saturday').run(timeout=60)
    app.number_input[0].set_value(1).run(timeout=60)
    app.time_input[0].set_value(dt.time(23, 0)).run(timeout=60)
    assert not app.exception
    assert app.segmented_control[0].value == 'Safety-first'
