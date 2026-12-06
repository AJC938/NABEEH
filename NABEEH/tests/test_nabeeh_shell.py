"""The live backend must leave the new dashboard's branded shell intact."""
import base64
from pathlib import Path

import streamlit as st
from streamlit.testing.v1 import AppTest

from src.dashboard import wall


def test_nabeeh_shell_keeps_logo_title_and_navigation(monkeypatch):
    page_config = []
    original = st.set_page_config

    def configure(**kwargs):
        page_config.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(st, "set_page_config", configure)
    monkeypatch.setattr(wall, "live_page", lambda: st.caption("Camera view"))
    root = Path(__file__).resolve().parents[1]
    app = AppTest.from_file(str(root / "src/dashboard/app.py")).run(timeout=10)
    assert not app.exception
    assert page_config[-1]["page_title"] == "NABEEH"
    logo = base64.b64encode((root / "src/dashboard/assets/nabeeh-lockup-dark.svg").read_bytes()).decode()
    assert any(f'data:image/svg+xml;base64,{logo}' in el.proto.body
               and 'alt="NABEEH"' in el.proto.body for el in app.get("html"))
    assert [el.proto.label for el in app.get("page_link")] == ["Live Feed", "Recordings", "Search", "Settings"]
    assert any(el.value == "Camera view" for el in app.caption)
