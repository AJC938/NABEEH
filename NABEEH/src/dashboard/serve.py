"""Serve Streamlit and private live video from the same local origin."""
import argparse
from pathlib import Path

import streamlit as st
from starlette.responses import PlainTextResponse
from starlette.routing import Route

from src import config
from src.dashboard.processing_host import mac_selector_path, selected_host

from src.dashboard import live_stream
from src.dashboard.rtx_status_service import status_endpoint


async def mac_station_ready(request):
    return PlainTextResponse("ready", headers={"X-NABEEH-Station": "mac-v1", "Cache-Control": "no-store"})


def make_app(script=None):
    live_stream.NATIVE_ROUTE_INSTALLED = True
    dashboard = Path(__file__).with_name("app.py").resolve()
    path = Path(script).resolve() if script else dashboard
    routes = [
        Route("/sentry-video/{token}", live_stream.camera_video),
        Route("/nabeeh/status.json", status_endpoint),
    ]
    if path == dashboard and mac_selector_path() is not None and not config.is_demo():
        routes.append(Route("/nabeeh/mac-station/ready", mac_station_ready, methods=["GET", "HEAD"]))
    return st.App(str(path), routes=routes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8502)
    parser.add_argument("--headless", action="store_true")
    options = parser.parse_args()
    if not config.is_demo() and selected_host(mac_selector_path()) in (None, "mac"):
        settings = config.load("live_identity")
        if settings.get("assignment_policy") == "track_first":
            from src.live.track_service import live_catalogue
            live_catalogue(settings)
            if (mac_selector_path() is not None and settings.get("enabled", True)
                    and settings.get("handoff_differ") and settings.get("handoff_matcher") == "legacy_differ"):
                from src.live.startup_encoder import startup_encoder
                startup_encoder.prepare(settings)
    make_app().run(config={"server.address": "127.0.0.1", "server.port": options.port,
                           "server.headless": options.headless})
