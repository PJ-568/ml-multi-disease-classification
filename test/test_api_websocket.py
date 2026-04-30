"""Tests for the WebSocket endpoint in ``src/api/websocket.py``."""

from __future__ import annotations

import asyncio
import threading

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.events.bus import PipelineEventBus
from src.models.schemas import (
    DoneEvent,
    PipelineStatus,
    ProgressEvent,
    StageEvent,
    StageRecord,
)


@pytest.fixture
def ws_app(bus: PipelineEventBus) -> FastAPI:
    """Minimal app with only the WebSocket router."""
    from src.api.websocket import router as ws_router

    app = FastAPI()
    app.include_router(ws_router)
    app.state.bus = bus
    return app


@pytest.fixture
def ws_client(ws_app: FastAPI) -> TestClient:
    return TestClient(ws_app)


class TestWebSocketIdle:
    """Pipeline is idle — no history, no running process."""

    def test_idle_returns_done(self, ws_client):
        with ws_client.websocket_connect("/ws/pipeline") as ws:
            data = ws.receive_json()
            assert data["type"] == "DONE"


class TestWebSocketDone:
    """Pipeline has completed — bus has ``done`` status with history."""

    def test_done_with_stage_history(self, ws_client, bus):
        bus.set_status(PipelineStatus.done)
        bus._history.append(StageEvent(stage_name="清洗划分", data=StageRecord(stage_name="清洗划分")))
        bus._history.append(DoneEvent(best_model="XGBoost", metrics={"accuracy": 0.95}))

        with ws_client.websocket_connect("/ws/pipeline") as ws:
            # History events first (stage then done)
            ev1 = ws.receive_json()
            assert ev1["type"] == "stage"
            assert ev1["stage_name"] == "清洗划分"

            ev2 = ws.receive_json()
            assert ev2["type"] == "done"

            # Then DONE signal
            ev3 = ws.receive_json()
            assert ev3["type"] == "DONE"


class TestWebSocketError:
    """Pipeline errored — bus has ``error`` status with history."""

    def test_error_with_history_returns_done(self, ws_client, bus):
        bus.set_status(PipelineStatus.error)
        bus._history.append(StageEvent(
            stage_name="清洗划分",
            data=StageRecord(stage_name="清洗划分"),
        ))

        with ws_client.websocket_connect("/ws/pipeline") as ws:
            ev1 = ws.receive_json()
            assert ev1["type"] == "stage"

            ev2 = ws.receive_json()
            assert ev2["type"] == "DONE"


class TestWebSocketRunning:
    """Pipeline is actively running — real-time event streaming."""

    def test_receives_progress_then_done(self, ws_client, bus):
        bus.set_status(PipelineStatus.running)

        received: list[dict] = []

        def publish_events():
            """Publish a progress event followed by done after a short delay."""
            asyncio.run(bus.publish(
                ProgressEvent(stage="训练", model="逻辑回归", status="training..."),
            ))
            asyncio.run(bus.publish(
                ProgressEvent(stage="训练", model="逻辑回归", status="done"),
            ))
            asyncio.run(bus.publish(
                DoneEvent(best_model="逻辑回归", metrics={"accuracy": 0.95}),
            ))

        with ws_client.websocket_connect("/ws/pipeline") as ws:
            # Fire publisher in background after connection is established
            t = threading.Thread(target=publish_events, daemon=True)
            t.start()

            # progress (training)
            ev1 = ws.receive_json()
            assert ev1["type"] == "progress"
            assert ev1["stage"] == "训练"
            assert ev1["model"] == "逻辑回归"

            # progress (done)
            ev2 = ws.receive_json()
            assert ev2["type"] == "progress"
            assert ev2["status"] == "done"

            # done event
            ev3 = ws.receive_json()
            assert ev3["type"] == "done"

            # DONE signal
            ev4 = ws.receive_json()
            assert ev4["type"] == "DONE"

            t.join()
