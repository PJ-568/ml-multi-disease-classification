"""Shared fixtures for API and WebSocket tests."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is on sys.path so `from src.…` imports work.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.events.bus import PipelineEventBus
from src.models.schemas import DatasetAnalysis


@pytest.fixture
def bus() -> PipelineEventBus:
    """Return a fresh PipelineEventBus for each test (no disk persistence)."""
    return PipelineEventBus(flow_path=None)


@pytest.fixture
def sample_analysis() -> DatasetAnalysis:
    """Pre-computed dataset analysis stub."""
    return DatasetAnalysis(
        total_samples=100,
        num_classes=3,
        class_distribution={"A": 40, "B": 35, "C": 25},
        top_symptoms=[("fever", 30), ("cough", 25), ("fatigue", 20)],
    )


@pytest.fixture
def app(bus: PipelineEventBus, sample_analysis: DatasetAnalysis) -> FastAPI:
    """Create a minimal FastAPI app with REST routes for testing.

    Does NOT run the production lifespan (no dataset loading).  Test-scoped
    state is injected directly into ``app.state``.
    """
    from src.api.routes import router as api_router

    app = FastAPI()
    app.include_router(api_router)
    app.state.bus = bus
    app.state.dataset_analysis = sample_analysis
    return app


@pytest.fixture
def ws_app(bus: PipelineEventBus, sample_analysis: DatasetAnalysis) -> FastAPI:
    """Create a minimal FastAPI app with WebSocket endpoint for testing."""
    from src.api.websocket import router as ws_router

    app = FastAPI()
    app.include_router(ws_router)
    app.state.bus = bus
    app.state.dataset_analysis = sample_analysis
    return app


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    """Return a synchronous ``TestClient`` bound to the fixture app."""
    return TestClient(app)
