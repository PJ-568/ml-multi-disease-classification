"""Tests for the REST API endpoints in ``src/api/routes.py``."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

from src.models.schemas import PipelineStatus


class TestHealth:
    """GET /api/health"""

    def test_returns_ok(self, client):
        resp = client.get("/api/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}


class TestPipelineStatus:
    """GET /api/pipeline/status"""

    def test_initial_idle(self, client):
        resp = client.get("/api/pipeline/status")
        assert resp.status_code == 200
        assert resp.json()["status"] == "idle"

    def test_running(self, client, bus):
        bus.set_status(PipelineStatus.running)
        resp = client.get("/api/pipeline/status")
        assert resp.status_code == 200
        assert resp.json()["status"] == "running"

    def test_done(self, client, bus):
        bus.set_status(PipelineStatus.done)
        resp = client.get("/api/pipeline/status")
        assert resp.status_code == 200
        assert resp.json()["status"] == "done"

    def test_error(self, client, bus):
        bus.set_status(PipelineStatus.error)
        resp = client.get("/api/pipeline/status")
        assert resp.status_code == 200
        assert resp.json()["status"] == "error"


class TestStartPipeline:
    """POST /api/pipeline/start"""

    def test_start_when_idle_returns_200(self, client, bus):
        with patch("src.api.routes.run_pipeline", new_callable=AsyncMock):
            resp = client.post("/api/pipeline/start")
            assert resp.status_code == 200
            data = resp.json()
            assert data["status"] == "running"

    def test_start_makes_status_running(self, client, bus):
        with patch("src.api.routes.run_pipeline", new_callable=AsyncMock):
            assert bus.status == PipelineStatus.idle
            client.post("/api/pipeline/start")
            assert bus.status == PipelineStatus.running

    def test_start_when_running_returns_409(self, client, bus):
        with patch("src.api.routes.run_pipeline", new_callable=AsyncMock):
            bus.set_status(PipelineStatus.running)
            resp = client.post("/api/pipeline/start")
            assert resp.status_code == 409

    def test_start_when_done_returns_200(self, client, bus):
        with patch("src.api.routes.run_pipeline", new_callable=AsyncMock):
            bus.set_status(PipelineStatus.done)
            resp = client.post("/api/pipeline/start")
            assert resp.status_code == 200


class TestDatasetAnalysis:
    """GET /api/dataset/analysis"""

    def test_returns_cached_analysis(self, client, sample_analysis):
        resp = client.get("/api/dataset/analysis")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_samples"] == sample_analysis.total_samples
        assert data["num_classes"] == sample_analysis.num_classes
        assert "fever" in str(data["top_symptoms"])
