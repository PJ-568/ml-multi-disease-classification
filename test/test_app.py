"""Tests for the FastAPI application factory in ``src/app.py``."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


class TestCreateApp:
    """``create_app()`` returns a properly configured ``FastAPI`` instance."""

    def test_routes_are_registered(self):
        from src.app import create_app

        app = create_app()
        paths = {route.path for route in app.routes}

        assert "/api/health" in paths
        assert "/api/pipeline/status" in paths
        assert "/api/dataset/analysis" in paths
        assert "/api/pipeline/start" in paths
        assert "/ws/pipeline" in paths

    def test_cors_middleware_present(self):
        from src.app import create_app

        app = create_app()
        # FastAPI stores middleware in ``app.user_middleware``
        middleware_classes = {m.cls for m in app.user_middleware}
        from fastapi.middleware.cors import CORSMiddleware

        assert CORSMiddleware in middleware_classes


class TestAppStartup:
    """Lifespan startup behavior (dataset loading, bus init)."""

    def test_health_works_with_lifespan(self):
        """Verify the app serves requests when lifespan runs."""
        from src.app import create_app

        app = create_app()

        with TestClient(app) as client:
            resp = client.get("/api/health")
            assert resp.status_code == 200

    def test_dataset_analysis_available_after_startup(self):
        """The ``/api/dataset/analysis`` endpoint should return cached data."""
        from src.app import create_app

        app = create_app()

        with TestClient(app) as client:
            resp = client.get(
                "/api/dataset/analysis",
                headers={"Authorization": "Bearer sk-admin-dev"},
            )
            assert resp.status_code == 200
            data = resp.json()
            # Basic structural checks
            assert "total_samples" in data
            assert "num_classes" in data
            assert "class_distribution" in data
            assert "top_symptoms" in data
