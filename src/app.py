"""FastAPI application entry-point — factory + lifespan."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from src.api.auth import AuthMiddleware, router as auth_router
from src.api.routes import router as api_router
from src.api.websocket import router as ws_router
from src.config import FLOW_RECORD_PATH, PROJECT_ROOT
from src.events.bus import PipelineEventBus
from src.models.schemas import PipelineStatus
from src.pipeline.data import analyze_dataset, get_all_symptoms, load_dataset
from src.storage.artifacts import best_model_path
from src.storage.cache import load_cache, save_cache

logger = logging.getLogger(__name__)

bus = PipelineEventBus()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle.

    On startup:
      1. Load the parquet dataset (auto-download from HF if missing).
      2. Compute dataset analysis and cache it.
      3. Load persisted flow history into the event bus.
      4. If a previous best model exists, set status to ``done``.
    """
    # ── Dataset ────────────────────────────────────────────────────────────
    df = load_dataset()

    cached = load_cache()
    if cached is not None:
        from src.models.schemas import DatasetAnalysis

        analysis = DatasetAnalysis.model_validate(cached)
        logger.info("Loaded dataset analysis from cache")
    else:
        logger.info("Computing dataset analysis (no cache found)")
        analysis = analyze_dataset(df)
        save_cache(analysis.model_dump(mode="json"))

    symptoms_list = get_all_symptoms(df)
    logger.info("Loaded %d unique symptom tokens", len(symptoms_list))

    # ── Event bus ─────────────────────────────────────────────────────────
    bus.load_history_from_file(FLOW_RECORD_PATH)

    existing_best = best_model_path()
    if existing_best is not None:
        bus.set_status(PipelineStatus.done)
        logger.info("Found existing best model — status set to done")

    app.state.bus = bus
    app.state.dataset_analysis = analysis
    app.state.symptoms_list = symptoms_list

    yield

    # ── Shutdown ──────────────────────────────────────────────────────────
    logger.info("Application shutting down")


def create_app() -> FastAPI:
    """Build and return the configured ``FastAPI`` application."""
    app = FastAPI(
        title="ML Multi-Disease Classification",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(AuthMiddleware)

    app.include_router(auth_router)
    app.include_router(api_router)
    app.include_router(ws_router)

    # ── Static files (web/) ────────────────────────────────────────────
    web_dir = PROJECT_ROOT / "web"
    if web_dir.exists():
        app.mount("/", StaticFiles(directory=str(web_dir), html=True), name="web")
        logger.info("Serving static files from %s", web_dir)

    return app
