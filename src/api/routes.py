"""FastAPI REST endpoints for the ML pipeline + prediction."""

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request

from src.events.bus import PipelineEventBus
from src.models.schemas import PipelineStatus
from src.pipeline.runner import run_pipeline
from src.prediction.service import PredictionService

router = APIRouter()


@router.get("/api/health")
async def health():
    """Service health check."""
    return {"status": "ok"}


@router.get("/api/pipeline/status")
async def pipeline_status(request: Request):
    """Return the current pipeline status."""
    bus: PipelineEventBus = request.app.state.bus
    return {"status": bus.status.value}


@router.get("/api/dataset/analysis")
async def dataset_analysis(request: Request):
    """Return the cached dataset analysis computed at startup."""
    return request.app.state.dataset_analysis.model_dump(mode="json")


@router.post("/api/pipeline/start")
async def start_pipeline(request: Request, background_tasks: BackgroundTasks):
    """Trigger the training pipeline.

    Returns ``409 Conflict`` if the pipeline is already running.
    """
    bus: PipelineEventBus = request.app.state.bus
    if bus.status == PipelineStatus.running:
        raise HTTPException(status_code=409, detail="Pipeline is already running")

    bus.set_status(PipelineStatus.running)
    background_tasks.add_task(run_pipeline, bus)
    return {"status": "running"}


# ── Prediction ──────────────────────────────────────────────────────────────

_prediction_service = PredictionService()


@router.get("/api/symptoms")
async def symptoms(request: Request):
    """Return symptoms grouped by body part category."""
    from src.pipeline.data import get_symptoms_by_category

    return {"categories": get_symptoms_by_category()}


@router.get("/api/predict/ready")
async def predict_ready():
    """Check if prediction artifacts are loaded and ready."""
    return {"ready": _prediction_service.ready}


@router.post("/api/predict")
async def predict(request: Request):
    """Predict disease from input symptoms.

    Request body: ``{"symptoms": "fever, cough, headache"}``
    """
    body = await request.json()
    symptoms_text = body.get("symptoms", "").strip()
    if not symptoms_text:
        raise HTTPException(status_code=400, detail="symptoms is required")

    top_n = body.get("top_n", 5)
    result = _prediction_service.predict(symptoms_text, top_n=top_n)

    if "error" in result:
        raise HTTPException(status_code=503, detail=result)

    return result
