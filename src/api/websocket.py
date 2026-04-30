"""WebSocket endpoint for real-time pipeline progress."""

from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from src.events.bus import PipelineEventBus
from src.models.schemas import PipelineStatus

logger = logging.getLogger(__name__)

router = APIRouter()

_QUEUE_TIMEOUT = 30  # seconds


@router.websocket("/ws/pipeline")
async def pipeline_websocket(websocket: WebSocket) -> None:
    """Stream pipeline events to a connected client in real time.

    Protocol
    --------
    1. All persisted history events are sent immediately on connect.
    2. Terminal states (idle / done / error) → ``{"type": "DONE"}`` → close.
    3. ``running`` → consume subscriber queue and forward each event as JSON.
    4. When a ``done`` or ``error`` event arrives, send it, then send
       ``{"type": "DONE"}`` and close.
    """
    await websocket.accept()
    bus: PipelineEventBus = websocket.app.state.bus

    sub_id = bus.subscribe()
    try:
        # ── Send history ────────────────────────────────────────────────
        for event in bus.get_history():
            await websocket.send_json(event.model_dump(mode="json"))

        # ── Terminal states → DONE ──────────────────────────────────────
        if bus.status in (PipelineStatus.idle, PipelineStatus.done, PipelineStatus.error):
            await websocket.send_json({"type": "DONE"})
            await websocket.close()
            return

        # ── Running: consume real-time events ───────────────────────────
        queue = bus.get_queue(sub_id)
        if queue is None:
            logger.warning("WebSocket subscriber queue not found for %s", sub_id)
            return

        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=_QUEUE_TIMEOUT)
            except asyncio.TimeoutError:
                # No event within timeout — keep waiting (disconnect
                # detection happens via send_json raising).
                continue

            await websocket.send_json(event.model_dump(mode="json"))

            # Terminal event types signal the end of the stream
            if event.type in ("done", "error"):
                await websocket.send_json({"type": "DONE"})
                break

    except WebSocketDisconnect:
        logger.debug("WebSocket client disconnected (sub_id=%s)", sub_id)
    finally:
        bus.unsubscribe(sub_id)
