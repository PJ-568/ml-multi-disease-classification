"""PipelineEventBus: process-internal singleton for real-time event distribution."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import asyncio

from src.config import FLOW_RECORD_PATH
from src.models.schemas import (
    DoneEvent,
    ErrorEvent,
    PipelineEvent,
    PipelineStatus,
    StageEvent,
)


class PipelineEventBus:
    """In-process singleton event bus.

    - Maintains pipeline status and event history.
    - Supports multiple async subscriber queues (one per WebSocket connection).
    - Persists stage / done / error events to *flow_path* (default:
      ``artifacts/flow_record.json``).
    - Pass *flow_path* = ``None`` to disable disk persistence (e.g. in tests).
    """

    def __init__(self, flow_path: Path | None = FLOW_RECORD_PATH) -> None:
        self._flow_path = flow_path
        self._status: PipelineStatus = PipelineStatus.idle
        self._history: list[StageEvent | DoneEvent | ErrorEvent] = []
        self._queues: dict[uuid.UUID, asyncio.Queue[PipelineEvent]] = {}
        self._lock = asyncio.Lock()
        self._flush_lock = asyncio.Lock()

    # ── Status ────────────────────────────────────────────────────────────
    @property
    def status(self) -> PipelineStatus:
        return self._status

    def set_status(self, status: PipelineStatus) -> None:
        self._status = status

    # ── Subscription ──────────────────────────────────────────────────────
    def subscribe(self) -> uuid.UUID:
        """Create a new subscription queue and return its ID."""
        sub_id = uuid.uuid4()
        self._queues[sub_id] = asyncio.Queue()
        return sub_id

    def unsubscribe(self, sub_id: uuid.UUID) -> None:
        """Remove a subscription queue."""
        self._queues.pop(sub_id, None)

    def get_queue(self, sub_id: uuid.UUID) -> asyncio.Queue[PipelineEvent] | None:
        """Return the subscriber queue for *sub_id*, or ``None`` if unknown."""
        return self._queues.get(sub_id)

    # ── Publishing ────────────────────────────────────────────────────────
    async def publish(self, event: PipelineEvent) -> None:
        """Publish an event to all subscribers and optionally persist it."""
        # Broadcast to all live subscriber queues
        for queue in self._queues.values():
            await queue.put(event)

        # Persistable events get appended to history + written to disk
        if isinstance(event, (StageEvent, DoneEvent, ErrorEvent)):
            self._history.append(event)
            await self._flush_history()

    # ── History ───────────────────────────────────────────────────────────
    def get_history(self) -> list[PipelineEvent]:
        """Return the full list of persisted events."""
        return list(self._history)

    def load_history_from_file(self, path: Path | None = None) -> None:
        """Load persisted events from *flow_path* on startup.

        Silently returns if the file does not exist or is malformed.
        """
        path = path or self._flow_path
        if path is None or not path.exists():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                return
            for item in raw:
                event = self._deserialize_event(item)
                if event is not None:
                    self._history.append(event)
        except (json.JSONDecodeError, OSError):
            pass  # Spec: parsing error → bus empty, status idle

    # ── Internal helpers ──────────────────────────────────────────────────
    async def _flush_history(self) -> None:
        """Write in-memory history to disk (non-blocking thread), serialized."""
        if self._flow_path is None:
            return
        async with self._flush_lock:
            raw = [self._serialize_event(e) for e in self._history]
            await asyncio.to_thread(
                self._flow_path.write_text,
                json.dumps(raw, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    @staticmethod
    def _serialize_event(
        event: StageEvent | DoneEvent | ErrorEvent,
    ) -> dict:
        return event.model_dump(mode="json")

    @staticmethod
    def _deserialize_event(
        raw: dict,
    ) -> StageEvent | DoneEvent | ErrorEvent | None:
        typ = raw.get("type")
        try:
            if typ == "stage":
                return StageEvent.model_validate(raw)
            if typ == "done":
                return DoneEvent.model_validate(raw)
            if typ == "error":
                return ErrorEvent.model_validate(raw)
        except Exception:  # noqa: BLE001
            return None
        return None
