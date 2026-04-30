"""Dataset analysis cache backed by *analysis_cache.json*."""

from __future__ import annotations

import json
import logging

from src.config import ANALYSIS_CACHE_PATH

logger = logging.getLogger(__name__)


def load_cache() -> dict | None:
    """Return cached analysis dict, or ``None`` if absent / corrupt."""
    if not ANALYSIS_CACHE_PATH.exists():
        return None
    try:
        return json.loads(ANALYSIS_CACHE_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        logger.warning("Corrupt analysis cache at %s", ANALYSIS_CACHE_PATH)
        return None


def save_cache(data: dict) -> None:
    """Write analysis dict to cache file."""
    ANALYSIS_CACHE_PATH.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Analysis cache written to %s", ANALYSIS_CACHE_PATH)
