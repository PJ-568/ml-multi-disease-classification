"""Auth key management: load, verify (constant-time)."""

from __future__ import annotations

import hmac
import json
import logging
from functools import cache
from pathlib import Path

from src.config import PROJECT_ROOT

logger = logging.getLogger(__name__)

AUTH_CONFIG_PATH = PROJECT_ROOT / "config" / "auth.json"


@cache
def load_keys() -> list[dict]:
    """Load key entries from *auth.json*.  Returns empty list if missing."""
    if not AUTH_CONFIG_PATH.exists():
        return []
    try:
        data = json.loads(AUTH_CONFIG_PATH.read_text(encoding="utf-8"))
        return data.get("keys", [])
    except (json.JSONDecodeError, OSError):
        logger.warning("Corrupt auth config: %s", AUTH_CONFIG_PATH)
        return []


def verify_key(raw_key: str) -> str | None:
    """Constant-time comparison against all stored keys.

    Returns the role (``"admin"`` or ``"user"``) on match, ``None`` otherwise.
    """
    for entry in load_keys():
        stored = entry.get("key", "")
        if hmac.compare_digest(raw_key, stored):
            return entry.get("role", "user")
    return None
