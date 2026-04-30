"""Tests for auth module."""

from __future__ import annotations

from src.config.auth import verify_key


class TestVerifyKey:
    """Verify constant-time comparison works correctly."""

    def test_valid_admin_key(self):
        assert verify_key("sk-admin-dev") == "admin"

    def test_valid_user_key(self):
        assert verify_key("sk-user-dev") == "user"

    def test_invalid_key_returns_none(self):
        assert verify_key("sk-nonexistent") is None

    def test_empty_key_returns_none(self):
        assert verify_key("") is None
