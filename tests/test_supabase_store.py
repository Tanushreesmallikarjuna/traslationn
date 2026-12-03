"""Tests for Supabase Auth, Storage, and History client (HTTP mocked)."""
import pytest

from src import supabase_store as sb


class FakeResponse:
    def __init__(self, ok=True, status_code=200, payload=None, content=b"", text=""):
        self.ok = ok
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self.content = content
        self.text = text

    def json(self):
        return self._payload


def test_is_configured_checks_env(monkeypatch):
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_ANON_KEY", raising=False)
    assert sb.is_configured() is False

    monkeypatch.setenv("SUPABASE_URL", "https://demo.supabase.co")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "anon-key")
    assert sb.is_configured() is True


def test_sign_in_and_save_history_and_qa(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "https://demo.supabase.co")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "anon-key")

    calls = []

    def fake_post(url, headers=None, json=None, data=None, timeout=None):
        calls.append(("POST", url, json))
        if "/auth/v1/token" in url:
            return FakeResponse(payload={
                "access_token": "tok123",
                "refresh_token": "ref123",
                "user": {"id": "user-1", "email": "u@example.com"},
            })
        if "/storage/v1/object/" in url:
            return FakeResponse(payload={"Key": "manuscripts/user-1/img.png"})
        if "/rest/v1/manuscript_sessions" in url:
            return FakeResponse(payload=[{
                "id": "sess-1",
                "user_id": "user-1",
                "filename": "page1.png",
                "created_at": "2026-12-02T18:00:00Z",
            }])
        if "/rest/v1/qa_messages" in url:
            return FakeResponse(payload=[{
                "id": "msg-1",
                "session_id": "sess-1",
                "role": json["role"],
                "content": json["content"],
                "created_at": "2026-12-02T18:01:00Z",
            }])
        return FakeResponse(ok=False, status_code=404, text="not found")

    monkeypatch.setattr(sb.requests, "post", fake_post)

    auth = sb.sign_in("u@example.com", "secret123")
    assert auth.user_id == "user-1"

    img_path = sb.upload_image(auth, "page1.png", b"png-bytes")
    assert img_path.startswith("user-1/") and img_path.endswith("page1.png")

    saved = sb.save_manuscript_session(
        auth, "page1.png", "kn", "ನೀರು", "water", "Water.", img_path
    )
    assert saved["id"] == "sess-1"

    msg = sb.save_qa_message(auth, "sess-1", "user", "What is this about?")
    assert msg["role"] == "user"
    assert sb.format_timestamp(msg["created_at"]) != ""


def test_unconfigured_supabase_raises_friendly_error(monkeypatch):
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_ANON_KEY", raising=False)
    with pytest.raises(sb.SupabaseError, match="SUPABASE_URL"):
        sb.sign_in("a@b.com", "pass")


def test_list_conversations_with_summary_and_delete(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "https://demo.supabase.co")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "anon-key")
    auth = sb.AuthSession("tok", "ref", "user-1", "u@example.com")

    def fake_get(url, headers=None, params=None, timeout=None):
        return FakeResponse(payload=[{
            "id": "sess-1",
            "filename": "leaf.png",
            "created_at": "2026-12-02T18:00:00Z",
            "qa_messages": [
                {"id": "m2", "role": "assistant", "content": "It is about a temple.", "created_at": "2026-12-02T18:02:00Z"},
                {"id": "m1", "role": "user", "content": "What is this manuscript about?", "created_at": "2026-12-02T18:01:00Z"},
            ],
        }])

    deleted_urls = []

    def fake_delete(url, headers=None, params=None, timeout=None):
        deleted_urls.append(url)
        return FakeResponse(payload=[])

    monkeypatch.setattr(sb.requests, "get", fake_get)
    monkeypatch.setattr(sb.requests, "delete", fake_delete)

    convos = sb.list_conversations_with_summary(auth)
    assert len(convos) == 1
    assert convos[0]["title"] == "What is this manuscript about?"
    assert convos[0]["message_count"] == 2
    assert convos[0]["qa_messages"][0]["role"] == "user"

    sb.delete_manuscript_session(auth, "sess-1", "user-1/leaf.png")
    assert any("manuscript_sessions" in u for u in deleted_urls)
    assert any("/storage/v1/object/" in u for u in deleted_urls)
