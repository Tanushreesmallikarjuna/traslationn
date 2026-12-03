"""Supabase authentication, storage, and conversation history client.

Uses Supabase's standard REST APIs (GoTrue, PostgREST, Storage) over `requests`
so no extra SDK dependency is required.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import datetime
from urllib.parse import quote

import requests

from src import config  # noqa: F401  (loads .env)

BUCKET_NAME = "manuscripts"
_TIMEOUT = 15


class SupabaseError(Exception):
    """Raised with a user-friendly message when a Supabase call fails."""


@dataclass
class AuthSession:
    access_token: str
    refresh_token: str
    user_id: str
    email: str


def _creds() -> tuple[str, str]:
    url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    key = os.getenv("SUPABASE_ANON_KEY", "").strip()
    if not url or not key:
        raise SupabaseError(
            "Supabase is not configured. Add SUPABASE_URL and SUPABASE_ANON_KEY to .env."
        )
    return url, key


def is_configured() -> bool:
    return bool(os.getenv("SUPABASE_URL", "").strip() and os.getenv("SUPABASE_ANON_KEY", "").strip())


def format_timestamp(iso_str: str | None) -> str:
    """Format an ISO-8601 timestamp into readable local date & time."""
    if not iso_str:
        return ""
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        local_dt = dt.astimezone()
        return local_dt.strftime("%Y-%m-%d %I:%M %p")
    except Exception:
        return iso_str


def _extract_error(resp: requests.Response) -> str:
    try:
        data = resp.json()
        return (
            data.get("error_description")
            or data.get("msg")
            or data.get("message")
            or data.get("error")
            or resp.text
        )
    except Exception:
        return resp.text or f"HTTP {resp.status_code}"


def _auth_headers(anon_key: str, access_token: str | None = None) -> dict[str, str]:
    headers = {
        "apikey": anon_key,
        "Content-Type": "application/json",
    }
    if access_token:
        headers["Authorization"] = f"Bearer {access_token}"
    return headers


# ----------------------------------------------------------------------- Auth
def sign_up(email: str, password: str) -> tuple[AuthSession | None, str]:
    """Register a new user. Returns (session_or_none, info_message)."""
    url, key = _creds()
    resp = requests.post(
        f"{url}/auth/v1/signup",
        headers=_auth_headers(key),
        json={"email": email.strip(), "password": password},
        timeout=_TIMEOUT,
    )
    if not resp.ok:
        raise SupabaseError(_extract_error(resp))
    data = resp.json()
    token = data.get("access_token")
    user = data.get("user") or {}
    if not token:
        return None, "Account created! Please check your email to confirm, then sign in."
    return (
        AuthSession(
            access_token=token,
            refresh_token=data.get("refresh_token", ""),
            user_id=user.get("id", ""),
            email=user.get("email", email.strip()),
        ),
        "Account created and signed in.",
    )


def sign_in(email: str, password: str) -> AuthSession:
    """Sign in with email and password."""
    url, key = _creds()
    resp = requests.post(
        f"{url}/auth/v1/token?grant_type=password",
        headers=_auth_headers(key),
        json={"email": email.strip(), "password": password},
        timeout=_TIMEOUT,
    )
    if not resp.ok:
        raise SupabaseError(_extract_error(resp))
    data = resp.json()
    user = data.get("user") or {}
    return AuthSession(
        access_token=data["access_token"],
        refresh_token=data.get("refresh_token", ""),
        user_id=user.get("id", ""),
        email=user.get("email", email.strip()),
    )


def sign_out(session: AuthSession) -> None:
    url, key = _creds()
    try:
        requests.post(
            f"{url}/auth/v1/logout",
            headers=_auth_headers(key, session.access_token),
            timeout=_TIMEOUT,
        )
    except Exception:
        pass


# -------------------------------------------------------------------- Storage
def _safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name or "manuscript.png").strip("_") or "manuscript.png"


def upload_image(
    session: AuthSession,
    filename: str,
    image_bytes: bytes,
    content_type: str = "image/png",
) -> str:
    """Upload the original manuscript image to private storage; return object path."""
    url, key = _creds()
    stamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    obj_path = f"{session.user_id}/{stamp}_{_safe_filename(filename)}"
    encoded_path = quote(obj_path, safe="/")
    resp = requests.post(
        f"{url}/storage/v1/object/{BUCKET_NAME}/{encoded_path}",
        headers={
            "apikey": key,
            "Authorization": f"Bearer {session.access_token}",
            "Content-Type": content_type,
            "x-upsert": "true",
        },
        data=image_bytes,
        timeout=30,
    )
    if not resp.ok:
        raise SupabaseError(f"Image upload failed: {_extract_error(resp)}")
    return obj_path


def download_image(session: AuthSession, image_path: str) -> bytes | None:
    """Download a previously saved manuscript image."""
    if not image_path:
        return None
    url, key = _creds()
    encoded_path = quote(image_path, safe="/")
    resp = requests.get(
        f"{url}/storage/v1/object/{BUCKET_NAME}/{encoded_path}",
        headers={
            "apikey": key,
            "Authorization": f"Bearer {session.access_token}",
        },
        timeout=30,
    )
    if not resp.ok:
        return None
    return resp.content


# ------------------------------------------------------------------- Database
def save_manuscript_session(
    session: AuthSession,
    filename: str,
    source_lang: str,
    ocr_text: str,
    translated_text: str,
    postprocessed_text: str,
    image_path: str | None = None,
) -> dict:
    """Insert a manuscript translation record and return the created row."""
    url, key = _creds()
    headers = _auth_headers(key, session.access_token)
    headers["Prefer"] = "return=representation"
    payload = {
        "user_id": session.user_id,
        "filename": filename,
        "source_lang": source_lang,
        "image_path": image_path,
        "ocr_text": ocr_text,
        "translated_text": translated_text,
        "postprocessed_text": postprocessed_text,
    }
    resp = requests.post(
        f"{url}/rest/v1/manuscript_sessions",
        headers=headers,
        json=payload,
        timeout=_TIMEOUT,
    )
    if not resp.ok:
        raise SupabaseError(f"Could not save manuscript history: {_extract_error(resp)}")
    rows = resp.json()
    return rows[0] if isinstance(rows, list) and rows else rows


def list_manuscript_sessions(session: AuthSession, limit: int = 30) -> list[dict]:
    """Fetch the signed-in user's manuscript sessions, newest first."""
    url, key = _creds()
    resp = requests.get(
        f"{url}/rest/v1/manuscript_sessions",
        headers=_auth_headers(key, session.access_token),
        params={
            "select": "*",
            "order": "created_at.desc",
            "limit": str(limit),
        },
        timeout=_TIMEOUT,
    )
    if not resp.ok:
        raise SupabaseError(f"Could not load history: {_extract_error(resp)}")
    return resp.json()


def list_conversations_with_summary(session: AuthSession, limit: int = 30) -> list[dict]:
    """Fetch manuscript sessions along with their Q&A message summaries."""
    url, key = _creds()
    resp = requests.get(
        f"{url}/rest/v1/manuscript_sessions",
        headers=_auth_headers(key, session.access_token),
        params={
            "select": "*,qa_messages(id,role,content,created_at)",
            "order": "created_at.desc",
            "limit": str(limit),
        },
        timeout=_TIMEOUT,
    )
    if not resp.ok:
        raise SupabaseError(f"Could not load conversation history: {_extract_error(resp)}")
    rows = resp.json()
    for row in rows:
        msgs = sorted(row.get("qa_messages") or [], key=lambda m: m.get("created_at") or "")
        row["qa_messages"] = msgs
        user_msgs = [m for m in msgs if m.get("role") == "user"]
        first_q = (user_msgs[0].get("content") or "").strip() if user_msgs else ""
        if first_q:
            row["title"] = (first_q[:34] + "...") if len(first_q) > 34 else first_q
        else:
            row["title"] = row.get("filename") or "Manuscript session"
        row["message_count"] = len(msgs)
        row["last_activity"] = msgs[-1].get("created_at") if msgs else row.get("created_at")
    return rows


def delete_manuscript_session(session: AuthSession, session_id: str, image_path: str | None = None) -> None:
    """Delete a manuscript session (and its cascaded Q&A messages + stored image)."""
    url, key = _creds()
    resp = requests.delete(
        f"{url}/rest/v1/manuscript_sessions",
        headers=_auth_headers(key, session.access_token),
        params={"id": f"eq.{session_id}"},
        timeout=_TIMEOUT,
    )
    if not resp.ok:
        raise SupabaseError(f"Could not delete conversation: {_extract_error(resp)}")
    if image_path:
        try:
            encoded_path = quote(image_path, safe="/")
            requests.delete(
                f"{url}/storage/v1/object/{BUCKET_NAME}/{encoded_path}",
                headers={"apikey": key, "Authorization": f"Bearer {session.access_token}"},
                timeout=_TIMEOUT,
            )
        except Exception:
            pass


def save_qa_message(
    session: AuthSession,
    session_id: str,
    role: str,
    content: str,
) -> dict:
    """Save a user question or assistant answer with timestamp."""
    url, key = _creds()
    headers = _auth_headers(key, session.access_token)
    headers["Prefer"] = "return=representation"
    resp = requests.post(
        f"{url}/rest/v1/qa_messages",
        headers=headers,
        json={
            "session_id": session_id,
            "user_id": session.user_id,
            "role": role,
            "content": content,
        },
        timeout=_TIMEOUT,
    )
    if not resp.ok:
        raise SupabaseError(f"Could not save Q&A message: {_extract_error(resp)}")
    rows = resp.json()
    return rows[0] if isinstance(rows, list) and rows else rows


def list_qa_messages(session: AuthSession, session_id: str) -> list[dict]:
    """Fetch Q&A messages for a manuscript session in chronological order."""
    url, key = _creds()
    resp = requests.get(
        f"{url}/rest/v1/qa_messages",
        headers=_auth_headers(key, session.access_token),
        params={
            "select": "*",
            "session_id": f"eq.{session_id}",
            "order": "created_at.asc",
        },
        timeout=_TIMEOUT,
    )
    if not resp.ok:
        raise SupabaseError(f"Could not load Q&A history: {_extract_error(resp)}")
    return resp.json()
