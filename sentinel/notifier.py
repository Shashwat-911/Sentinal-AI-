"""
SENTINEL AI — Instant External Alert Dispatcher (Day 3 v2.0 Build Sprint)

Sends cooldown-guarded alerts with optional snapshot images and plain-English
Qwen3-VL summaries to Telegram, Discord webhooks, or generic HTTP webhooks.

Safety guarantee:
  POSSIBLE_FALL and safety_concern events are never suppressed by benign AI
  context overrides and always pass alert eligibility immediately (subject only
  to per-track + event cooldown to prevent flood spam).

Configuration via environment variables (no secrets hardcoded):
  - SENTINEL_WEBHOOK_URL     Generic JSON POST webhook (or Discord webhook URL)
  - TELEGRAM_BOT_TOKEN       Telegram Bot API token
  - TELEGRAM_CHAT_ID         Target Telegram chat / channel ID
  - SENTINEL_NOTIFY_TIMEOUT  HTTP timeout in seconds (default: 5)
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

from sentinel.config import SentinelConfig

PRIORITY_SAFETY_EVENTS = {"POSSIBLE_FALL", "SAFETY_CONCERN"}


def build_alert_payload(
    event_category: str,
    track_id: int | str,
    severity: str,
    fused_score: Optional[float] = None,
    ai_classification: Optional[str] = None,
    ai_summary: str = "",
    snapshot_path: Optional[str] = None,
    source: str = "Video",
    video_seconds: Optional[float] = None,
    event_id: Optional[str] = None,
    timestamp_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """Construct a structured, JSON-serializable alert payload."""
    is_safety = (
        str(event_category).upper() in PRIORITY_SAFETY_EVENTS
        or str(ai_classification).lower() == "safety_concern"
    )
    return {
        "event_id": event_id or uuid.uuid4().hex[:12],
        "timestamp_utc": timestamp_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": str(source),
        "video_seconds": round(float(video_seconds), 2) if video_seconds is not None else None,
        "track_id": str(track_id),
        "category": str(event_category),
        "severity": str(severity).upper(),
        "priority": "SAFETY_IMMEDIATE" if is_safety else "STANDARD",
        "fused_score_percent": None if fused_score is None else round(float(fused_score), 1),
        "ai_classification": ai_classification or "unavailable",
        "ai_summary": str(ai_summary).strip() or "No visual AI summary available for this window.",
        "snapshot_path": str(snapshot_path) if snapshot_path else None,
        "system": "SENTINEL AI v2.0",
    }


def format_alert_message(payload: Dict[str, Any]) -> str:
    """Render a crisp plain-text notification message for Telegram/Discord."""
    tag = "SAFETY ALERT" if payload.get("priority") == "SAFETY_IMMEDIATE" else "SURVEILLANCE ALERT"
    score_part = (
        f" | Fused Risk: {payload['fused_score_percent']:.0f}%"
        if payload.get("fused_score_percent") is not None
        else ""
    )
    time_part = (
        f" @ {payload['video_seconds']:.1f}s"
        if payload.get("video_seconds") is not None
        else ""
    )
    lines = [
        f"[{tag}] {payload['category']} ({payload['severity']}){score_part}",
        f"Source: {payload['source']}{time_part} | Target: PERSON #{payload['track_id']}",
        f"AI Context: {payload['ai_classification']}",
        f"Summary: {payload['ai_summary']}",
        f"Event ID: {payload['event_id']} | UTC: {payload['timestamp_utc']}",
    ]
    if payload.get("snapshot_path"):
        lines.append(f"Snapshot: {Path(payload['snapshot_path']).name}")
    return "\n".join(lines)


def should_dispatch(
    event_category: str,
    severity: str,
    ai_classification: Optional[str] = None,
    fused_score_percent: Optional[float] = None,
) -> bool:
    """
    Decide whether an event qualifies for external dispatch.
    Safety events always dispatch immediately regardless of benign AI context.
    """
    cat = str(event_category).upper()
    ai_cls = str(ai_classification or "").lower()
    if cat in PRIORITY_SAFETY_EVENTS or ai_cls == "safety_concern":
        return True
    if ai_cls == "not_suspicious":
        return False
    if fused_score_percent is not None:
        return float(fused_score_percent) >= 50.0
    return str(severity).upper() in {"HIGH", "CRITICAL"} or ai_cls == "suspicious"


def _post_json(url: str, body: Dict[str, Any], timeout: float) -> Tuple[int, str]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "SentinelAI-Notifier/2.0"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return int(getattr(resp, "status", 200)), raw[:300]


def _encode_multipart(fields: Dict[str, str], file_field: str, file_path: Path) -> Tuple[bytes, str]:
    boundary = f"----SentinelBoundary{uuid.uuid4().hex}"
    chunks = []
    for k, v in fields.items():
        chunks.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
            f"{v}\r\n".encode("utf-8")
        )
    data = file_path.read_bytes()
    chunks.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{file_field}"; filename="{file_path.name}"\r\n'
        f"Content-Type: image/jpeg\r\n\r\n".encode("utf-8")
        + data
        + f"\r\n--{boundary}--\r\n".encode("utf-8")
    )
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def _post_telegram_photo(
    token: str, chat_id: str, caption: str, snapshot_path: Path, timeout: float
) -> Tuple[int, str]:
    url = f"https://api.telegram.org/bot{token}/sendPhoto"
    body, content_type = _encode_multipart(
        {"chat_id": chat_id, "caption": caption[:1000]}, "photo", snapshot_path
    )
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": content_type, "User-Agent": "SentinelAI-Notifier/2.0"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return int(getattr(resp, "status", 200)), raw[:300]


class AlertNotifier:
    """Cooldown-guarded multi-channel alert dispatcher with explicit retry & logs."""

    def __init__(
        self,
        webhook_url: Optional[str] = None,
        telegram_token: Optional[str] = None,
        telegram_chat_id: Optional[str] = None,
        cooldown_seconds: Optional[float] = None,
        timeout_seconds: Optional[float] = None,
        retry_delays: Tuple[float, ...] = (2.0, 5.0),
        post_json_fn: Optional[Callable[[str, Dict[str, Any], float], Tuple[int, str]]] = None,
        post_photo_fn: Optional[Callable[[str, str, str, Path, float], Tuple[int, str]]] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ):
        self.webhook_url = (webhook_url if webhook_url is not None else os.getenv("SENTINEL_WEBHOOK_URL", "")).strip()
        self.telegram_token = (
            telegram_token if telegram_token is not None else os.getenv("TELEGRAM_BOT_TOKEN", "")
        ).strip()
        self.telegram_chat_id = (
            telegram_chat_id if telegram_chat_id is not None else os.getenv("TELEGRAM_CHAT_ID", "")
        ).strip()
        self.cooldown_seconds = float(
            SentinelConfig.ALERT_COOLDOWN if cooldown_seconds is None else cooldown_seconds
        )
        env_timeout = os.getenv("SENTINEL_NOTIFY_TIMEOUT", "5")
        self.timeout_seconds = float(env_timeout if timeout_seconds is None else timeout_seconds)
        self.retry_delays = tuple(retry_delays)
        self._post_json = post_json_fn or _post_json
        self._post_photo = post_photo_fn or _post_telegram_photo
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._last_sent: Dict[Tuple[str, str], float] = {}
        self.history: list[Dict[str, Any]] = []

    @property
    def configured_channels(self) -> list[str]:
        channels = []
        if self.webhook_url:
            channels.append("discord_webhook" if "discord.com/api/webhooks" in self.webhook_url else "webhook")
        if self.telegram_token and self.telegram_chat_id:
            channels.append("telegram")
        return channels

    def _on_cooldown(self, track_id: str, category: str) -> bool:
        key = (str(track_id), str(category).upper())
        last = self._last_sent.get(key)
        if last is None:
            return False
        return (self._clock() - last) < self.cooldown_seconds

    def _send_with_retry(self, channel: str, sender: Callable[[], Tuple[int, str]]) -> Dict[str, Any]:
        attempts = 0
        last_err = None
        for delay in (0.0,) + self.retry_delays:
            if delay > 0:
                self._sleep(delay)
            attempts += 1
            try:
                status, response_preview = sender()
                return {
                    "channel": channel,
                    "ok": 200 <= status < 300,
                    "status": status,
                    "attempts": attempts,
                    "error": None if 200 <= status < 300 else response_preview,
                }
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                last_err = str(exc)
        return {
            "channel": channel,
            "ok": False,
            "status": None,
            "attempts": attempts,
            "error": last_err or "unknown notification error",
        }

    def dispatch(self, payload: Dict[str, Any], force: bool = False) -> Dict[str, Any]:
        """
        Attempt alert delivery across configured channels.
        Returns explicit structured status (never silently swallows failures).
        """
        if not force and not should_dispatch(
            payload.get("category", ""),
            payload.get("severity", ""),
            payload.get("ai_classification"),
            payload.get("fused_score_percent"),
        ):
            return {"status": "suppressed", "reason": "below_threshold_or_ai_benign", "results": []}

        track_id = str(payload.get("track_id", "unknown"))
        category = str(payload.get("category", "EVENT")).upper()
        if not force and self._on_cooldown(track_id, category):
            return {"status": "cooldown", "reason": f"within_{self.cooldown_seconds:.1f}s_cooldown", "results": []}

        channels = self.configured_channels
        if not channels:
            record = {
                "status": "unconfigured",
                "reason": "no_notification_channel_configured",
                "event_id": payload.get("event_id"),
                "results": [],
            }
            self.history.append(record)
            return record

        message = format_alert_message(payload)
        results = []

        if self.webhook_url:
            if "discord.com/api/webhooks" in self.webhook_url:
                body: Dict[str, Any] = {"content": message}
                ch = "discord_webhook"
            else:
                body = {"message": message, "alert": payload}
                ch = "webhook"
            results.append(self._send_with_retry(ch, lambda b=body: self._post_json(self.webhook_url, b, self.timeout_seconds)))

        if self.telegram_token and self.telegram_chat_id:
            snap = Path(payload["snapshot_path"]) if payload.get("snapshot_path") else None
            if snap and snap.is_file():
                results.append(
                    self._send_with_retry(
                        "telegram",
                        lambda s=snap: self._post_telegram_photo(
                            self.telegram_token, self.telegram_chat_id, message, s, self.timeout_seconds
                        )
                        if self._post_photo is _post_telegram_photo
                        else self._post_photo(self.telegram_token, self.telegram_chat_id, message, s, self.timeout_seconds),
                    )
                )
            else:
                tg_url = f"https://api.telegram.org/bot{self.telegram_token}/sendMessage"
                tg_body = {"chat_id": self.telegram_chat_id, "text": message}
                results.append(
                    self._send_with_retry(
                        "telegram",
                        lambda u=tg_url, b=tg_body: self._post_json(u, b, self.timeout_seconds),
                    )
                )

        all_ok = all(r["ok"] for r in results)
        any_ok = any(r["ok"] for r in results)
        if any_ok:
            self._last_sent[(track_id, category)] = self._clock()
        outcome = "sent" if all_ok else ("partial" if any_ok else "failed")
        record = {
            "status": outcome,
            "event_id": payload.get("event_id"),
            "timestamp_utc": payload.get("timestamp_utc"),
            "results": results,
        }
        self.history.append(record)
        return record
