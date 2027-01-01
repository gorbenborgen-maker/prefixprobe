"""Zero-proxy botocore event hook for live AWS Bedrock Converse cache auditing."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from prefixprobe.engine import PrefixAuditor
from prefixprobe.models import TurnAuditSummary
from prefixprobe.parsers import normalize_exchange

_PENDING_TTL_S = 600.0
_MAX_PENDING = 1024


def _open_trace_append(path: Path):
    """Open trace JSONL for append with 0o600 permissions and O_NOFOLLOW when available."""
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(path), flags, 0o600)
    return os.fdopen(fd, "a", encoding="utf-8")


def _merge_usage_counts(
    dst: dict[str, Any],
    src: dict[str, Any],
    *,
    _depth: int = 0,
    max_depth: int = 16,
) -> None:
    if _depth >= max_depth:
        return
    for key, val in src.items():
        if isinstance(val, dict):
            existing = dst.get(key)
            if isinstance(existing, dict):
                _merge_usage_counts(existing, val, _depth=_depth + 1, max_depth=max_depth)
            else:
                dst[key] = dict(val)
        elif val is not None and (key not in dst or val != 0):
            dst[key] = val


class _ProbedEventStream:
    """Delegating wrapper for Bedrock ConverseStream EventStream capturing TTFT and usage."""

    def __init__(
        self,
        stream: Any,
        probe: BotocoreProbeHandle,
        entry: dict[str, Any],
    ) -> None:
        self._stream = stream
        self._probe = probe
        self._entry = entry
        self._ttft_ms: float | None = None
        self._usage: dict[str, Any] = {}
        self._lock = threading.Lock()
        self._finalized = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)

    def __enter__(self):
        enter_fn = getattr(self._stream, "__enter__", None)
        if callable(enter_fn):
            enter_fn()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        try:
            exit_fn = getattr(self._stream, "__exit__", None)
            if callable(exit_fn):
                return exit_fn(exc_type, exc, tb)
            return False
        finally:
            self._finalize()

    def _finalize(self) -> None:
        with self._lock:
            if self._finalized:
                return
            self._finalized = True
            usage_copy = dict(self._usage)
            ttft_ms = self._ttft_ms
        if not usage_copy:
            return
        total_ms = (time.perf_counter() - self._entry["start_mono"]) * 1000.0
        eff_ttft = ttft_ms if ttft_ms is not None else total_ms
        self._probe._finalize_turn(
            self._entry,
            {"usage": usage_copy},
            ttft_ms=eff_ttft,
            total_ms=total_ms,
        )

    def __iter__(self):
        try:
            for event in self._stream:
                with self._lock:
                    if self._ttft_ms is None:
                        self._ttft_ms = (
                            time.perf_counter() - self._entry["start_mono"]
                        ) * 1000.0
                    if isinstance(event, dict) and isinstance(event.get("metadata"), dict):
                        meta_usage = event["metadata"].get("usage")
                        if isinstance(meta_usage, dict):
                            _merge_usage_counts(self._usage, meta_usage)
                yield event
        finally:
            self._finalize()

    def close(self) -> None:
        try:
            close_fn = getattr(self._stream, "close", None)
            if callable(close_fn):
                close_fn()
        finally:
            self._finalize()


class BotocoreProbeHandle:
    """Handle returned by `attach_botocore` to inspect reports and detach hooks cleanly."""

    def __init__(
        self,
        client: Any,
        auditor: PrefixAuditor,
        *,
        session_id: str = "bedrock-session",
        trace_path: str | Path | None = None,
    ) -> None:
        self._client = client
        self.auditor = auditor
        self._session_id = session_id
        self._trace_path = Path(trace_path) if trace_path else None
        self._lock = threading.Lock()
        self._io_lock = threading.Lock()
        self._pending: dict[str, dict[str, Any]] = {}
        self._turn_counter = 0
        self._uid = uuid.uuid4().hex[:10]
        self._detached = False

        self._before_id = f"prefixprobe-before-{self._uid}"
        self._after_id = f"prefixprobe-after-{self._uid}"
        self._events = client.meta.events
        for op in ("Converse", "ConverseStream"):
            self._events.register(
                f"before-call.bedrock-runtime.{op}",
                self._on_before_call,
                unique_id=f"{self._before_id}-{op}",
            )
            self._events.register(
                f"after-call.bedrock-runtime.{op}",
                self._on_after_call,
                unique_id=f"{self._after_id}-{op}",
            )

    def _prune_stale_locked(self, now_mono: float) -> None:
        stale = [
            k for k, v in self._pending.items() if (now_mono - v["start_mono"]) > _PENDING_TTL_S
        ]
        for k in stale:
            self._pending.pop(k, None)
        while len(self._pending) >= _MAX_PENDING:
            oldest_key = next(iter(self._pending))
            self._pending.pop(oldest_key, None)

    def _on_before_call(self, params: dict[str, Any], context: dict[str, Any], **_: Any) -> None:
        body = params.get("body")
        req_dict: dict[str, Any] = {}
        if isinstance(body, (bytes, bytearray)):
            try:
                parsed = json.loads(body.decode("utf-8"))
                if isinstance(parsed, dict):
                    req_dict = parsed
            except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
                req_dict = {}
        elif isinstance(body, dict):
            req_dict = body

        raw_url = str(params.get("url_path") or params.get("url") or "")
        url_path = urlsplit(raw_url).path
        call_key = uuid.uuid4().hex
        prev_key = context.get("_prefixprobe_key") if isinstance(context, dict) else None
        if isinstance(context, dict):
            context["_prefixprobe_key"] = call_key
        now_mono = time.perf_counter()
        with self._lock:
            if isinstance(prev_key, str):
                self._pending.pop(prev_key, None)
            self._prune_stale_locked(now_mono)
            self._pending[call_key] = {
                "request": req_dict,
                "endpoint": url_path,
                "start_mono": now_mono,
                "start_wall": time.time(),
            }

    def _finalize_turn(
        self,
        entry: dict[str, Any],
        resp_dict: dict[str, Any],
        *,
        ttft_ms: float,
        total_ms: float,
    ) -> TurnAuditSummary | None:
        record: dict[str, Any] | None = None
        trace_path: Path | None = None
        summary: TurnAuditSummary | None = None
        try:
            with self._lock:
                if self._detached:
                    return None
                turn_idx = self._turn_counter
                self._turn_counter += 1
                norm = normalize_exchange(
                    entry["request"],
                    resp_dict,
                    endpoint=entry["endpoint"],
                    provider="bedrock",
                    session_id=self._session_id,
                    turn_index=turn_idx,
                    ttft_ms=ttft_ms,
                    total_latency_ms=total_ms,
                    timestamp_s=entry["start_wall"],
                    source_file="botocore-hook",
                )
                summary = self.auditor.observe(norm)

                if self._trace_path is not None:
                    trace_path = self._trace_path
                    record = {
                        "provider": norm.provider,
                        "model": norm.model,
                        "session_id": norm.session_id,
                        "turn_index": norm.turn_index,
                        "endpoint": norm.endpoint,
                        "ttft_ms": round(ttft_ms, 2),
                        "total_latency_ms": round(total_ms, 2),
                        "timestamp_s": entry["start_wall"],
                        "request": entry["request"],
                        "response": {"usage": resp_dict.get("usage", {})},
                    }
        except Exception:
            return None

        if trace_path is not None and record is not None:
            try:
                line = json.dumps(record, ensure_ascii=False) + "\n"
                with self._io_lock:
                    with _open_trace_append(trace_path) as fh:
                        fh.write(line)
            except (OSError, TypeError, ValueError, RecursionError):
                pass

        return summary

    def _on_after_call(
        self,
        parsed: dict[str, Any] | None = None,
        context: dict[str, Any] | None = None,
        http_response: Any = None,
        **_: Any,
    ) -> TurnAuditSummary | None:
        call_key = context.get("_prefixprobe_key") if isinstance(context, dict) else None
        if not isinstance(call_key, str):
            return None
        with self._lock:
            entry = self._pending.pop(call_key, None)
        if entry is None:
            return None

        status_code = getattr(http_response, "status_code", 200)
        if isinstance(status_code, int) and status_code >= 300:
            return None

        resp_dict = parsed if isinstance(parsed, dict) else {}
        stream = resp_dict.get("stream")
        if stream is not None and hasattr(stream, "__iter__"):
            resp_dict["stream"] = _ProbedEventStream(stream, self, entry)
            return None

        elapsed_ms = (time.perf_counter() - entry["start_mono"]) * 1000.0
        return self._finalize_turn(entry, resp_dict, ttft_ms=elapsed_ms, total_ms=elapsed_ms)

    def report(self):
        with self._lock:
            return self.auditor.report()

    def detach(self) -> None:
        with self._lock:
            if self._detached:
                return
            self._detached = True
            self._pending.clear()
        for op in ("Converse", "ConverseStream"):
            self._events.unregister(
                f"before-call.bedrock-runtime.{op}",
                unique_id=f"{self._before_id}-{op}",
            )
            self._events.unregister(
                f"after-call.bedrock-runtime.{op}",
                unique_id=f"{self._after_id}-{op}",
            )

    def __enter__(self) -> BotocoreProbeHandle:
        return self

    def __exit__(self, *_: Any) -> None:
        self.detach()


def attach_botocore(
    client: Any,
    *,
    auditor: PrefixAuditor | None = None,
    session_id: str = "bedrock-session",
    trace_path: str | Path | None = None,
) -> BotocoreProbeHandle:
    """Attach live prefix-cache auditing to a boto3 bedrock-runtime client."""
    return BotocoreProbeHandle(
        client,
        auditor or PrefixAuditor(),
        session_id=session_id,
        trace_path=trace_path,
    )
