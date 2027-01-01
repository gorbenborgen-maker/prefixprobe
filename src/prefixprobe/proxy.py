"""Transparent async HTTP/SSE proxy for live KV/prompt-cache drift auditing."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import re
import struct
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from prefixprobe.engine import PrefixAuditor
from prefixprobe.parsers import normalize_exchange

MAX_REQUEST_BYTES = 10 * 1024 * 1024  # 10 MiB
MAX_RESPONSE_BYTES = 16 * 1024 * 1024  # 16 MiB
_TAIL_BUFFER_BYTES = 256 * 1024  # 256 KiB
_MAX_SESSION_ID_LEN = 128

_HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
        "content-encoding",
        "forwarded",
        "x-forwarded-for",
        "x-forwarded-host",
        "x-forwarded-proto",
    }
)

_SENSITIVE_HEADERS = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "cookie",
        "set-cookie",
        "x-api-key",
        "api-key",
        "x-goog-api-key",
        "x-amz-security-token",
        "x-amz-credential",
    }
)

_SENSITIVE_SUBSTRINGS = (
    "auth",
    "api-key",
    "api_key",
    "apikey",
    "access_key",
    "secret",
    "secret_key",
    "signature",
    "credential",
    "cookie",
    "security-token",
    "access-token",
    "refresh-token",
    "id-token",
    "session-token",
    "private-token",
    "private_token",
    "auth-token",
    "auth_token",
    "custom-token",
    "password",
    "passwd",
    "csrf",
    "xsrf",
    "subscription-key",
    "x-goog-user-project",
    "openai-organization",
)

_CTRL_OR_BS_RE = re.compile(r"[\x00-\x1f\x7f\\]")


def _open_trace_append(path: Path):
    """Open trace JSONL for append with 0o600 permissions and O_NOFOLLOW when available."""
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(path), flags, 0o600)
    return os.fdopen(fd, "a", encoding="utf-8")


def _sanitize_session_id(raw: str | None) -> str:
    if not raw:
        return "default"
    cleaned = _CTRL_OR_BS_RE.sub("", str(raw)).strip()
    if not cleaned:
        return "default"
    return cleaned[:_MAX_SESSION_ID_LEN]


def _connection_hop_by_hop(headers: Any) -> set[str]:
    """Return lowercase header names designated hop-by-hop via Connection header (RFC 9110)."""
    extra: set[str] = set()
    conn_vals = headers.getlist("connection") if hasattr(headers, "getlist") else []
    if not conn_vals:
        raw = headers.get("connection", "")
        if raw:
            conn_vals = [raw]
    for val in conn_vals:
        for tok in str(val).split(","):
            name = tok.strip().lower()
            if name:
                extra.add(name)
    return extra


def _is_safe_proxy_path(*paths: str) -> bool:
    for candidate in paths:
        if not candidate or not candidate.startswith("/"):
            return False
        if "//" in candidate or "\\" in candidate:
            return False
        lower = candidate.lower()
        if "%5c" in lower or "%2f" in lower or "%2e%2e" in lower:
            return False
        if any(seg == ".." for seg in candidate.split("/")):
            return False
    return True


def validate_upstream_url(url: str) -> str:
    """Validate and normalize an upstream base URL (http/https, no creds/query/fragment)."""
    raw = (url or "").strip()
    if not raw or "?" in raw or "#" in raw or _CTRL_OR_BS_RE.search(raw):
        raise ValueError(
            f"Invalid upstream URL (must not contain query, fragment, backslash, or CRLF): {url!r}"
        )
    parsed = urlsplit(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Upstream URL must use http:// or https:// with a valid host: {url!r}")
    if parsed.username or parsed.password or "@" in parsed.netloc:
        raise ValueError(f"Upstream URL must not contain embedded credentials: {url!r}")
    return raw.rstrip("/")


def scrub_headers(headers: dict[str, str]) -> dict[str, str]:
    """Redact credentials, API keys, cookies, and SigV4 auth headers before persisting traces."""
    out: dict[str, str] = {}
    for k, v in headers.items():
        kl = k.lower()
        if kl in _SENSITIVE_HEADERS or any(s in kl for s in _SENSITIVE_SUBSTRINGS):
            out[k] = "[REDACTED]"
        else:
            out[k] = v
    return out


async def _read_bounded_request_body(request: Request, max_bytes: int) -> bytes | None:
    """Read request body incrementally; return None if size exceeds `max_bytes`."""
    cl_header = request.headers.get("content-length")
    if cl_header:
        try:
            if int(cl_header) > max_bytes:
                return None
        except ValueError:
            pass
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > max_bytes:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


async def _read_bounded_response_bytes(
    upstream_resp: httpx.Response, max_bytes: int
) -> bytes | None:
    """Read non-streaming upstream response incrementally; return None if > `max_bytes`."""
    chunks: list[bytes] = []
    total = 0
    async for chunk in upstream_resp.aiter_bytes():
        total += len(chunk)
        if total > max_bytes:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


def _merge_usage(
    dst: dict[str, Any],
    src: dict[str, Any],
    *,
    _depth: int = 0,
    max_depth: int = 16,
) -> None:
    """Merge usage dict without overwriting non-zero counts with 0 or None."""
    if _depth >= max_depth:
        return
    for key, val in src.items():
        if isinstance(val, dict):
            existing = dst.get(key)
            if not isinstance(existing, dict):
                existing = {}
                dst[key] = existing
            _merge_usage(existing, val, _depth=_depth + 1, max_depth=max_depth)
        elif val is None:
            continue
        elif isinstance(val, (int, float)) and not isinstance(val, bool):
            prev = dst.get(key)
            if val != 0 or prev is None:
                dst[key] = val
        else:
            dst[key] = val


def _extract_sse_usage(sse_chunks: list[bytes]) -> dict[str, Any]:
    """Best-effort extraction of final usage JSON from buffered OpenAI/Anthropic SSE chunks."""
    text = b"".join(sse_chunks).decode("utf-8", errors="replace")
    usage: dict[str, Any] = {}
    model = ""
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            obj = json.loads(payload)
        except (json.JSONDecodeError, RecursionError):
            continue
        if not isinstance(obj, dict):
            continue
        if isinstance(obj.get("model"), str) and obj["model"]:
            model = obj["model"]
        if isinstance(obj.get("usage"), dict):
            _merge_usage(usage, obj["usage"])
        msg = obj.get("message")
        if isinstance(msg, dict) and isinstance(msg.get("usage"), dict):
            _merge_usage(usage, msg["usage"])
    result: dict[str, Any] = {}
    if model:
        result["model"] = model
    if usage:
        result["usage"] = usage
    return result


def _parse_eventstream_headers(header_bytes: bytes) -> dict[str, str]:
    """Parse AWS EventStream headers (supports string type 7; skips others safely)."""
    headers: dict[str, str] = {}
    pos = 0
    length = len(header_bytes)
    while pos < length:
        name_len = header_bytes[pos]
        pos += 1
        if pos + name_len > length:
            break
        name = header_bytes[pos : pos + name_len].decode("utf-8", errors="replace")
        pos += name_len
        if pos >= length:
            break
        val_type = header_bytes[pos]
        pos += 1
        if val_type in (0, 1):  # bool_true / bool_false
            continue
        if val_type == 2:  # byte
            pos += 1
        elif val_type == 3:  # short
            pos += 2
        elif val_type == 4:  # int
            pos += 4
        elif val_type in (5, 8):  # long / timestamp
            pos += 8
        elif val_type == 9:  # uuid
            pos += 16
        elif val_type in (6, 7):  # bytes / string
            if pos + 2 > length:
                break
            val_len = struct.unpack(">H", header_bytes[pos : pos + 2])[0]
            pos += 2
            if pos + val_len > length:
                break
            if val_type == 7:
                headers[name] = header_bytes[pos : pos + val_len].decode(
                    "utf-8", errors="replace"
                )
            pos += val_len
        else:
            break
    return headers


def _extract_bedrock_eventstream_usage(chunks: list[bytes]) -> dict[str, Any]:
    """Bounds-checked binary AWS EventStream extractor for ConverseStream metadata.usage."""
    data = b"".join(chunks)
    total_bytes = len(data)
    offset = 0
    usage: dict[str, Any] = {}
    while offset + 16 <= total_bytes:
        total_len, headers_len = struct.unpack(">II", data[offset : offset + 8])
        if total_len < 16 or headers_len > total_len - 16 or offset + total_len > total_bytes:
            break
        headers_start = offset + 12
        headers_end = headers_start + headers_len
        payload_start = headers_end
        payload_end = offset + total_len - 4
        headers = _parse_eventstream_headers(data[headers_start:headers_end])
        if headers.get(":event-type") == "metadata":
            try:
                payload = json.loads(data[payload_start:payload_end].decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
                payload = None
            if isinstance(payload, dict) and isinstance(payload.get("usage"), dict):
                _merge_usage(usage, payload["usage"])
        offset += total_len
    return {"usage": usage} if usage else {}


def _scan_eventstream_tail_usage(tail: bytes) -> dict[str, Any]:
    """Scan an evicted EventStream tail buffer for a valid metadata frame alignment."""
    marker = b":event-type\x07\x00\x08metadata"
    search_from = 0
    while True:
        idx = tail.find(marker, search_from)
        if idx < 0:
            break
        # Frame header starts at least 12 bytes before the :event-type header.
        for start in range(max(0, idx - 128), max(0, idx - 11)):
            if start + 16 > len(tail):
                break
            total_len, headers_len = struct.unpack(">II", tail[start : start + 8])
            if (
                total_len >= 16
                and headers_len <= total_len - 16
                and start + total_len <= len(tail)
                and start + 12 <= idx < start + 12 + headers_len
            ):
                found = _extract_bedrock_eventstream_usage([tail[start : start + total_len]])
                if found.get("usage"):
                    return found
        search_from = idx + len(marker)
    return {}


def _tool_sort_key(tool: Any) -> str:
    if isinstance(tool, dict):
        if isinstance(tool.get("toolSpec"), dict):
            return str(tool["toolSpec"].get("name", ""))
        if isinstance(tool.get("function"), dict):
            return str(tool["function"].get("name", ""))
        if "name" in tool:
            return str(tool.get("name", ""))
    return ""


def _is_tool_barrier(item: Any) -> bool:
    return (
        (not isinstance(item, dict))
        or ("cachePoint" in item)
        or ("cache_control" in item)
        or ("prompt_cache_breakpoint" in item)
    )


def _sort_tools_preserving_barriers(tools: list[Any]) -> list[Any]:
    result: list[Any] = []
    segment: list[dict[str, Any]] = []
    for item in tools:
        if _is_tool_barrier(item):
            if segment:
                result.extend(sorted(segment, key=_tool_sort_key))
                segment = []
            result.append(item)
        else:
            segment.append(item)
    if segment:
        result.extend(sorted(segment, key=_tool_sort_key))
    return result


def _canonicalize_request(req_dict: dict[str, Any]) -> dict[str, Any]:
    out = dict(req_dict)
    if isinstance(out.get("tools"), list):
        out["tools"] = _sort_tools_preserving_barriers(out["tools"])
    tool_cfg = out.get("toolConfig")
    if isinstance(tool_cfg, dict) and isinstance(tool_cfg.get("tools"), list):
        out["toolConfig"] = {
            **tool_cfg,
            "tools": _sort_tools_preserving_barriers(tool_cfg["tools"]),
        }
    return out


def create_proxy_app(
    upstream: str,
    *,
    provider: str = "auto",
    auditor: PrefixAuditor | None = None,
    trace_path: str | Path | None = None,
    timeout_s: float = 120.0,
    http_client: httpx.AsyncClient | None = None,
    max_request_bytes: int = MAX_REQUEST_BYTES,
    max_response_bytes: int = MAX_RESPONSE_BYTES,
    canonicalize: bool = False,
    inject_include_usage: bool = False,
    admin_token: str | None = None,
    redact_bodies: bool = False,
) -> Starlette:
    """Create a Starlette ASGI transparent proxy app that audits every LLM turn."""
    upstream_base = validate_upstream_url(upstream)
    upstream_parts = urlsplit(upstream_base)
    probe = auditor or PrefixAuditor()
    trace_file = Path(trace_path) if trace_path else None
    lock = threading.Lock()
    io_lock = threading.Lock()
    turn_state = {"count": 0}
    owns_client = http_client is None
    client_holder: dict[str, httpx.AsyncClient | None] = {"client": http_client}
    client_init_lock = asyncio.Lock()
    if admin_token is not None and not admin_token.strip():
        raise ValueError("admin_token must be a non-empty string when provided")
    expected_auth = f"Bearer {admin_token}" if admin_token else None

    def _check_admin_auth(request: Request) -> JSONResponse | None:
        if expected_auth is None:
            return None
        supplied = request.headers.get("authorization", "")
        if not hmac.compare_digest(supplied, expected_auth):
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        return None

    async def _ensure_client() -> httpx.AsyncClient:
        client = client_holder["client"]
        if client is not None:
            return client
        async with client_init_lock:
            client = client_holder["client"]
            if client is None:
                client = httpx.AsyncClient(timeout=timeout_s, follow_redirects=False)
                client_holder["client"] = client
            return client

    @asynccontextmanager
    async def _lifespan(_: Starlette) -> AsyncIterator[None]:
        await _ensure_client()
        try:
            yield
        finally:
            if owns_client and client_holder["client"] is not None:
                await client_holder["client"].aclose()
                client_holder["client"] = None

    def _record_turn(
        req_dict: dict[str, Any],
        resp_dict: dict[str, Any],
        *,
        endpoint: str,
        session_id: str,
        ttft_ms: float,
        total_ms: float,
        wall_ts: float,
        req_headers: dict[str, str],
    ) -> None:
        rec: dict[str, Any] | None = None
        try:
            with lock:
                idx = turn_state["count"]
                turn_state["count"] += 1
                norm = normalize_exchange(
                    req_dict,
                    resp_dict,
                    endpoint=endpoint,
                    provider=provider,
                    session_id=session_id,
                    turn_index=idx,
                    ttft_ms=ttft_ms,
                    total_latency_ms=total_ms,
                    timestamp_s=wall_ts,
                    source_file="proxy",
                )
                probe.observe(norm)
                if trace_file is not None:
                    req_payload: dict[str, Any]
                    if redact_bodies:
                        try:
                            canonical = json.dumps(
                                req_dict, sort_keys=True, separators=(",", ":"), default=str
                            )
                        except TypeError:
                            canonical = json.dumps(
                                req_dict, sort_keys=False, separators=(",", ":"), default=str
                            )
                        raw_digest = hashlib.sha256(
                            canonical.encode("utf-8", errors="replace")
                        ).hexdigest()
                        req_payload = {
                            "_redacted": True,
                            "sha256": raw_digest,
                            "tools_count": len(norm.tools),
                            "system_count": len(norm.system),
                            "messages_count": len(norm.messages),
                            "estimated_prefix_tokens": norm.estimated_prefix_tokens,
                        }
                    else:
                        req_payload = req_dict
                    rec = {
                        "provider": norm.provider,
                        "model": norm.model,
                        "session_id": norm.session_id,
                        "turn_index": norm.turn_index,
                        "endpoint": endpoint,
                        "ttft_ms": round(ttft_ms, 2),
                        "total_latency_ms": round(total_ms, 2),
                        "timestamp_s": wall_ts,
                        "headers": scrub_headers(req_headers),
                        "request": req_payload,
                        "response": {"usage": resp_dict.get("usage", {})},
                    }
        except Exception:
            return

        if trace_file is not None and rec is not None:
            try:
                line = json.dumps(rec, ensure_ascii=False) + "\n"
                with io_lock:
                    with _open_trace_append(trace_file) as fh:
                        fh.write(line)
            except Exception:
                return

    async def health(_: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "upstream": upstream_base})

    async def report_endpoint(request: Request) -> JSONResponse:
        denied = _check_admin_auth(request)
        if denied is not None:
            return denied
        with lock:
            data = probe.report().to_dict()
        return JSONResponse(data)

    async def reset_endpoint(request: Request) -> JSONResponse:
        denied = _check_admin_auth(request)
        if denied is not None:
            return denied
        with lock:
            probe.reset()
            turn_state["count"] = 0
        return JSONResponse({"status": "reset"})

    async def proxy_handler(request: Request) -> Response:
        client = await _ensure_client()

        raw_path_bytes = request.scope.get("raw_path")
        if isinstance(raw_path_bytes, (bytes, bytearray)) and raw_path_bytes:
            raw_path = raw_path_bytes.decode("latin-1")
        else:
            raw_path = str(request.scope.get("path", request.url.path))
        scope_path = str(request.scope.get("path", request.url.path))
        path = request.url.path
        if not _is_safe_proxy_path(raw_path, scope_path, path):
            return JSONResponse({"error": "Invalid request path"}, status_code=400)

        query = request.url.query
        target_url = f"{upstream_base}{path}" + (f"?{query}" if query else "")
        target_parts = urlsplit(target_url)
        if (target_parts.scheme, target_parts.netloc) != (
            upstream_parts.scheme,
            upstream_parts.netloc,
        ):
            return JSONResponse({"error": "Invalid request target"}, status_code=400)

        raw_body = await _read_bounded_request_body(request, max_request_bytes)
        if raw_body is None:
            return JSONResponse(
                {"error": f"Request body exceeds {max_request_bytes} byte limit"},
                status_code=413,
            )

        req_dict: dict[str, Any] = {}
        if raw_body:
            try:
                parsed = json.loads(raw_body.decode("utf-8"))
                if isinstance(parsed, dict):
                    req_dict = parsed
            except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
                req_dict = {}

        req_skip = _HOP_BY_HOP | _connection_hop_by_hop(request.headers) | {"x-prefixprobe-session"}
        fwd_headers = {k: v for k, v in request.headers.items() if k.lower() not in req_skip}
        session_id = _sanitize_session_id(request.headers.get("x-prefixprobe-session"))
        lower_path = path.lower()
        is_bedrock_stream = (
            lower_path.endswith("/converse-stream")
            or "/converse-stream/" in lower_path
            or "invoke-with-response-stream" in lower_path
        )
        is_stream_hint = bool(req_dict.get("stream")) or is_bedrock_stream

        forward_body = raw_body
        if req_dict:
            mutated = False
            if inject_include_usage and req_dict.get("stream") and not is_bedrock_stream:
                is_gemini_req = (
                    "generatecontent" in lower_path
                    or "contents" in req_dict
                    or "systemInstruction" in req_dict
                    or "system_instruction" in req_dict
                    or "cachedContent" in req_dict
                )
                is_non_chat = (
                    "anthropic_version" in req_dict
                    or "/v1/messages" in lower_path
                    or "/v1/responses" in lower_path
                    or is_gemini_req
                )
                if not is_non_chat:
                    stream_opts = req_dict.get("stream_options")
                    if not isinstance(stream_opts, dict):
                        req_dict = {**req_dict, "stream_options": {"include_usage": True}}
                        mutated = True
                    elif "include_usage" not in stream_opts:
                        req_dict = {
                            **req_dict,
                            "stream_options": {**stream_opts, "include_usage": True},
                        }
                        mutated = True
            if canonicalize:
                req_dict = _canonicalize_request(req_dict)
                mutated = True
            if mutated:
                encoded = json.dumps(
                    req_dict,
                    ensure_ascii=False,
                    sort_keys=canonicalize,
                    separators=(",", ":"),
                )
                forward_body = encoded.encode("utf-8")
                if canonicalize:
                    req_dict = json.loads(encoded)

        start_mono = time.perf_counter()
        wall_ts = time.time()

        upstream_req = client.build_request(
            request.method,
            target_url,
            headers=fwd_headers,
            content=forward_body,
        )
        try:
            upstream_resp = await client.send(upstream_req, stream=True)
        except httpx.TimeoutException:
            return JSONResponse({"error": "Upstream request timed out"}, status_code=504)
        except httpx.HTTPError:
            return JSONResponse({"error": "Upstream request failed"}, status_code=502)

        resp_skip = _HOP_BY_HOP | _connection_hop_by_hop(upstream_resp.headers)
        resp_headers = {
            k: v for k, v in upstream_resp.headers.items() if k.lower() not in resp_skip
        }
        resp_ct = upstream_resp.headers.get("content-type", "").lower()
        is_eventstream = "application/vnd.amazon.eventstream" in resp_ct or is_bedrock_stream
        is_stream = (
            "text/event-stream" in resp_ct
            or "application/vnd.amazon.eventstream" in resp_ct
            or is_stream_hint
        )
        ok_status = 200 <= upstream_resp.status_code < 300

        if is_stream:

            async def _stream_iter() -> AsyncIterator[bytes]:
                ttft_ms: float | None = None
                captured: list[bytes] = []
                captured_size = 0
                tail = bytearray()
                overflowed = False
                tail_evicted = False
                stream_completed = False
                try:
                    async for chunk in upstream_resp.aiter_bytes():
                        if ttft_ms is None and chunk:
                            ttft_ms = (time.perf_counter() - start_mono) * 1000.0
                        if not overflowed and captured_size + len(chunk) <= max_response_bytes:
                            captured.append(chunk)
                            captured_size += len(chunk)
                        else:
                            overflowed = True
                            tail.extend(chunk)
                            if len(tail) > _TAIL_BUFFER_BYTES:
                                del tail[: len(tail) - _TAIL_BUFFER_BYTES]
                                tail_evicted = True
                        yield chunk
                    stream_completed = True
                except httpx.HTTPError:
                    return
                finally:
                    await upstream_resp.aclose()
                    total_ms = (time.perf_counter() - start_mono) * 1000.0
                    if req_dict and ok_status and stream_completed:
                        if is_eventstream:
                            if overflowed and tail and not tail_evicted:
                                resp_summary = _extract_bedrock_eventstream_usage(
                                    captured + [bytes(tail)]
                                )
                            else:
                                resp_summary = _extract_bedrock_eventstream_usage(captured)
                            if overflowed and tail and not resp_summary.get("usage"):
                                tail_summary = _scan_eventstream_tail_usage(bytes(tail))
                                if tail_summary.get("usage"):
                                    merged_usage = dict(resp_summary.get("usage", {}))
                                    _merge_usage(merged_usage, tail_summary["usage"])
                                    resp_summary = {"usage": merged_usage}
                        else:
                            if overflowed and tail:
                                buf = (
                                    captured + [b"\n", bytes(tail)]
                                    if tail_evicted
                                    else captured + [bytes(tail)]
                                )
                            else:
                                buf = captured
                            resp_summary = _extract_sse_usage(buf)
                        _record_turn(
                            req_dict,
                            resp_summary,
                            endpoint=path,
                            session_id=session_id,
                            ttft_ms=ttft_ms if ttft_ms is not None else total_ms,
                            total_ms=total_ms,
                            wall_ts=wall_ts,
                            req_headers=dict(request.headers),
                        )

            return StreamingResponse(
                _stream_iter(),
                status_code=upstream_resp.status_code,
                headers=resp_headers,
                media_type=upstream_resp.headers.get("content-type"),
            )

        try:
            resp_bytes = await _read_bounded_response_bytes(upstream_resp, max_response_bytes)
        except httpx.TimeoutException:
            return JSONResponse({"error": "Upstream request timed out"}, status_code=504)
        except httpx.HTTPError:
            return JSONResponse({"error": "Upstream request failed"}, status_code=502)
        finally:
            await upstream_resp.aclose()

        if resp_bytes is None:
            return JSONResponse(
                {"error": f"Upstream response exceeds {max_response_bytes} byte limit"},
                status_code=502,
            )

        total_ms = (time.perf_counter() - start_mono) * 1000.0
        resp_dict: dict[str, Any] = {}
        if resp_bytes:
            try:
                parsed_resp = json.loads(resp_bytes.decode("utf-8"))
                if isinstance(parsed_resp, dict):
                    resp_dict = parsed_resp
            except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
                resp_dict = {}

        if req_dict and ok_status:
            _record_turn(
                req_dict,
                resp_dict,
                endpoint=path,
                session_id=session_id,
                ttft_ms=total_ms,
                total_ms=total_ms,
                wall_ts=wall_ts,
                req_headers=dict(request.headers),
            )

        return Response(
            content=resp_bytes,
            status_code=upstream_resp.status_code,
            headers=resp_headers,
            media_type=upstream_resp.headers.get("content-type"),
        )

    routes = [
        Route("/_prefixprobe/health", health, methods=["GET"]),
        Route("/_prefixprobe/report", report_endpoint, methods=["GET"]),
        Route("/_prefixprobe/reset", reset_endpoint, methods=["POST"]),
        Route("/{path:path}", proxy_handler, methods=["GET", "POST", "PUT", "PATCH", "DELETE"]),
    ]
    return Starlette(routes=routes, lifespan=_lifespan)
