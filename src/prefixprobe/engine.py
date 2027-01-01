"""Byte-exact KV/prompt-cache prefix drift engine and root-cause classifier."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from prefixprobe.models import (
    AuditReport,
    DriftFinding,
    NormalizedRequest,
    TurnAuditSummary,
)
from prefixprobe.parsers import _safe_int, estimate_tokens
from prefixprobe.pricing import PRICING_AS_OF, estimate_wasted_usd, resolve_provider_spec

_ISO_TS_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?\b"
)
_RFC2822_RE = re.compile(
    r"\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun),\s+\d{1,2}\s+"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{4}\s+"
    r"\d{2}:\d{2}:\d{2}\s+(?:GMT|UTC|[+-]\d{4})\b"
)
_UUID_RE = re.compile(
    r"\b(?:[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
    r"|[0-9a-fA-F]{32})\b"
)
_EPOCH_RE = re.compile(
    r"(?i)\b(?:time|ts|epoch|timestamp|now|at|created|updated)[\s:=]+(1[678]\d{8}(?:\d{3})?)\b"
)
_REQ_ID_RE = re.compile(
    r"\b(?:req(?:uest)?|trace|run|corr|sess(?:ion)?)[_-](?:id[\s:=]+)?[A-Za-z0-9]{4,}\b"
    r"|\b(?:trace_id|request-id|request_id|session-id|session_id)[\s:=]+[A-Za-z0-9-]{4,}\b",
    re.IGNORECASE,
)
_INLINE_SECRET_RE = re.compile(
    r"(?:AIza[0-9A-Za-z\-_]{12,}"
    r"|sk-[0-9A-Za-z\-_]{12,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|(?i:Bearer)\s+[0-9A-Za-z\-_.~+/=]{8,})"
)


def _redact_secrets(text: str) -> str:
    return _INLINE_SECRET_RE.sub("[REDACTED]", text)


def _escape_pointer_token(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def _join_pointer(base: str, *parts: str | int) -> str:
    out = base
    for p in parts:
        out += "/" + _escape_pointer_token(str(p))
    return out


def _truncate(val: Any, limit: int = 96) -> str:
    if isinstance(val, str):
        s = val[: max(limit * 4, 512)]
    else:
        try:
            s = json.dumps(val, ensure_ascii=False, separators=(",", ":"))
        except (TypeError, ValueError, RecursionError):
            s = repr(val)[: max(limit * 4, 512)]
    s = _redact_secrets(s.replace("\n", "\\n"))
    return s if len(s) <= limit else s[: limit - 3] + "..."


def _shared_prefix_len(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


def _scalars_equal(a: Any, b: Any) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    try:
        return bool(a == b)
    except RecursionError:
        return a is b


def _find_first_json_diff(
    a: Any,
    b: Any,
    pointer: str = "",
    *,
    _depth: int = 0,
    max_depth: int = 64,
) -> tuple[str, Any, Any] | None:
    """Return (json_pointer, val_a, val_b) for the first structural or key-order difference."""
    if _depth >= max_depth:
        if a is b:
            return None
        try:
            return None if _scalars_equal(a, b) else (pointer or "/", a, b)
        except RecursionError:
            return pointer or "/", "<max-depth>", "<max-depth>"
    if type(a) is not type(b):
        return pointer or "/", a, b
    if isinstance(a, dict):
        keys_a = list(a.keys())
        keys_b = list(b.keys())
        if keys_a != keys_b:
            if set(keys_a) == set(keys_b):
                return pointer or "/", keys_a, keys_b
            for k in keys_a:
                if k not in b:
                    return _join_pointer(pointer, k), a[k], None
            for k in keys_b:
                if k not in a:
                    return _join_pointer(pointer, k), None, b[k]
        for k in keys_a:
            sub = _find_first_json_diff(
                a[k], b[k], _join_pointer(pointer, k), _depth=_depth + 1, max_depth=max_depth
            )
            if sub is not None:
                return sub
        return None
    if isinstance(a, list):
        common = min(len(a), len(b))
        for idx in range(common):
            sub = _find_first_json_diff(
                a[idx], b[idx], _join_pointer(pointer, idx), _depth=_depth + 1, max_depth=max_depth
            )
            if sub is not None:
                return sub
        if len(a) != len(b):
            return (
                _join_pointer(pointer, common),
                (a[common] if len(a) > common else None),
                (b[common] if len(b) > common else None),
            )
        return None
    if not _scalars_equal(a, b):
        return pointer or "/", a, b
    return None


def _has_dynamic_token(text_a: str, text_b: str) -> str | None:
    """Detect if two differing strings diverge on a timestamp, UUID, epoch, or request ID."""
    for label, pattern in (
        ("timestamp", _ISO_TS_RE),
        ("timestamp", _RFC2822_RE),
        ("UUID", _UUID_RE),
        ("Unix epoch", _EPOCH_RE),
        ("request/session ID", _REQ_ID_RE),
    ):
        ma = pattern.findall(text_a)
        mb = pattern.findall(text_b)
        if (ma or mb) and ma != mb:
            return label
    return None


def _tool_names(tools: list[Any]) -> list[str]:
    names: list[str] = []
    for t in tools:
        if not isinstance(t, dict):
            continue
        if "toolSpec" in t and isinstance(t["toolSpec"], dict):
            names.append(str(t["toolSpec"].get("name", "")))
        elif "function" in t and isinstance(t["function"], dict):
            names.append(str(t["function"].get("name", "")))
        elif "name" in t:
            names.append(str(t.get("name", "")))
    return names


def _effective_input_tokens(req: NormalizedRequest) -> int:
    if req.provider in ("bedrock", "anthropic"):
        return req.input_tokens + req.cache_read_tokens + req.cache_write_tokens
    return req.input_tokens


_GPT_62_PLUS_RE = re.compile(
    r"(?i)\bgpt-(?:6[._-][2-9]|6[._-]\d{2,}|[7-9](?:\.\d+)?|\d{2,}(?:\.\d+)?)\b"
)


def _is_gpt_62_plus(model: str) -> bool:
    return bool(_GPT_62_PLUS_RE.search(model or ""))


def _canonical_ttl(raw: Any) -> str:
    val = str(raw or "5m").strip().lower()
    return val if val else "5m"


def _effective_ttl_seconds(checkpoints: list[dict[str, Any]], default_ttl: int) -> int:
    ttl_sec = default_ttl
    for cp in checkpoints:
        raw_ttl = str(cp.get("ttl") or "").strip().lower()
        if raw_ttl == "1h":
            ttl_sec = max(ttl_sec, 3600)
        elif raw_ttl == "5m":
            ttl_sec = max(ttl_sec, 300)
    return ttl_sec


def _safe_sorted_json(obj: Any) -> str | None:
    """Serialize with sorted keys, returning None if keys are incomparable or unserializable."""
    try:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError, RecursionError):
        return None


class PrefixAuditor:
    """Stateful multi-turn KV/prompt-cache prefix drift auditor."""

    def __init__(
        self,
        *,
        max_buckets: int = 1024,
        max_turns: int = 10000,
        max_findings: int = 5000,
    ) -> None:
        self._max_buckets = max(1, max_buckets)
        self._max_turns = max(1, max_turns)
        self._max_findings = max(1, max_findings)
        self._last_by_bucket: dict[tuple[str, str, str], NormalizedRequest] = {}
        self._seen_pp006: set[tuple[str, str, str, str]] = set()
        self._seen_pp010_instr: set[tuple[str, str, str]] = set()
        self._seen_pp011: set[tuple[str, str, str, str]] = set()
        self._seen_pp012: set[tuple[str, str, str]] = set()
        self._findings: list[DriftFinding] = []
        self._turns: list[TurnAuditSummary] = []

    def _store_bucket(self, bucket: tuple[str, str, str], req: NormalizedRequest) -> None:
        if bucket in self._last_by_bucket:
            del self._last_by_bucket[bucket]
        elif len(self._last_by_bucket) >= self._max_buckets:
            oldest = next(iter(self._last_by_bucket))
            del self._last_by_bucket[oldest]
        self._last_by_bucket[bucket] = req

    def _append_findings(self, findings: list[DriftFinding]) -> None:
        if not findings:
            return
        self._findings.extend(findings)
        if len(self._findings) > self._max_findings:
            del self._findings[: len(self._findings) - self._max_findings]

    def _append_turn(self, summary: TurnAuditSummary) -> None:
        self._turns.append(summary)
        if len(self._turns) > self._max_turns:
            del self._turns[: len(self._turns) - self._max_turns]

    def _remember_seen(self, seen: set[Any], key: Any) -> bool:
        if key in seen:
            return False
        if len(seen) >= self._max_buckets * 4:
            seen.clear()
        seen.add(key)
        return True

    def reset(self) -> None:
        self._last_by_bucket.clear()
        self._seen_pp006.clear()
        self._seen_pp010_instr.clear()
        self._seen_pp011.clear()
        self._seen_pp012.clear()
        self._findings.clear()
        self._turns.clear()

    def observe(self, req: NormalizedRequest) -> TurnAuditSummary:
        """Record one normalized LLM turn and emit any cache-drift or config findings."""
        spec = resolve_provider_spec(req.provider, req.model)
        bucket = (req.session_id, req.provider, req.model)
        prev = self._last_by_bucket.get(bucket)
        turn_findings: list[DriftFinding] = []

        if spec.max_checkpoints is not None and len(req.cache_checkpoints) > spec.max_checkpoints:
            turn_findings.append(
                DriftFinding(
                    rule_id="PP007",
                    severity="error",
                    category="CHECKPOINT_LIMIT_EXCEEDED",
                    turn_index=req.turn_index,
                    session_id=req.session_id,
                    provider=req.provider,
                    model=req.model,
                    json_pointer=req.cache_checkpoints[spec.max_checkpoints]["pointer"],
                    message=(
                        f"Request defines {len(req.cache_checkpoints)} cache checkpoints, "
                        f"exceeding {req.provider}'s limit of {spec.max_checkpoints}."
                    ),
                    remediation=(
                        f"Keep at most {spec.max_checkpoints} cache checkpoints placed at stable "
                        "section boundaries (end of tools, end of system, latest stable turn)."
                    ),
                    source_file=req.source_file,
                )
            )

        for cp in req.cache_checkpoints:
            tok_before = _safe_int(cp.get("tokens_before"), 0)
            ptr = str(cp.get("pointer", "/"))
            pp006_key = (req.session_id, req.provider, req.model, ptr)
            if (
                tok_before < spec.min_cacheable_tokens
                and self._remember_seen(self._seen_pp006, pp006_key)
            ):
                turn_findings.append(
                    DriftFinding(
                        rule_id="PP006",
                        severity="warning",
                        category="CHECKPOINT_BELOW_MIN_TOKENS",
                        turn_index=req.turn_index,
                        session_id=req.session_id,
                        provider=req.provider,
                        model=req.model,
                        json_pointer=ptr,
                        message=(
                            f"Cache checkpoint at {cp.get('pointer')} covers ~{tok_before} tokens, "
                            f"below {req.model}'s minimum threshold of {spec.min_cacheable_tokens} "
                            "tokens (provider silently skips caching)."
                        ),
                        remediation=(
                            f"Move the checkpoint after at least {spec.min_cacheable_tokens} "
                            "stable tokens or combine static tool/system definitions before it."
                        ),
                        source_file=req.source_file,
                    )
                )

        if req.provider in ("bedrock", "anthropic") and req.cache_checkpoints:
            seen_5m_ptr: str | None = None
            for cp in req.cache_checkpoints:
                ptr = str(cp.get("pointer", "/"))
                ttl_val = _canonical_ttl(cp.get("ttl"))
                if spec.allowed_ttls is not None and cp.get("explicit_ttl"):
                    nova_key = (req.session_id, req.provider, req.model, f"nova:{ptr}")
                    if ttl_val not in spec.allowed_ttls or ttl_val == "1h":
                        if self._remember_seen(self._seen_pp011, nova_key):
                            turn_findings.append(
                                DriftFinding(
                                    rule_id="PP011",
                                    severity="error",
                                    category="INVALID_CACHE_TTL",
                                    turn_index=req.turn_index,
                                    session_id=req.session_id,
                                    provider=req.provider,
                                    model=req.model,
                                    json_pointer=ptr,
                                    message=(
                                        f"Explicit cache TTL '{ttl_val}' on {req.model} at {ptr} "
                                        "is unsupported (5m-only Nova model; causes Bedrock "
                                        "ValidationException)."
                                    ),
                                    remediation=(
                                        "Remove the explicit 'ttl' field from cachePoint on "
                                        "Amazon Nova models (only default 5m TTL is supported)."
                                    ),
                                    source_file=req.source_file,
                                )
                            )
                if ttl_val == "5m" and seen_5m_ptr is None:
                    seen_5m_ptr = ptr
                elif ttl_val == "1h" and seen_5m_ptr is not None:
                    mix_key = (req.session_id, req.provider, req.model, f"order:{ptr}")
                    if self._remember_seen(self._seen_pp011, mix_key):
                        turn_findings.append(
                            DriftFinding(
                                rule_id="PP011",
                                severity="error",
                                category="MIXED_TTL_ORDERING",
                                turn_index=req.turn_index,
                                session_id=req.session_id,
                                provider=req.provider,
                                model=req.model,
                                json_pointer=ptr,
                                message=(
                                    f"Mixed-TTL ordering error: 1h checkpoint at {ptr} appears "
                                    f"after 5m checkpoint at {seen_5m_ptr}."
                                ),
                                remediation=(
                                    "Order cache checkpoints from longest TTL to shortest: "
                                    "place all 1h checkpoints before any 5m/default checkpoint."
                                ),
                                source_file=req.source_file,
                            )
                        )

        if (
            req.provider == "openai"
            and req.uses_top_level_instructions
            and _is_gpt_62_plus(req.model)
            and self._remember_seen(self._seen_pp010_instr, bucket)
        ):
            turn_findings.append(
                DriftFinding(
                    rule_id="PP010",
                    severity="warning",
                    category="INSTRUCTIONS_UNCACHED_POSITION",
                    turn_index=req.turn_index,
                    session_id=req.session_id,
                    provider=req.provider,
                    model=req.model,
                    json_pointer="/instructions",
                    message=(
                        f"Top-level 'instructions' on {req.model} in Responses API is appended "
                        "after 'input' and billed uncached."
                    ),
                    remediation=(
                        "Move static system instructions into a leading role='developer' or "
                        "role='system' message inside 'input' to keep them in the cached prefix."
                    ),
                    source_file=req.source_file,
                )
            )

        if prev is None:
            self._store_bucket(bucket, req)
            self._append_findings(turn_findings)
            summary = TurnAuditSummary(
                turn_index=req.turn_index,
                session_id=req.session_id,
                provider=req.provider,
                model=req.model,
                status="baseline",
                shared_prefix_chars=0,
                shared_prefix_tokens_est=0,
                input_tokens=req.input_tokens,
                cache_read_tokens=req.cache_read_tokens,
                cache_write_tokens=req.cache_write_tokens,
                wasted_usd_est=0.0,
                ttft_ms=req.ttft_ms,
                finding_ids=[f.rule_id for f in turn_findings],
                source_file=req.source_file,
            )
            self._append_turn(summary)
            return summary

        prev_prefix_str = prev.raw_tools_json + "|" + prev.raw_system_json + "|"
        curr_prefix_str = req.raw_tools_json + "|" + req.raw_system_json + "|"
        shared_chars = _shared_prefix_len(
            prev_prefix_str + prev.raw_messages_json,
            curr_prefix_str + req.raw_messages_json,
        )
        shared_tokens_est = max(0, (shared_chars + 3) // 4)
        prev_effective_in = _effective_input_tokens(prev)
        expected_reusable_tokens = max(prev.estimated_prefix_tokens, prev_effective_in)
        forced_rewrite = bool(req.cache_write_tokens > 0 or prev.cache_checkpoints)
        drift_detected = False

        if prev.raw_tools_json != req.raw_tools_json:
            drift_detected = True
            invalidated = max(1, expected_reusable_tokens)
            wasted = estimate_wasted_usd(
                invalidated,
                spec,
                forced_rewrite=forced_rewrite,
                ttl_12h_tokens=req.cache_write_ttl_12h_tokens,
            )
            prev_sorted = _safe_sorted_json(prev.tools)
            curr_sorted = _safe_sorted_json(req.tools)
            tools_ptr_base = "/toolConfig/tools" if req.provider == "bedrock" else "/tools"
            diff = _find_first_json_diff(prev.tools, req.tools, tools_ptr_base)
            ptr = diff[0] if diff else tools_ptr_base
            bef = _truncate(diff[1]) if diff else ""
            aft = _truncate(diff[2]) if diff else ""
            prev_names = _tool_names(prev.tools)
            curr_names = _tool_names(req.tools)

            if prev_sorted is not None and prev_sorted == curr_sorted:
                turn_findings.append(
                    DriftFinding(
                        rule_id="PP002",
                        severity="error",
                        category="JSON_KEY_ORDER_DRIFT",
                        turn_index=req.turn_index,
                        session_id=req.session_id,
                        provider=req.provider,
                        model=req.model,
                        json_pointer=ptr,
                        message=(
                            f"Tool schema JSON key order changed at {ptr} with identical "
                            f"semantics, busting ~{invalidated} cached prefix tokens."
                        ),
                        remediation=(
                            "Serialize tool schemas with deterministic sorted keys "
                            "(json.dumps(..., sort_keys=True)) or route through CallBrace."
                        ),
                        invalidated_tokens_est=invalidated,
                        wasted_usd_est=wasted,
                        snippet_before=bef,
                        snippet_after=aft,
                        source_file=req.source_file,
                    )
                )
            elif (
                prev_names
                and prev_names != curr_names
                and sorted(prev_names) == sorted(curr_names)
            ):
                turn_findings.append(
                    DriftFinding(
                        rule_id="PP003",
                        severity="error",
                        category="TOOL_ORDER_DRIFT",
                        turn_index=req.turn_index,
                        session_id=req.session_id,
                        provider=req.provider,
                        model=req.model,
                        json_pointer=ptr,
                        message=(
                            f"Tool list order shifted ({prev_names[:3]} -> {curr_names[:3]}), "
                            f"invalidating ~{invalidated} prefix tokens (common MCP merge race)."
                        ),
                        remediation=(
                            "Sort tools deterministically by name before sending requests."
                        ),
                        invalidated_tokens_est=invalidated,
                        wasted_usd_est=wasted,
                        snippet_before=_truncate(prev_names),
                        snippet_after=_truncate(curr_names),
                        source_file=req.source_file,
                    )
                )
            else:
                turn_findings.append(
                    DriftFinding(
                        rule_id="PP004",
                        severity="error",
                        category="TOOL_SCHEMA_MUTATION",
                        turn_index=req.turn_index,
                        session_id=req.session_id,
                        provider=req.provider,
                        model=req.model,
                        json_pointer=ptr,
                        message=(
                            f"Tool definitions mutated mid-session at {ptr}, invalidating "
                            f"~{invalidated} downstream system + conversation tokens."
                        ),
                        remediation=(
                            "Freeze the tool manifest across a session or defer dynamic tool "
                            "discovery to a separate sub-request."
                        ),
                        invalidated_tokens_est=invalidated,
                        wasted_usd_est=wasted,
                        snippet_before=bef,
                        snippet_after=aft,
                        source_file=req.source_file,
                    )
                )

        elif prev.raw_system_json != req.raw_system_json:
            drift_detected = True
            tools_tok = estimate_tokens(req.tools)
            invalidated = max(1, expected_reusable_tokens - tools_tok)
            wasted = estimate_wasted_usd(
                invalidated,
                spec,
                forced_rewrite=forced_rewrite,
                ttl_12h_tokens=req.cache_write_ttl_12h_tokens,
            )
            prev_sorted = _safe_sorted_json(prev.system)
            curr_sorted = _safe_sorted_json(req.system)
            diff = _find_first_json_diff(prev.system, req.system, "/system")
            ptr = diff[0] if diff else "/system"
            bef = _truncate(diff[1]) if diff else ""
            aft = _truncate(diff[2]) if diff else ""
            dyn_kind = (
                _has_dynamic_token(str(diff[1]), str(diff[2]))
                if diff and isinstance(diff[1], str) and isinstance(diff[2], str)
                else None
            )
            if prev_sorted is not None and prev_sorted == curr_sorted:
                turn_findings.append(
                    DriftFinding(
                        rule_id="PP002",
                        severity="error",
                        category="JSON_KEY_ORDER_DRIFT",
                        turn_index=req.turn_index,
                        session_id=req.session_id,
                        provider=req.provider,
                        model=req.model,
                        json_pointer=ptr,
                        message=(
                            f"System block JSON key order changed at {ptr}, busting "
                            f"~{invalidated} cached prefix tokens."
                        ),
                        remediation="Use deterministic key ordering when building system blocks.",
                        invalidated_tokens_est=invalidated,
                        wasted_usd_est=wasted,
                        snippet_before=bef,
                        snippet_after=aft,
                        source_file=req.source_file,
                    )
                )
            elif dyn_kind:
                turn_findings.append(
                    DriftFinding(
                        rule_id="PP001",
                        severity="error",
                        category="DYNAMIC_TIMESTAMP_OR_UUID",
                        turn_index=req.turn_index,
                        session_id=req.session_id,
                        provider=req.provider,
                        model=req.model,
                        json_pointer=ptr,
                        message=(
                            f"Volatile {dyn_kind} inside system prompt at {ptr} broke the "
                            f"cacheable prefix (~{invalidated} tokens invalidated)."
                        ),
                        remediation=(
                            f"Move dynamic {dyn_kind} values out of the system prompt into the "
                            "latest user message (after the cache checkpoint)."
                        ),
                        invalidated_tokens_est=invalidated,
                        wasted_usd_est=wasted,
                        snippet_before=bef,
                        snippet_after=aft,
                        source_file=req.source_file,
                    )
                )
            else:
                turn_findings.append(
                    DriftFinding(
                        rule_id="PP005",
                        severity="warning",
                        category="SYSTEM_PROMPT_MUTATION",
                        turn_index=req.turn_index,
                        session_id=req.session_id,
                        provider=req.provider,
                        model=req.model,
                        json_pointer=ptr,
                        message=(
                            f"System prompt mutated mid-session at {ptr}, invalidating "
                            f"~{invalidated} prefix tokens."
                        ),
                        remediation=(
                            "Keep the static system prompt immutable and append per-turn context "
                            "in the newest user turn."
                        ),
                        invalidated_tokens_est=invalidated,
                        wasted_usd_est=wasted,
                        snippet_before=bef,
                        snippet_after=aft,
                        source_file=req.source_file,
                    )
                )

        elif len(prev.messages) > 0:
            common_len = min(len(prev.messages), len(req.messages))
            hist_diff = _find_first_json_diff(
                prev.messages[:common_len], req.messages[:common_len], "/messages"
            )
            if hist_diff is not None or len(req.messages) < len(prev.messages):
                drift_detected = True
                ptr = hist_diff[0] if hist_diff else f"/messages/{len(req.messages)}"
                bef = _truncate(hist_diff[1]) if hist_diff else f"len={len(prev.messages)}"
                aft = _truncate(hist_diff[2]) if hist_diff else f"len={len(req.messages)}"
                stable_before = estimate_tokens(req.tools) + estimate_tokens(req.system)
                invalidated = max(1, expected_reusable_tokens - stable_before)
                wasted = estimate_wasted_usd(invalidated, spec, forced_rewrite=forced_rewrite)
                turn_findings.append(
                    DriftFinding(
                        rule_id="PP008",
                        severity="warning",
                        category="HISTORY_MUTATION",
                        turn_index=req.turn_index,
                        session_id=req.session_id,
                        provider=req.provider,
                        model=req.model,
                        json_pointer=ptr,
                        message=(
                            f"Prior conversation history mutated or truncated at {ptr}, "
                            f"invalidating ~{invalidated} message prefix tokens."
                        ),
                        remediation=(
                            "Avoid rewriting earlier turns in place; append new messages or "
                            "place a cache checkpoint before the sliding window."
                        ),
                        invalidated_tokens_est=invalidated,
                        wasted_usd_est=wasted,
                        snippet_before=bef,
                        snippet_after=aft,
                        source_file=req.source_file,
                    )
                )

        if (
            not drift_detected
            and req.provider == "gemini"
            and prev.config_fingerprint != req.config_fingerprint
        ):
            changed_keys = sorted(
                k
                for k in set(prev.config_fingerprint) | set(req.config_fingerprint)
                if prev.config_fingerprint.get(k) != req.config_fingerprint.get(k)
            )
            first_key = changed_keys[0] if changed_keys else "generationConfig"
            drift_detected = True
            invalidated = max(1, expected_reusable_tokens)
            wasted = estimate_wasted_usd(invalidated, spec, forced_rewrite=forced_rewrite)
            turn_findings.append(
                DriftFinding(
                    rule_id="PP005",
                    severity="warning",
                    category="SYSTEM_PROMPT_MUTATION",
                    turn_index=req.turn_index,
                    session_id=req.session_id,
                    provider=req.provider,
                    model=req.model,
                    json_pointer="/" + first_key.replace(".", "/"),
                    message=(
                        f"Gemini config '{first_key}' changed mid-session, invalidating "
                        f"~{invalidated} cached prefix tokens."
                    ),
                    remediation=(
                        "Keep generationConfig.responseMimeType, responseSchema, and "
                        "thinkingConfig.thinkingLevel stable across turns in the same session."
                    ),
                    invalidated_tokens_est=invalidated,
                    wasted_usd_est=wasted,
                    snippet_before=_truncate(prev.config_fingerprint.get(first_key)),
                    snippet_after=_truncate(req.config_fingerprint.get(first_key)),
                    source_file=req.source_file,
                )
            )

        telemetry_missing = (
            req.provider in ("vllm", "sglang")
            and req.cache_read_tokens == 0
            and not req.has_prompt_tokens_details
        )
        if (
            not drift_detected
            and spec.requires_explicit_checkpoint
            and not req.cache_checkpoints
            and expected_reusable_tokens >= spec.min_cacheable_tokens
            and req.cache_read_tokens == 0
        ):
            wasted = estimate_wasted_usd(expected_reusable_tokens, spec)
            turn_findings.append(
                DriftFinding(
                    rule_id="PP010",
                    severity="warning",
                    category="MISSING_CACHE_CHECKPOINT",
                    turn_index=req.turn_index,
                    session_id=req.session_id,
                    provider=req.provider,
                    model=req.model,
                    json_pointer="/system",
                    message=(
                        f"Identical ~{expected_reusable_tokens}-token prefix repeated on "
                        f"{req.provider} with zero cache checkpoints configured."
                    ),
                    remediation=(
                        "Add a cachePoint (Bedrock) or cache_control (Anthropic) after your "
                        "static tools/system prefix to unlock up to 90% input token savings."
                    ),
                    invalidated_tokens_est=expected_reusable_tokens,
                    wasted_usd_est=wasted,
                    source_file=req.source_file,
                )
            )
        elif (
            not drift_detected
            and not telemetry_missing
            and expected_reusable_tokens >= spec.min_cacheable_tokens
            and req.cache_read_tokens == 0
            and (not spec.requires_explicit_checkpoint or bool(req.cache_checkpoints))
            and req.provider not in ("ollama",)
        ):
            wasted = estimate_wasted_usd(expected_reusable_tokens, spec)
            ttl_hint = ""
            effective_ttl = _effective_ttl_seconds(req.cache_checkpoints, spec.ttl_seconds)
            if (
                prev.timestamp_s is not None
                and req.timestamp_s is not None
                and (req.timestamp_s - prev.timestamp_s) > effective_ttl
            ):
                elapsed = int(req.timestamp_s - prev.timestamp_s)
                ttl_hint = f" ({elapsed}s elapsed > {effective_ttl}s TTL)"
            turn_findings.append(
                DriftFinding(
                    rule_id="PP009",
                    severity="warning",
                    category="SILENT_CACHE_MISS",
                    turn_index=req.turn_index,
                    session_id=req.session_id,
                    provider=req.provider,
                    model=req.model,
                    json_pointer="/",
                    message=(
                        f"Prefix was byte-identical (~{expected_reusable_tokens} tokens) but "
                        f"provider reported 0 cached read tokens{ttl_hint}."
                    ),
                    remediation=(
                        "Check cache TTL expiration (5m vs 1h on Bedrock/Anthropic), "
                        "cross-region routing consistency, or KV-cache pressure on vLLM/SGLang."
                    ),
                    invalidated_tokens_est=expected_reusable_tokens,
                    wasted_usd_est=wasted,
                    source_file=req.source_file,
                )
            )

        if (
            telemetry_missing
            and req.input_tokens >= 256
            and self._remember_seen(self._seen_pp012, bucket)
        ):
            flag = (
                "--enable-prompt-tokens-details"
                if req.provider == "vllm"
                else "--enable-cache-report"
            )
            turn_findings.append(
                DriftFinding(
                    rule_id="PP012",
                    severity="note",
                    category="CACHE_TELEMETRY_MISSING",
                    turn_index=req.turn_index,
                    session_id=req.session_id,
                    provider=req.provider,
                    model=req.model,
                    json_pointer="/usage",
                    message=(
                        f"{req.provider} multi-turn request ({req.input_tokens} input tokens) "
                        "reported 0 cache_read_tokens with no prompt_tokens_details."
                    ),
                    remediation=(
                        f"Start {req.provider} with {flag} to expose cached token counts "
                        "in API responses."
                    ),
                    source_file=req.source_file,
                )
            )

        turn_wasted = sum(f.wasted_usd_est for f in turn_findings)
        if drift_detected:
            status = "drift"
        elif req.cache_read_tokens > 0:
            status = "hit"
        elif any(f.rule_id in ("PP009", "PP010") for f in turn_findings):
            status = "miss"
        else:
            status = "uncacheable"

        self._store_bucket(bucket, req)
        self._append_findings(turn_findings)
        summary = TurnAuditSummary(
            turn_index=req.turn_index,
            session_id=req.session_id,
            provider=req.provider,
            model=req.model,
            status=status,
            shared_prefix_chars=shared_chars,
            shared_prefix_tokens_est=shared_tokens_est,
            input_tokens=req.input_tokens,
            cache_read_tokens=req.cache_read_tokens,
            cache_write_tokens=req.cache_write_tokens,
            wasted_usd_est=turn_wasted,
            ttft_ms=req.ttft_ms,
            finding_ids=[f.rule_id for f in turn_findings],
            source_file=req.source_file,
        )
        self._append_turn(summary)
        return summary

    def report(self) -> AuditReport:
        """Build an aggregate AuditReport across all observed turns."""
        total_turns = len(self._turns)
        evaluated = [t for t in self._turns if t.status not in ("baseline", "uncacheable")]
        hits = [t for t in evaluated if t.status == "hit"]
        misses = [t for t in evaluated if t.status in ("miss", "drift")]
        drifts = [t for t in evaluated if t.status == "drift"]

        hit_rate = (len(hits) / len(evaluated)) if evaluated else 1.0
        total_in = sum(
            (t.input_tokens + t.cache_read_tokens + t.cache_write_tokens)
            if t.provider in ("bedrock", "anthropic")
            else t.input_tokens
            for t in self._turns
        )
        total_cr = sum(t.cache_read_tokens for t in self._turns)
        total_cw = sum(t.cache_write_tokens for t in self._turns)
        total_inv = sum(f.invalidated_tokens_est for f in self._findings)
        total_wasted = sum(f.wasted_usd_est for f in self._findings)
        proj_1k = (total_wasted / len(evaluated) * 1000.0) if evaluated else 0.0

        hit_ttfts = [t.ttft_ms for t in hits if t.ttft_ms is not None]
        miss_ttfts = [t.ttft_ms for t in misses if t.ttft_ms is not None]
        avg_hit = (sum(hit_ttfts) / len(hit_ttfts)) if hit_ttfts else None
        avg_miss = (sum(miss_ttfts) / len(miss_ttfts)) if miss_ttfts else None

        return AuditReport(
            total_turns=total_turns,
            evaluated_turns=len(evaluated),
            cache_hits=len(hits),
            cache_misses=len(misses),
            drift_events=len(drifts),
            hit_rate=hit_rate,
            total_input_tokens=total_in,
            total_cache_read_tokens=total_cr,
            total_cache_write_tokens=total_cw,
            total_invalidated_tokens_est=total_inv,
            total_wasted_usd_est=total_wasted,
            projected_wasted_usd_per_1k_calls=proj_1k,
            avg_ttft_hit_ms=avg_hit,
            avg_ttft_miss_ms=avg_miss,
            findings=list(self._findings),
            turns=list(self._turns),
            pricing_as_of=PRICING_AS_OF,
        )
