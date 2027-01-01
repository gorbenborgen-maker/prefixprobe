"""Wire-format parsers for Bedrock, Anthropic, OpenAI, Gemini, vLLM, SGLang, llama.cpp, Ollama."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from prefixprobe.models import NormalizedRequest

_BEDROCK_MODEL_RE = re.compile(r"/model/([^/?#&]+)/converse(?:-stream)?")
_GEMINI_MODEL_RE = re.compile(r"/models/([^/:?#&]+)")


def estimate_tokens(obj: Any) -> int:
    """Fast, deterministic token estimate (~4 chars/token) for offline prefix sizing."""
    if obj is None or obj == [] or obj == {} or obj == "":
        return 0
    if isinstance(obj, str):
        text = obj
    else:
        try:
            text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        except (TypeError, ValueError, RecursionError):
            return 0
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        n = int(val)
        return n if n >= 0 else default
    except (TypeError, ValueError, OverflowError):
        return default


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) and f >= 0.0 else None
    except (TypeError, ValueError, OverflowError):
        return None


def _has_anthropic_cache_control(req: dict[str, Any]) -> bool:
    for key in ("system", "tools"):
        items = req.get(key)
        if isinstance(items, list) and any(
            isinstance(b, dict) and "cache_control" in b for b in items
        ):
            return True
    msgs = req.get("messages")
    if isinstance(msgs, list):
        for msg in msgs:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if isinstance(content, list) and any(
                isinstance(b, dict) and "cache_control" in b for b in content
            ):
                return True
    return False


def _has_gemini_interaction_usage(resp: dict[str, Any]) -> bool:
    interaction = resp.get("interaction")
    if isinstance(interaction, dict):
        u = interaction.get("usage")
        if isinstance(u, dict) and "total_cached_tokens" in u:
            return True
    return False


def detect_provider(
    endpoint: str = "",
    request_body: dict[str, Any] | None = None,
    response_body: dict[str, Any] | None = None,
    explicit_provider: str = "auto",
) -> str:
    """Infer provider family from endpoint URL, request keys, and response usage shape."""
    if explicit_provider and explicit_provider.lower() != "auto":
        return explicit_provider.lower().strip()

    ep = (endpoint or "").lower()
    req = request_body if isinstance(request_body, dict) else {}
    resp = response_body if isinstance(response_body, dict) else {}

    if "/converse" in ep or "toolConfig" in req or "inferenceConfig" in req:
        return "bedrock"
    if "/v1/messages" in ep or "anthropic_version" in req:
        return "anthropic"
    is_openai_ep = "/v1/chat/completions" in ep or "/v1/responses" in ep
    is_gemini_explicit = (
        "generatecontent" in ep
        or "systemInstruction" in req
        or "system_instruction" in req
        or "cachedContent" in req
        or "usageMetadata" in resp
        or "usage_metadata" in resp
        or _has_gemini_interaction_usage(resp)
    )
    if is_gemini_explicit or (
        "contents" in req and not is_openai_ep and "messages" not in req and "input" not in req
    ):
        return "gemini"
    if "/api/chat" in ep or "prompt_eval_count" in resp or "prompt_eval_cached_count" in resp:
        return "ollama"
    timings = resp.get("timings")
    if isinstance(timings, dict) and ("cache_n" in timings or "prompt_n" in timings):
        return "llamacpp"
    if _has_anthropic_cache_control(req):
        return "anthropic"
    if isinstance(resp.get("usage"), dict):
        u = resp["usage"]
        if "cacheReadInputTokens" in u or "inputTokens" in u:
            return "bedrock"
        if "cache_read_input_tokens" in u or "cache_creation_input_tokens" in u:
            return "anthropic"
    return "openai"



def _first_nonempty_str(mapping: Any, *keys: str) -> str:
    if not isinstance(mapping, dict):
        return ""
    for k in keys:
        val = mapping.get(k)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _extract_model(
    endpoint: str,
    request_body: dict[str, Any],
    response_body: dict[str, Any],
    explicit_model: str = "",
) -> str:
    if isinstance(explicit_model, str) and explicit_model.strip():
        return explicit_model.strip()
    ep_path = urlsplit(endpoint or "").path
    m = _BEDROCK_MODEL_RE.search(ep_path)
    if m:
        return unquote(m.group(1))
    gm = _GEMINI_MODEL_RE.search(ep_path)
    if gm:
        return unquote(gm.group(1))
    for src in (request_body, response_body):
        found = _first_nonempty_str(src, "model", "modelId", "model_id", "modelVersion")
        if found:
            return found
    return "unknown"


def _extract_usage_details(
    provider: str, response_body: dict[str, Any] | None
) -> dict[str, Any]:
    """Extract token counts and provider telemetry details from response payload."""
    out: dict[str, Any] = {
        "input_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "cache_write_ttl_30m_tokens": 0,
        "cache_write_ttl_12h_tokens": 0,
        "has_prompt_tokens_details": False,
    }
    if not isinstance(response_body, dict):
        return out

    usage = response_body.get("usage")
    if not isinstance(usage, dict):
        usage = {}

    if provider == "bedrock":
        out["input_tokens"] = _safe_int(usage.get("inputTokens"))
        out["cache_read_tokens"] = _safe_int(usage.get("cacheReadInputTokens"))
        out["cache_write_tokens"] = _safe_int(usage.get("cacheWriteInputTokens"))
        return out

    if provider == "anthropic":
        out["input_tokens"] = _safe_int(usage.get("input_tokens"))
        out["cache_read_tokens"] = _safe_int(usage.get("cache_read_input_tokens"))
        out["cache_write_tokens"] = _safe_int(usage.get("cache_creation_input_tokens"))
        return out

    if provider == "gemini":
        um = response_body.get("usageMetadata") or response_body.get("usage_metadata")
        if not isinstance(um, dict):
            um = {}
        interaction = response_body.get("interaction")
        iu = (
            interaction.get("usage")
            if isinstance(interaction, dict) and isinstance(interaction.get("usage"), dict)
            else {}
        )
        in_tok = next(
            (
                val
                for val in (
                    _safe_int(um.get("promptTokenCount")),
                    _safe_int(um.get("prompt_token_count")),
                    _safe_int(iu.get("total_input_tokens")),
                    _safe_int(usage.get("total_input_tokens")),
                )
                if val > 0
            ),
            0,
        )
        c_read = next(
            (
                val
                for val in (
                    _safe_int(um.get("cachedContentTokenCount")),
                    _safe_int(um.get("cached_content_token_count")),
                    _safe_int(iu.get("total_cached_tokens")),
                    _safe_int(usage.get("total_cached_tokens")),
                )
                if val > 0
            ),
            0,
        )
        out["input_tokens"] = in_tok
        out["cache_read_tokens"] = c_read
        return out

    if provider == "llamacpp":
        timings = response_body.get("timings")
        if isinstance(timings, dict) and ("cache_n" in timings or "prompt_n" in timings):
            cache_n = _safe_int(timings.get("cache_n"))
            prompt_n = _safe_int(timings.get("prompt_n"))
            out["input_tokens"] = prompt_n + cache_n
            out["cache_read_tokens"] = cache_n
            return out

    if provider == "ollama" and (
        "prompt_eval_count" in response_body or "prompt_eval_cached_count" in response_body
    ):
        out["input_tokens"] = _safe_int(response_body.get("prompt_eval_count"))
        out["cache_read_tokens"] = _safe_int(response_body.get("prompt_eval_cached_count"))
        return out

    # OpenAI (Chat Completions & Responses API) / vLLM / SGLang / Ollama /v1
    in_tok = _safe_int(usage.get("prompt_tokens") or usage.get("input_tokens"))
    has_details = isinstance(usage.get("prompt_tokens_details"), dict) or isinstance(
        usage.get("input_tokens_details"), dict
    )
    details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    if not isinstance(details, dict):
        details = {}
    c_read = _safe_int(details.get("cached_tokens"))
    c_write = _safe_int(usage.get("cache_write_tokens"))
    cw_details = usage.get("cache_write_tokens_details")
    if not isinstance(cw_details, dict):
        cw_details = {}
    ttl_30m = _safe_int(cw_details.get("ttl_30m_tokens"))
    ttl_12h = _safe_int(cw_details.get("ttl_12h_tokens"))
    if c_write == 0 and (ttl_30m > 0 or ttl_12h > 0):
        c_write = ttl_30m + ttl_12h
    out["input_tokens"] = in_tok
    out["cache_read_tokens"] = c_read
    out["cache_write_tokens"] = c_write
    out["cache_write_ttl_30m_tokens"] = ttl_30m
    out["cache_write_ttl_12h_tokens"] = ttl_12h
    out["has_prompt_tokens_details"] = has_details
    return out


def _extract_usage(
    provider: str, response_body: dict[str, Any] | None
) -> tuple[int, int, int]:
    """Return (input_tokens, cache_read_tokens, cache_write_tokens)."""
    d = _extract_usage_details(provider, response_body)
    return d["input_tokens"], d["cache_read_tokens"], d["cache_write_tokens"]


def _strip_cache_control(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: v for k, v in obj.items() if k != "cache_control"}
    return obj


def _collect_bedrock_checkpoints(
    tools: list[Any], system: list[Any], messages: list[Any]
) -> list[dict[str, Any]]:
    checkpoints: list[dict[str, Any]] = []
    running_tokens = 0

    for idx, item in enumerate(tools):
        if isinstance(item, dict) and isinstance(item.get("cachePoint"), dict):
            cp_val = item["cachePoint"]
            checkpoints.append(
                {
                    "section": "tools",
                    "pointer": f"/toolConfig/tools/{idx}/cachePoint",
                    "tokens_before": running_tokens,
                    "ttl": cp_val.get("ttl") or "5m",
                    "explicit_ttl": "ttl" in cp_val and cp_val.get("ttl") is not None,
                }
            )
        else:
            running_tokens += estimate_tokens(item)

    for idx, item in enumerate(system):
        if isinstance(item, dict) and isinstance(item.get("cachePoint"), dict):
            cp_val = item["cachePoint"]
            checkpoints.append(
                {
                    "section": "system",
                    "pointer": f"/system/{idx}/cachePoint",
                    "tokens_before": running_tokens,
                    "ttl": cp_val.get("ttl") or "5m",
                    "explicit_ttl": "ttl" in cp_val and cp_val.get("ttl") is not None,
                }
            )
        else:
            running_tokens += estimate_tokens(item)

    for m_idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            running_tokens += estimate_tokens(msg)
            continue
        content = msg.get("content")
        if isinstance(content, list):
            for c_idx, block in enumerate(content):
                if isinstance(block, dict) and isinstance(block.get("cachePoint"), dict):
                    cp_val = block["cachePoint"]
                    checkpoints.append(
                        {
                            "section": "messages",
                            "pointer": f"/messages/{m_idx}/content/{c_idx}/cachePoint",
                            "tokens_before": running_tokens,
                            "ttl": cp_val.get("ttl") or "5m",
                            "explicit_ttl": "ttl" in cp_val and cp_val.get("ttl") is not None,
                        }
                    )
                else:
                    running_tokens += estimate_tokens(block)
        else:
            running_tokens += estimate_tokens(msg)

    return checkpoints


def _collect_anthropic_checkpoints(
    tools: list[Any], system: list[Any], messages: list[Any]
) -> list[dict[str, Any]]:
    checkpoints: list[dict[str, Any]] = []
    running_tokens = 0

    for idx, item in enumerate(tools):
        running_tokens += estimate_tokens(_strip_cache_control(item))
        if isinstance(item, dict) and isinstance(item.get("cache_control"), dict):
            cp_val = item["cache_control"]
            checkpoints.append(
                {
                    "section": "tools",
                    "pointer": f"/tools/{idx}/cache_control",
                    "tokens_before": running_tokens,
                    "ttl": cp_val.get("ttl") or "5m",
                    "explicit_ttl": "ttl" in cp_val and cp_val.get("ttl") is not None,
                }
            )

    for idx, item in enumerate(system):
        running_tokens += estimate_tokens(_strip_cache_control(item))
        if isinstance(item, dict) and isinstance(item.get("cache_control"), dict):
            cp_val = item["cache_control"]
            checkpoints.append(
                {
                    "section": "system",
                    "pointer": f"/system/{idx}/cache_control",
                    "tokens_before": running_tokens,
                    "ttl": cp_val.get("ttl") or "5m",
                    "explicit_ttl": "ttl" in cp_val and cp_val.get("ttl") is not None,
                }
            )

    for m_idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            running_tokens += estimate_tokens(msg)
            continue
        content = msg.get("content")
        if isinstance(content, list):
            for c_idx, block in enumerate(content):
                running_tokens += estimate_tokens(_strip_cache_control(block))
                if isinstance(block, dict) and isinstance(block.get("cache_control"), dict):
                    cp_val = block["cache_control"]
                    checkpoints.append(
                        {
                            "section": "messages",
                            "pointer": f"/messages/{m_idx}/content/{c_idx}/cache_control",
                            "tokens_before": running_tokens,
                            "ttl": cp_val.get("ttl") or "5m",
                            "explicit_ttl": "ttl" in cp_val and cp_val.get("ttl") is not None,
                        }
                    )
        else:
            running_tokens += estimate_tokens(msg)

    return checkpoints


def _strip_openai_bp(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: v for k, v in obj.items() if k != "prompt_cache_breakpoint"}
    return obj


def _collect_openai_checkpoints(
    tools: list[Any], system: list[Any], messages: list[Any]
) -> list[dict[str, Any]]:
    checkpoints: list[dict[str, Any]] = []
    running_tokens = 0

    def _append_bp(section: str, pointer: str, bp: Any) -> None:
        ttl = bp.get("ttl") if isinstance(bp, dict) else "30m"
        checkpoints.append(
            {
                "section": section,
                "pointer": pointer,
                "tokens_before": running_tokens,
                "ttl": ttl or "30m",
                "explicit_ttl": isinstance(bp, dict) and "ttl" in bp,
            }
        )

    for idx, tool in enumerate(tools):
        running_tokens += estimate_tokens(_strip_openai_bp(tool))
        if isinstance(tool, dict) and "prompt_cache_breakpoint" in tool:
            _append_bp(
                "tools",
                f"/tools/{idx}/prompt_cache_breakpoint",
                tool["prompt_cache_breakpoint"],
            )

    for section, prefix, items in (("system", "/system", system), ("input", "/input", messages)):
        for m_idx, msg in enumerate(items):
            if not isinstance(msg, dict):
                running_tokens += estimate_tokens(msg)
                continue
            if msg.get("type") == "prompt_cache_breakpoint":
                _append_bp(
                    section,
                    f"{prefix}/{m_idx}/prompt_cache_breakpoint",
                    msg.get("prompt_cache_breakpoint"),
                )
                continue
            if "prompt_cache_breakpoint" in msg:
                running_tokens += estimate_tokens(_strip_openai_bp(msg))
                _append_bp(
                    section,
                    f"{prefix}/{m_idx}/prompt_cache_breakpoint",
                    msg.get("prompt_cache_breakpoint"),
                )
                continue
            content = msg.get("content")
            if isinstance(content, list):
                for c_idx, block in enumerate(content):
                    if isinstance(block, dict) and "prompt_cache_breakpoint" in block:
                        running_tokens += estimate_tokens(_strip_openai_bp(block))
                        _append_bp(
                            section,
                            f"{prefix}/{m_idx}/content/{c_idx}/prompt_cache_breakpoint",
                            block.get("prompt_cache_breakpoint"),
                        )
                    else:
                        running_tokens += estimate_tokens(block)
            else:
                running_tokens += estimate_tokens(msg)

    return checkpoints


def _extract_gemini_config(req: dict[str, Any]) -> dict[str, Any]:
    cfg: dict[str, Any] = {}
    gen_cfg = req.get("generationConfig") or req.get("generation_config")
    if isinstance(gen_cfg, dict):
        for k in ("responseMimeType", "response_mime_type", "responseSchema", "response_schema"):
            if k in gen_cfg:
                cfg[f"generationConfig.{k}"] = gen_cfg[k]
        tc = gen_cfg.get("thinkingConfig") or gen_cfg.get("thinking_config")
        if isinstance(tc, dict):
            for k in ("thinkingLevel", "thinking_level"):
                if k in tc:
                    cfg[f"thinkingConfig.{k}"] = tc[k]
    tc_top = req.get("thinkingConfig") or req.get("thinking_config")
    if isinstance(tc_top, dict):
        for k in ("thinkingLevel", "thinking_level"):
            if k in tc_top:
                cfg[f"thinkingConfig.{k}"] = tc_top[k]
    return cfg


def normalize_exchange(
    request_body: dict[str, Any],
    response_body: dict[str, Any] | None = None,
    *,
    endpoint: str = "",
    provider: str = "auto",
    model: str = "",
    session_id: str = "default",
    turn_index: int = 0,
    ttft_ms: float | None = None,
    total_latency_ms: float | None = None,
    timestamp_s: float | None = None,
    source_file: str = "",
) -> NormalizedRequest:
    """Normalize any supported LLM request/response pair into a NormalizedRequest."""
    req = request_body if isinstance(request_body, dict) else {}
    resp = response_body if isinstance(response_body, dict) else {}
    prov = detect_provider(endpoint, req, resp, provider)
    mdl = _extract_model(endpoint, req, resp, model)

    tools: list[Any] = []
    system: list[Any] = []
    messages: list[Any] = []
    checkpoints: list[dict[str, Any]] = []
    config_fp: dict[str, Any] = {}
    uses_top_instructions = False

    if prov == "bedrock":
        tool_cfg = req.get("toolConfig")
        if isinstance(tool_cfg, dict) and isinstance(tool_cfg.get("tools"), list):
            tools = tool_cfg["tools"]
        if isinstance(req.get("system"), list):
            system = req["system"]
        if isinstance(req.get("messages"), list):
            messages = req["messages"]
        checkpoints = _collect_bedrock_checkpoints(tools, system, messages)
    elif prov == "anthropic":
        if isinstance(req.get("tools"), list):
            tools = req["tools"]
        raw_sys = req.get("system")
        if isinstance(raw_sys, list):
            system = raw_sys
        elif isinstance(raw_sys, str) and raw_sys:
            system = [{"type": "text", "text": raw_sys}]
        if isinstance(req.get("messages"), list):
            messages = req["messages"]
        checkpoints = _collect_anthropic_checkpoints(tools, system, messages)
    elif prov == "gemini":
        if isinstance(req.get("tools"), list):
            tools = req["tools"]
        raw_sys = req.get("systemInstruction")
        if raw_sys is None:
            raw_sys = req.get("system_instruction")
        if isinstance(raw_sys, dict):
            system = [raw_sys]
        elif isinstance(raw_sys, list):
            system = raw_sys
        elif isinstance(raw_sys, str) and raw_sys:
            system = [{"parts": [{"text": raw_sys}]}]
        if isinstance(req.get("contents"), list):
            messages = req["contents"]
        elif isinstance(req.get("messages"), list):
            messages = req["messages"]
        config_fp = _extract_gemini_config(req)
    else:
        # OpenAI (Chat Completions & Responses API) / vLLM / SGLang / llama.cpp / Ollama
        if isinstance(req.get("tools"), list):
            tools = req["tools"]
        is_responses_api = (
            "/v1/responses" in (endpoint or "").lower()
            or "input" in req
            or "prompt_cache_options" in req
            or "prompt_cache_key" in req
        )
        raw_msgs = req.get("messages")
        if not isinstance(raw_msgs, list) and isinstance(req.get("input"), list):
            raw_msgs = req["input"]
        elif not isinstance(raw_msgs, list) and isinstance(req.get("input"), str):
            raw_msgs = [{"role": "user", "content": req["input"]}]
        if isinstance(req.get("instructions"), str) and req["instructions"]:
            system.append({"role": "system", "content": req["instructions"]})
            if is_responses_api:
                uses_top_instructions = True
        if isinstance(raw_msgs, list):
            for msg in raw_msgs:
                if isinstance(msg, dict) and msg.get("role") in ("system", "developer"):
                    system.append(msg)
                else:
                    messages.append(msg)
        if is_responses_api:
            checkpoints = _collect_openai_checkpoints(tools, system, messages)

    try:
        raw_tools = json.dumps(tools, ensure_ascii=False, sort_keys=False, separators=(",", ":"))
        raw_system = json.dumps(system, ensure_ascii=False, sort_keys=False, separators=(",", ":"))
        raw_messages = json.dumps(
            messages, ensure_ascii=False, sort_keys=False, separators=(",", ":")
        )
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError(f"Unserializable or excessively nested request JSON: {exc}") from exc

    u_details = _extract_usage_details(prov, resp)
    in_tok = u_details["input_tokens"]
    c_read = u_details["cache_read_tokens"]
    c_write = u_details["cache_write_tokens"]
    est_tokens = estimate_tokens(tools) + estimate_tokens(system) + estimate_tokens(messages)
    if in_tok == 0 and c_read == 0 and c_write == 0:
        in_tok = est_tokens

    return NormalizedRequest(
        provider=prov,
        model=mdl,
        session_id=session_id or "default",
        turn_index=turn_index,
        endpoint=endpoint,
        tools=tools,
        system=system,
        messages=messages,
        raw_tools_json=raw_tools,
        raw_system_json=raw_system,
        raw_messages_json=raw_messages,
        cache_checkpoints=checkpoints,
        estimated_prefix_tokens=est_tokens,
        input_tokens=in_tok,
        cache_read_tokens=c_read,
        cache_write_tokens=c_write,
        ttft_ms=_safe_float(ttft_ms),
        total_latency_ms=_safe_float(total_latency_ms),
        timestamp_s=_safe_float(timestamp_s),
        source_file=source_file,
        has_prompt_tokens_details=u_details["has_prompt_tokens_details"],
        uses_top_level_instructions=uses_top_instructions,
        cache_write_ttl_30m_tokens=u_details["cache_write_ttl_30m_tokens"],
        cache_write_ttl_12h_tokens=u_details["cache_write_ttl_12h_tokens"],
        config_fingerprint=config_fp,
    )


DEFAULT_MAX_TRACE_BYTES = 100 * 1024 * 1024  # 100 MiB


def load_trace_file(
    path: str | Path,
    *,
    provider: str = "auto",
    max_bytes: int = DEFAULT_MAX_TRACE_BYTES,
) -> list[NormalizedRequest]:
    """Load a JSONL trace, JSON array trace, or converse-local VCR cassette file."""
    p = Path(path)
    file_size = p.stat().st_size
    if file_size > max_bytes:
        raise ValueError(
            f"Trace file {p} ({file_size} bytes) exceeds max_bytes limit ({max_bytes} bytes)"
        )
    if file_size == 0:
        return []

    records: list[NormalizedRequest] = []
    source_name = str(p)

    # Peek first non-whitespace character to distinguish JSON array/cassette from JSONL.
    first_char = ""
    with p.open("r", encoding="utf-8") as fh:
        while True:
            ch = fh.read(1)
            if not ch:
                return []
            if not ch.isspace():
                first_char = ch
                break

    if first_char == "[":
        try:
            with p.open("r", encoding="utf-8") as fh:
                doc = json.load(fh)
        except RecursionError as exc:
            raise ValueError(f"JSON nesting too deep in {p}: {exc}") from exc
        if isinstance(doc, list):
            for idx, item in enumerate(doc):
                if isinstance(item, dict):
                    records.append(_parse_trace_item(item, idx, provider, source_name))
        return records

    if first_char == "{":
        # Could be a single-document converse-local VCR cassette OR JSONL.
        doc = None
        try:
            with p.open("r", encoding="utf-8") as fh:
                doc = json.load(fh)
        except json.JSONDecodeError:
            doc = None
        except RecursionError as exc:
            raise ValueError(f"JSON nesting too deep in {p}: {exc}") from exc
        if isinstance(doc, dict) and isinstance(doc.get("interactions"), list):
            for idx, entry in enumerate(doc["interactions"]):
                if not isinstance(entry, dict):
                    continue
                req_obj = entry.get("request") or {}
                resp_obj = entry.get("response") or {}
                body = req_obj.get("body") if isinstance(req_obj, dict) else {}
                rbody = resp_obj.get("body") if isinstance(resp_obj, dict) else {}
                ep = str(req_obj.get("path") or "") if isinstance(req_obj, dict) else ""
                records.append(
                    normalize_exchange(
                        body if isinstance(body, dict) else {},
                        rbody if isinstance(rbody, dict) else {},
                        endpoint=ep,
                        provider=provider if provider != "auto" else "bedrock",
                        model=_first_nonempty_str(entry, "model", "model_id", "modelId"),
                        session_id=str(entry.get("session_id") or p.stem),
                        turn_index=idx,
                        ttft_ms=_safe_float(entry.get("ttft_ms")),
                        total_latency_ms=_safe_float(entry.get("latency_ms")),
                        source_file=source_name,
                    )
                )
            return records
        if isinstance(doc, dict):
            return [_parse_trace_item(doc, 0, provider, source_name)]

    # Stream JSONL line-by-line
    bytes_read = 0
    with p.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            bytes_read += len(line.encode("utf-8", errors="ignore"))
            if bytes_read > max_bytes:
                raise ValueError(
                    f"Trace file {p} exceeded max_bytes limit ({max_bytes} bytes) while reading"
                )
            stripped = line.strip()
            if not stripped:
                continue
            try:
                item = json.loads(stripped)
            except RecursionError as exc:
                raise ValueError(f"JSON nesting too deep on line {idx + 1} of {p}: {exc}") from exc
            if not isinstance(item, dict):
                continue
            records.append(_parse_trace_item(item, idx, provider, source_name))

    return records


def _parse_trace_item(
    item: dict[str, Any], idx: int, provider: str, source_file: str
) -> NormalizedRequest:
    req_body = item.get("request") if isinstance(item.get("request"), dict) else item
    resp_body = item.get("response") if isinstance(item.get("response"), dict) else {}
    return normalize_exchange(
        req_body,
        resp_body,
        endpoint=str(item.get("endpoint") or item.get("path") or ""),
        provider=str(item.get("provider") or provider),
        model=_first_nonempty_str(item, "model", "model_id", "modelId"),
        session_id=str(item.get("session_id") or "default"),
        turn_index=_safe_int(item.get("turn_index"), idx),
        ttft_ms=_safe_float(item.get("ttft_ms")),
        total_latency_ms=_safe_float(item.get("total_latency_ms") or item.get("latency_ms")),
        timestamp_s=_safe_float(item.get("timestamp_s") or item.get("timestamp")),
        source_file=source_file,
    )
