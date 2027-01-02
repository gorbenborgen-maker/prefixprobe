"""Comprehensive regression tests for prefixbrace v0.1.1 fixes and adversarial inputs."""

from __future__ import annotations

import asyncio
import gzip
import io
import json
import struct
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zlib
from contextlib import redirect_stderr
from pathlib import Path

import httpx

from prefixbrace import (
    DriftFinding,
    PrefixAuditor,
    TurnAuditSummary,
    attach_botocore,
    create_proxy_app,
    format_junit,
    format_markdown,
    format_sarif,
    normalize_exchange,
)
from prefixbrace.cli import main as cli_main
from prefixbrace.models import AuditReport
from prefixbrace.parsers import _safe_float, estimate_tokens
from prefixbrace.pricing import estimate_wasted_usd, resolve_provider_spec
from prefixbrace.proxy import (
    _extract_bedrock_eventstream_usage,
    _extract_sse_usage,
    scrub_headers,
    validate_upstream_url,
)


def _encode_eventstream_frame(headers: dict[str, str], payload: bytes) -> bytes:
    """Build a valid binary AWS EventStream frame with CRC32 prelude & message CRC."""
    hdr_buf = bytearray()
    for name, val in headers.items():
        nb = name.encode("utf-8")
        vb = val.encode("utf-8")
        hdr_buf.append(len(nb))
        hdr_buf.extend(nb)
        hdr_buf.append(7)  # string
        hdr_buf.extend(struct.pack(">H", len(vb)))
        hdr_buf.extend(vb)
    headers_len = len(hdr_buf)
    total_len = 12 + headers_len + len(payload) + 4
    prelude = struct.pack(">II", total_len, headers_len)
    prelude_crc = struct.pack(">I", zlib.crc32(prelude) & 0xFFFFFFFF)
    body = prelude + prelude_crc + bytes(hdr_buf) + payload
    msg_crc = struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
    return body + msg_crc


class _FakeEvents:
    def __init__(self) -> None:
        self._handlers: dict[str, dict[str, object]] = {}

    def register(self, event_name: str, handler, unique_id: str | None = None) -> None:
        self._handlers.setdefault(event_name, {})[unique_id or str(id(handler))] = handler

    def unregister(self, event_name: str, unique_id: str | None = None) -> None:
        if unique_id and event_name in self._handlers:
            self._handlers[event_name].pop(unique_id, None)

    def emit(self, event_name: str, **kwargs) -> None:
        for fn in list(self._handlers.get(event_name, {}).values()):
            fn(**kwargs)


class _FakeBedrockClient:
    def __init__(self) -> None:
        self.meta = type("Meta", (), {"events": _FakeEvents()})()


class _FakeHttpResp:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code


class _FakeEventStream:
    def __init__(self, events: list[dict]) -> None:
        self._events = events
        self.closed = False

    def __iter__(self):
        yield from self._events

    def close(self) -> None:
        self.closed = True


class TestBotocoreHookV011(unittest.TestCase):
    def test_converse_stream_wrapping_ttft_usage_and_close_once(self) -> None:
        client = _FakeBedrockClient()
        ep = "/model/us.anthropic.claude-sonnet-4-20250514-v1:0/converse-stream"
        with attach_botocore(client, session_id="stream-s") as probe:
            ctx: dict[str, object] = {}
            client.meta.events.emit(
                "before-call.bedrock-runtime.ConverseStream",
                params={"url_path": ep, "body": b'{"messages": []}'},
                context=ctx,
            )
            raw_stream = _FakeEventStream(
                [
                    {"contentBlockDelta": {"delta": {"text": "Hi"}}},
                    {
                        "metadata": {
                            "usage": {
                                "inputTokens": 50,
                                "cacheReadInputTokens": 1200,
                                "cacheWriteInputTokens": 0,
                            }
                        }
                    },
                ]
            )
            parsed = {"stream": raw_stream}
            client.meta.events.emit(
                "after-call.bedrock-runtime.ConverseStream",
                parsed=parsed,
                context=ctx,
                http_response=_FakeHttpResp(200),
            )
            wrapped = parsed["stream"]
            self.assertIsNot(wrapped, raw_stream)
            events = list(wrapped)
            self.assertEqual(len(events), 2)
            # Calling close() after exhaustion must not double-record
            wrapped.close()
            self.assertTrue(raw_stream.closed)

            rep = probe.report()
            self.assertEqual(rep.total_turns, 1)
            self.assertEqual(rep.total_cache_read_tokens, 1200)
            self.assertEqual(rep.total_input_tokens, 1250)
            self.assertIsNotNone(rep.turns[0].ttft_ms)

    def test_non_2xx_skip_retry_cleanup_and_detach_clears_pending(self) -> None:
        client = _FakeBedrockClient()
        probe = attach_botocore(client)
        # Retry overwrites previous pending key on same context
        ctx: dict[str, object] = {}
        client.meta.events.emit(
            "before-call.bedrock-runtime.Converse",
            params={"url_path": "/model/claude/converse", "body": b"{}"},
            context=ctx,
        )
        first_key = ctx["_prefixbrace_key"]
        client.meta.events.emit(
            "before-call.bedrock-runtime.Converse",
            params={"url_path": "/model/claude/converse", "body": b"{}"},
            context=ctx,
        )
        self.assertNotEqual(first_key, ctx["_prefixbrace_key"])
        self.assertEqual(len(probe._pending), 1)

        # Non-2xx response is skipped without recording
        client.meta.events.emit(
            "after-call.bedrock-runtime.Converse",
            parsed={"usage": {"inputTokens": 999}},
            context=ctx,
            http_response=_FakeHttpResp(429),
        )
        self.assertEqual(probe.report().total_turns, 0)

        # Orphan pending entry is cleared on detach
        client.meta.events.emit(
            "before-call.bedrock-runtime.Converse",
            params={"url_path": "/model/claude/converse", "body": b"{}"},
            context={},
        )
        self.assertEqual(len(probe._pending), 1)
        probe.detach()
        self.assertEqual(len(probe._pending), 0)


class TestProxyV011(unittest.TestCase):
    def test_validate_url_rejects_creds_and_scrub_allows_max_tokens(self) -> None:
        with self.assertRaises(ValueError):
            validate_upstream_url("https://user:pass@example.com")
        out = scrub_headers(
            {
                "x-max-tokens": "4096",
                "x-amz-security-token": "secret-tok",
                "Authorization": "Bearer abc",
            }
        )
        self.assertEqual(out["x-max-tokens"], "4096")
        self.assertEqual(out["x-amz-security-token"], "[REDACTED]")
        self.assertEqual(out["Authorization"], "[REDACTED]")

    def test_binary_bedrock_eventstream_parser_and_sse_merge(self) -> None:
        f1 = _encode_eventstream_frame(
            {":event-type": "contentBlockDelta"}, b'{"delta":{"text":"hi"}}'
        )
        f2 = _encode_eventstream_frame(
            {":event-type": "metadata"},
            json.dumps(
                {
                    "usage": {
                        "inputTokens": 42,
                        "cacheReadInputTokens": 1500,
                        "cacheWriteInputTokens": 0,
                    }
                }
            ).encode("utf-8"),
        )
        parsed = _extract_bedrock_eventstream_usage([f1, f2])
        self.assertEqual(parsed["usage"]["inputTokens"], 42)
        self.assertEqual(parsed["usage"]["cacheReadInputTokens"], 1500)

        # SSE merge must not overwrite non-zero values with 0 or None
        sse = [
            (
                b'data: {"model":"claude","usage":'
                b'{"input_tokens":500,"cache_read_input_tokens":400}}\n'
            ),
            b'data: {"usage":{"input_tokens":0,"cache_read_input_tokens":null}}\n',
            b"data: [DONE]\n",
        ]
        sse_parsed = _extract_sse_usage(sse)
        self.assertEqual(sse_parsed["usage"]["input_tokens"], 500)
        self.assertEqual(sse_parsed["usage"]["cache_read_input_tokens"], 400)

    def test_proxy_canonicalize_inject_usage_content_encoding_non_2xx_and_reset(self) -> None:
        seen_bodies: list[bytes] = []

        async def _mock_upstream(request: httpx.Request) -> httpx.Response:
            seen_bodies.append(request.content)
            if request.url.path == "/err":
                return httpx.Response(500, json={"error": "boom"})
            if request.url.path == "/model/claude/converse-stream":
                frame = _encode_eventstream_frame(
                    {":event-type": "metadata"},
                    b'{"usage":{"inputTokens":10,"cacheReadInputTokens":1200}}',
                )
                return httpx.Response(
                    200,
                    content=gzip.compress(frame),
                    headers={
                        "content-type": "application/vnd.amazon.eventstream",
                        "content-encoding": "gzip",
                    },
                )
            sse_raw = b'data: {"model":"gpt-4.1","usage":{"prompt_tokens":100}}\n\ndata: [DONE]\n\n'
            return httpx.Response(
                200,
                content=gzip.compress(sse_raw),
                headers={
                    "content-type": "text/event-stream",
                    "content-encoding": "gzip",
                },
            )

        async def _run() -> None:
            transport = httpx.MockTransport(_mock_upstream)
            async with httpx.AsyncClient(transport=transport) as http_client:
                app = create_proxy_app(
                    "http://mock.local",
                    http_client=http_client,
                    canonicalize=True,
                    inject_include_usage=True,
                )
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://test"
                ) as tc:
                    payload = {
                        "model": "gpt-4.1",
                        "stream": True,
                        "tools": [
                            {"type": "function", "function": {"name": "zebra", "b": 2, "a": 1}},
                            {"type": "function", "function": {"name": "alpha"}},
                        ],
                        "messages": [{"role": "user", "content": "hi"}],
                    }
                    r_ok = await tc.post("/v1/chat/completions", json=payload)
                    self.assertEqual(r_ok.status_code, 200)
                    self.assertNotIn("content-encoding", r_ok.headers)

                    fwd = json.loads(seen_bodies[0].decode("utf-8"))
                    self.assertEqual(fwd["stream_options"], {"include_usage": True})
                    self.assertEqual(
                        [t["function"]["name"] for t in fwd["tools"]], ["alpha", "zebra"]
                    )
                    self.assertEqual(list(fwd["tools"][1]["function"].keys()), ["a", "b", "name"])

                    r_err = await tc.post("/err", json={"model": "gpt-4.1", "messages": []})
                    self.assertEqual(r_err.status_code, 500)

                    r_es = await tc.post(
                        "/model/claude/converse-stream",
                        json={"messages": [{"role": "user", "content": [{"text": "go"}]}]},
                    )
                    self.assertEqual(r_es.status_code, 200)
                    self.assertNotIn("content-encoding", r_es.headers)

                    rep = (await tc.get("/_prefixbrace/report")).json()
                    # /err skipped -> only 2 turns recorded
                    self.assertEqual(rep["total_turns"], 2)
                    self.assertEqual(rep["total_cache_read_tokens"], 1200)

                    r_reset = await tc.post("/_prefixbrace/reset")
                    self.assertEqual(r_reset.status_code, 200)
                    rep_after = (await tc.get("/_prefixbrace/report")).json()
                    self.assertEqual(rep_after["total_turns"], 0)

        asyncio.run(_run())


class TestEngineParsersPricingV011(unittest.TestCase):
    def test_parsers_edge_cases_and_anthropic_detection(self) -> None:
        self.assertEqual(estimate_tokens([]), 0)
        self.assertEqual(estimate_tokens({}), 0)
        self.assertEqual(estimate_tokens(""), 0)
        self.assertEqual(estimate_tokens(None), 0)
        self.assertIsNone(_safe_float(float("inf")))
        self.assertIsNone(_safe_float(float("nan")))

        # Anthropic cache_control inside tools or messages
        r_tool = normalize_exchange(
            {"tools": [{"name": "t", "cache_control": {"type": "ephemeral"}}], "messages": []}
        )
        self.assertEqual(r_tool.provider, "anthropic")
        r_msg = normalize_exchange(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": "x", "cache_control": {"type": "e"}}],
                    }
                ]
            }
        )
        self.assertEqual(r_msg.provider, "anthropic")

        # Ollama /api/chat parser
        ol = normalize_exchange(
            {"model": "llama3", "messages": [{"role": "user", "content": "hi"}]},
            {"prompt_eval_count": 321},
            endpoint="/api/chat",
        )
        self.assertEqual(ol.provider, "ollama")
        self.assertEqual(ol.input_tokens, 321)

    def test_bedrock_inclusive_tokens_forced_rewrite_and_ttl_1h(self) -> None:
        spec = resolve_provider_spec("bedrock", "us.anthropic.claude-sonnet-4-20250514-v1:0")
        normal_cost = estimate_wasted_usd(1_000_000, spec, forced_rewrite=False)
        rewrite_cost = estimate_wasted_usd(1_000_000, spec, forced_rewrite=True)
        self.assertGreater(rewrite_cost, normal_cost)
        self.assertAlmostEqual(rewrite_cost, 3.75 - 0.30)

        self.assertEqual(
            resolve_provider_spec(
                "bedrock", "anthropic.claude-3-haiku-20240307-v1:0"
            ).min_cacheable_tokens,
            2048,
        )
        self.assertEqual(
            resolve_provider_spec("anthropic", "claude-haiku-4-5").input_per_mtok_usd,
            1.00,
        )

        # ttl: "1h" prevents 420s elapsed from reporting TTL expiration
        auditor = PrefixAuditor()
        sys_text = "Static guidance. " * 260
        cp_1h = {"cachePoint": {"type": "default", "ttl": "1h"}}
        ep = "/model/us.anthropic.claude-sonnet-4-20250514-v1:0/converse"
        req = {
            "system": [{"text": sys_text}, cp_1h],
            "messages": [{"role": "user", "content": [{"text": "hi"}]}],
        }
        auditor.observe(
            normalize_exchange(
                req,
                {"usage": {"inputTokens": 50, "cacheWriteInputTokens": 1400}},
                endpoint=ep,
                turn_index=0,
                timestamp_s=1000.0,
            )
        )
        auditor.observe(
            normalize_exchange(
                req,
                {"usage": {"inputTokens": 50, "cacheWriteInputTokens": 1400}},
                endpoint=ep,
                turn_index=1,
                timestamp_s=1420.0,
            )
        )
        rep = auditor.report()
        self.assertEqual(rep.total_input_tokens, 2900)
        pp009 = [f for f in rep.findings if f.rule_id == "PP009"]
        self.assertEqual(len(pp009), 1)
        self.assertNotIn("TTL", pp009[0].message)

    def test_uncacheable_status_pp006_dedup_and_pp001_regex_precision(self) -> None:
        auditor = PrefixAuditor()
        ep = "/model/us.anthropic.claude-sonnet-4-20250514-v1:0/converse"
        cp = {"cachePoint": {"type": "default"}}
        short_req = {
            "system": [{"text": "Short"}, cp],
            "messages": [{"role": "user", "content": [{"text": "hi"}]}],
        }
        auditor.observe(normalize_exchange(short_req, endpoint=ep, turn_index=0))
        s1 = auditor.observe(normalize_exchange(short_req, endpoint=ep, turn_index=1))
        self.assertEqual(s1.status, "uncacheable")
        rep = auditor.report()
        self.assertEqual(rep.evaluated_turns, 0)
        # PP006 deduplicated per (session_id, pointer)
        self.assertEqual(len([f for f in rep.findings if f.rule_id == "PP006"]), 1)

        # Bare 10-digit IDs must NOT trigger PP001
        aud_id = PrefixAuditor()
        aud_id.observe(
            normalize_exchange(
                {
                    "model": "gpt-4.1",
                    "messages": [{"role": "system", "content": "Order ID: 1700001234"}],
                },
                turn_index=0,
            )
        )
        aud_id.observe(
            normalize_exchange(
                {
                    "model": "gpt-4.1",
                    "messages": [{"role": "system", "content": "Order ID: 1899999999"}],
                },
                turn_index=1,
            )
        )
        self.assertFalse(any(f.rule_id == "PP001" for f in aud_id.report().findings))

        # Date, 32-hex UUID, and request-id DO trigger PP001
        for a, b in (
            ("Date: 2027-01-01", "Date: 2027-01-02"),
            ("trace: 0123456789abcdef0123456789abcdef", "trace: fedcba9876543210fedcba9876543210"),
            ("sess-abcdef", "sess-123456"),
            ("request-id: abcd-1234", "request-id: efgh-5678"),
            ("now: 1700000001", "now: 1700000002"),
        ):
            au = PrefixAuditor()
            au.observe(
                normalize_exchange(
                    {"model": "gpt-4.1", "messages": [{"role": "system", "content": a}]},
                    turn_index=0,
                )
            )
            au.observe(
                normalize_exchange(
                    {"model": "gpt-4.1", "messages": [{"role": "system", "content": b}]},
                    turn_index=1,
                )
            )
            self.assertTrue(
                any(f.rule_id == "PP001" for f in au.report().findings),
                f"Expected PP001 for ({a!r}, {b!r})",
            )


class TestAdversarialReportersAndCliV011(unittest.TestCase):
    def test_deep_json_returns_exit_2_without_recursion_error(self) -> None:
        from unittest.mock import patch

        deep_json = "[" * 1500 + "]" * 1500
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "deep.jsonl"
            p.write_text(deep_json + "\n", encoding="utf-8")
            err = io.StringIO()
            with (
                redirect_stderr(err),
                patch(
                    "prefixbrace.parsers.json.load",
                    side_effect=RecursionError("maximum recursion depth exceeded"),
                ),
            ):
                rc = cli_main(["audit", str(p)])
            self.assertEqual(rc, 2)

    def test_reporters_sanitize_junit_sarif_and_markdown(self) -> None:
        f = DriftFinding(
            rule_id="PP005",
            severity="warning",
            category="SYSTEM_PROMPT_MUTATION",
            turn_index=0,
            session_id="s\x001",
            provider="openai",
            model="gpt-4.1",
            json_pointer="/sys|tem\nline`2",
            message="Bad\x00msg",
            remediation="Fix\x00it",
            source_file=r"C:\my traces\session 1.jsonl",
        )
        rep = AuditReport(
            total_turns=1,
            evaluated_turns=1,
            cache_hits=0,
            cache_misses=1,
            drift_events=1,
            hit_rate=0.0,
            total_input_tokens=100,
            total_cache_read_tokens=0,
            total_cache_write_tokens=0,
            total_invalidated_tokens_est=100,
            total_wasted_usd_est=0.01,
            projected_wasted_usd_per_1k_calls=10.0,
            avg_ttft_hit_ms=None,
            avg_ttft_miss_ms=None,
            findings=[f, f],
            turns=[
                TurnAuditSummary(
                    turn_index=0,
                    session_id="s\x001",
                    provider="openai",
                    model="gpt-4.1",
                    status="drift",
                    shared_prefix_chars=0,
                    shared_prefix_tokens_est=0,
                    input_tokens=100,
                    cache_read_tokens=0,
                    cache_write_tokens=0,
                    wasted_usd_est=0.01,
                    source_file=r"C:\my traces\session 1.jsonl",
                )
            ],
        )
        xml_str = format_junit(rep)
        root = ET.fromstring(xml_str)
        # failures == number of failed testcases (1), <= tests (1)
        self.assertEqual(int(root.attrib["failures"]), 1)

        sarif = json.loads(format_sarif(rep))
        uri = sarif["runs"][0]["results"][0]["locations"][0]["physicalLocation"][
            "artifactLocation"
        ]["uri"]
        self.assertNotIn("\\", uri)
        self.assertIn("session%201.jsonl", uri)

        md = format_markdown(rep)
        self.assertIn("\\|", md)
        self.assertNotIn("/sys|tem\nline", md)

    def test_cli_flag_validation_and_min_turns(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            trace = Path(td) / "t.jsonl"
            trace.write_text(
                json.dumps(
                    {
                        "provider": "openai",
                        "model": "gpt-4.1",
                        "request": {"messages": [{"role": "system", "content": "hi"}]},
                        "response": {"usage": {"prompt_tokens": 10}},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            err = io.StringIO()
            with redirect_stderr(err):
                self.assertEqual(cli_main(["audit", str(trace), "--fail-below-hit-rate", "1.5"]), 2)
                self.assertEqual(cli_main(["audit", str(trace), "--max-wasted-usd", "-1"]), 2)
            self.assertEqual(cli_main(["audit", str(trace), "--min-turns", "3"]), 1)


if __name__ == "__main__":
    unittest.main()


class TestTeamLeadAndAntiLazinessFixes(unittest.TestCase):
    def test_canonicalize_preserves_bedrock_cachepoint_and_non_dict_barriers(self) -> None:
        from prefixbrace.proxy import _canonicalize_request

        req = {
            "toolConfig": {
                "tools": [
                    {"toolSpec": {"name": "zebra", "inputSchema": {"json": {"b": 1, "a": 2}}}},
                    {"toolSpec": {"name": "alpha", "inputSchema": {"json": {"y": 1, "x": 2}}}},
                    {"cachePoint": {"type": "default"}},
                    {"toolSpec": {"name": "delta"}},
                    {"toolSpec": {"name": "beta"}},
                ]
            },
            "tools": [
                {"type": "function", "function": {"name": "zeta"}},
                {"type": "function", "function": {"name": "alpha"}},
                "non-dict-barrier",
                {"type": "function", "function": {"name": "omega"}},
                {"type": "function", "function": {"name": "gamma"}},
            ],
        }
        out = _canonicalize_request(req)
        bedrock_tools = out["toolConfig"]["tools"]
        self.assertEqual(bedrock_tools[0]["toolSpec"]["name"], "alpha")
        self.assertEqual(bedrock_tools[1]["toolSpec"]["name"], "zebra")
        self.assertEqual(bedrock_tools[2], {"cachePoint": {"type": "default"}})
        self.assertEqual(bedrock_tools[3]["toolSpec"]["name"], "beta")
        self.assertEqual(bedrock_tools[4]["toolSpec"]["name"], "delta")

        openai_tools = out["tools"]
        self.assertEqual(openai_tools[0]["function"]["name"], "alpha")
        self.assertEqual(openai_tools[1]["function"]["name"], "zeta")
        self.assertEqual(openai_tools[2], "non-dict-barrier")
        self.assertEqual(openai_tools[3]["function"]["name"], "gamma")
        self.assertEqual(openai_tools[4]["function"]["name"], "omega")

    def test_cli_rejects_nan_and_inf_max_wasted_usd(self) -> None:
        from prefixbrace.cli import main as cli_main

        with redirect_stderr(io.StringIO()):
            self.assertEqual(cli_main(["audit", "--max-wasted-usd", "nan", "nonexistent.jsonl"]), 2)
            self.assertEqual(cli_main(["audit", "--max-wasted-usd", "inf", "nonexistent.jsonl"]), 2)

    def test_botocore_stream_skips_incomplete_and_delegates_attrs(self) -> None:
        from prefixbrace.botocore_hook import _ProbedEventStream

        class FakeStream:
            custom_attr = "ok"

            def __init__(self, events):
                self._events = events

            def __iter__(self):
                yield from self._events

            def close(self):
                pass

        recorded = []

        class FakeProbe:
            def _finalize_turn(self, entry, resp_dict, *, ttft_ms, total_ms):
                recorded.append((resp_dict, ttft_ms, total_ms))

        entry = {"start_mono": 0.0}
        aborted = _ProbedEventStream(
            FakeStream([{"contentBlockDelta": {"delta": {"text": "hi"}}}]),
            FakeProbe(),  # type: ignore[arg-type]
            entry,
        )
        self.assertEqual(aborted.custom_attr, "ok")
        for _ in aborted:
            break
        aborted.close()
        self.assertEqual(recorded, [])

        merged = _ProbedEventStream(
            FakeStream(
                [
                    {"metadata": {"usage": {"inputTokens": 100, "cacheReadInputTokens": 80}}},
                    {"metadata": {"usage": {"inputTokens": 100, "cacheReadInputTokens": 0}}},
                ]
            ),
            FakeProbe(),  # type: ignore[arg-type]
            entry,
        )
        list(merged)
        self.assertEqual(len(recorded), 1)
        self.assertEqual(recorded[0][0]["usage"]["cacheReadInputTokens"], 80)
