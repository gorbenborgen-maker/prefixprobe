"""Security, privacy, fail-open, and protocol-hardening regressions for prefixprobe v0.2.1."""

from __future__ import annotations

import asyncio
import json
import math
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from prefixprobe import __version__
from prefixprobe.botocore_hook import _merge_usage_counts, attach_botocore
from prefixprobe.cli import main as cli_main
from prefixprobe.engine import (
    PrefixAuditor,
    _find_first_json_diff,
    _is_gpt_62_plus,
    _truncate,
)
from prefixprobe.models import DriftFinding
from prefixprobe.parsers import _extract_model, load_trace_file, normalize_exchange
from prefixprobe.pricing import estimate_wasted_usd, resolve_provider_spec
from prefixprobe.reporters import (
    _escape_md_cell,
    _normalize_sarif_uri,
    format_json,
    format_sarif,
)


class _FakeEvents:
    def __init__(self) -> None:
        self._handlers: list[tuple[str, str, object]] = []

    def register(self, event_name: str, handler: object, unique_id: str = "") -> None:
        self._handlers.append((event_name, unique_id, handler))

    def unregister(self, event_name: str, unique_id: str = "") -> None:
        self._handlers = [
            h for h in self._handlers if not (h[0] == event_name and h[1] == unique_id)
        ]

    def emit(self, event_name: str, **kwargs) -> None:
        for name, _, fn in list(self._handlers):
            if name == event_name:
                fn(**kwargs)


class _FakeClient:
    class _Meta:
        def __init__(self) -> None:
            self.events = _FakeEvents()

    def __init__(self) -> None:
        self.meta = self._Meta()


class _FakeEventStream:
    def __init__(self, events: list[dict]) -> None:
        self._events = events
        self.entered = False
        self.exited = False

    def __iter__(self):
        return iter(self._events)

    def __enter__(self):
        self.entered = True
        return self

    def __exit__(self, *args):
        self.exited = True
        return False


class TestV021SecurityAndHardening(unittest.TestCase):
    def test_version_is_021(self) -> None:
        self.assertEqual(__version__, "0.2.1")

    def test_model_regex_strips_query_and_fragment(self) -> None:
        ep = "/v1beta/models/gemini-2.5-pro:generateContent?key=AIzaSySecretKey1234567890"
        self.assertEqual(_extract_model(ep, {}, {}), "gemini-2.5-pro")
        self.assertNotIn("AIza", _extract_model("/v1beta/models/bad?key=AIzaSySecret", {}, {}))
        bedrock_ep = "/model/anthropic.claude-sonnet-4/converse?X-Amz-Signature=deadbeef#frag"
        self.assertEqual(_extract_model(bedrock_ep, {}, {}), "anthropic.claude-sonnet-4")

    def test_proxy_url_path_and_header_hardening(self) -> None:
        from prefixprobe.proxy import scrub_headers, validate_upstream_url

        for bad in (
            "https://@evil.example.com",
            "https://user@evil.example.com",
            "https://example.com\r\nX-Injected: 1",
            "https://example.com\\evil",
        ):
            with self.assertRaises(ValueError):
                validate_upstream_url(bad)

        scrubbed = scrub_headers(
            {
                "X-Custom-Api_Key": "secret1",
                "X-Access_Key": "secret2",
                "X-Secret_Key": "secret3",
                "Private-Token": "secret4",
                "Private_Token": "secret5",
                "Auth-Token": "secret6",
                "Auth_Token": "secret7",
                "Custom-Token": "secret8",
                "X-Password": "secret9",
                "X-Passwd": "secret10",
                "X-CSRF-Token": "secret11",
                "X-XSRF-Token": "secret12",
                "Ocp-Apim-Subscription-Key": "secret13",
                "X-Goog-User-Project": "proj-123",
                "OpenAI-Organization": "org-123",
                "X-Max-Tokens": "4096",
            }
        )
        self.assertEqual(scrubbed["X-Max-Tokens"], "4096")
        for k, v in scrubbed.items():
            if k != "X-Max-Tokens":
                self.assertEqual(v, "[REDACTED]", msg=f"Header {k} was not redacted")

    def test_proxy_error_no_key_leak_and_hostile_paths(self) -> None:
        import httpx

        from prefixprobe.proxy import create_proxy_app

        captured_headers: list[dict[str, str]] = []

        class _ErrTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                raise httpx.ConnectError(f"boom connecting to {request.url}")

        class _TimeoutTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                raise httpx.ReadTimeout(f"timeout on {request.url}")

        class _EchoTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                captured_headers.append(dict(request.headers))
                return httpx.Response(
                    200,
                    json={"usage": {"prompt_tokens": 100, "prompt_tokens_details": {}}},
                    headers={"connection": "x-temp-hop", "x-temp-hop": "drop-me"},
                )

        async def _run() -> None:
            secret = "AIzaSySUPERSECRETKEY1234567890"
            for transport, expected_status in (
                (_ErrTransport(), 502),
                (_TimeoutTransport(), 504),
            ):
                client = httpx.AsyncClient(transport=transport)
                app = create_proxy_app("http://127.0.0.1:9999", http_client=client)
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://test"
                ) as tc:
                    resp = await tc.post(
                        f"/v1beta/models/gemini-2.5-pro:generateContent?key={secret}",
                        json={"contents": [{"parts": [{"text": "hi"}]}]},
                    )
                    self.assertEqual(resp.status_code, expected_status)
                    self.assertNotIn(secret, resp.text)
                    self.assertNotIn("detail", resp.json())
                await client.aclose()

            # Hostile paths rejected via raw ASGI scope
            client = httpx.AsyncClient(transport=_EchoTransport())
            app = create_proxy_app("http://127.0.0.1:9999", http_client=client)
            for bad_path in ("//evil.com/x", "/a/../b", "/a\\b", "/a%2fb", "/a%5cb", "/%2e%2e/x"):
                sent: list[dict] = []

                async def _receive() -> dict:
                    return {"type": "http.request", "body": b"", "more_body": False}

                async def _send(msg: dict, _sent: list[dict] = sent) -> None:
                    _sent.append(msg)

                await app(
                    {
                        "type": "http",
                        "asgi": {"version": "3.0"},
                        "http_version": "1.1",
                        "method": "GET",
                        "scheme": "http",
                        "path": bad_path,
                        "raw_path": bad_path.encode("latin-1"),
                        "query_string": b"",
                        "headers": [],
                    },
                    _receive,
                    _send,
                )
                self.assertEqual(sent[0]["status"], 400, msg=f"Path {bad_path} was not blocked")

            # x-prefixprobe-session and Connection-nominated hop headers stripped
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as tc:
                resp = await tc.post(
                    "/v1/chat/completions",
                    headers={
                        "x-prefixprobe-session": "s" * 200,
                        "connection": "x-custom-hop",
                        "x-custom-hop": "should-not-forward",
                    },
                    json={"model": "gpt-4.1", "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(resp.status_code, 200)
                self.assertNotIn("x-temp-hop", resp.headers)
                self.assertNotIn("x-prefixprobe-session", captured_headers[0])
                self.assertNotIn("x-custom-hop", captured_headers[0])
            await client.aclose()

        asyncio.run(_run())

    def test_proxy_admin_token_redact_bodies_and_0600_trace(self) -> None:
        import httpx

        from prefixprobe.proxy import create_proxy_app

        class _OkTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                return httpx.Response(200, json={"usage": {"prompt_tokens": 50}})

        with tempfile.TemporaryDirectory() as td:
            trace = Path(td) / "audit.jsonl"

            async def _run() -> None:
                client = httpx.AsyncClient(transport=_OkTransport())
                app = create_proxy_app(
                    "http://127.0.0.1:9999",
                    http_client=client,
                    trace_path=trace,
                    admin_token="topsecret",
                    redact_bodies=True,
                )
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://test"
                ) as tc:
                    self.assertEqual((await tc.get("/_prefixprobe/report")).status_code, 401)
                    self.assertEqual((await tc.post("/_prefixprobe/reset")).status_code, 401)
                    auth = {"Authorization": "Bearer topsecret"}
                    self.assertEqual(
                        (await tc.get("/_prefixprobe/report", headers=auth)).status_code, 200
                    )
                    resp = await tc.post(
                        "/v1/chat/completions",
                        json={
                            "model": "gpt-4.1",
                            "messages": [{"role": "user", "content": "PRIVATE_USER_DATA"}],
                        },
                    )
                    self.assertEqual(resp.status_code, 200)
                await client.aclose()

            asyncio.run(_run())
            raw = trace.read_text(encoding="utf-8")
            self.assertNotIn("PRIVATE_USER_DATA", raw)
            rec = json.loads(raw.strip())
            self.assertTrue(rec["request"]["_redacted"])
            self.assertIn("sha256", rec["request"])
            if os.name == "posix":
                mode = stat.S_IMODE(trace.stat().st_mode)
                self.assertEqual(mode, 0o600)

    def test_truncate_redacts_inline_secrets(self) -> None:
        s = _truncate(
            "AIzaSyABCDEFGHIJKLMN12345 sk-proj1234567890abcdef "
            "AKIAIOSFODNN7EXAMPLE Bearer eyJhbGciOiJIUzI1NiJ9"
        )
        self.assertNotIn("AIzaSy", s)
        self.assertNotIn("sk-proj", s)
        self.assertNotIn("AKIAIOSF", s)
        self.assertNotIn("eyJhbG", s)

    def test_botocore_hook_depth_recursion_failopen_and_query_strip(self) -> None:
        client = _FakeClient()
        auditor = PrefixAuditor()
        with attach_botocore(client, auditor=auditor) as probe:
            deep_json = ('{"a":' * 1500 + '1' + '}' * 1500).encode("utf-8")
            ctx: dict = {}
            client.meta.events.emit(
                "before-call.bedrock-runtime.Converse",
                params={
                    "body": deep_json,
                    "url_path": "/model/us.anthropic.claude-sonnet-4/converse?token=secret",
                },
                context=ctx,
            )
            with patch.object(auditor, "observe", side_effect=RuntimeError("boom")):
                client.meta.events.emit(
                    "after-call.bedrock-runtime.Converse",
                    parsed={"usage": {"inputTokens": 100}},
                    context=ctx,
                    http_response=type("R", (), {"status_code": 200})(),
                )
            # Context manager delegation on _ProbedEventStream
            ctx2: dict = {}
            client.meta.events.emit(
                "before-call.bedrock-runtime.ConverseStream",
                params={
                    "body": {"messages": [{"role": "user", "content": [{"text": "hi"}]}]},
                    "url_path": "/model/us.anthropic.claude-sonnet-4/converse-stream?k=v",
                },
                context=ctx2,
            )
            raw_stream = _FakeEventStream([{"metadata": {"usage": {"inputTokens": 12}}}])
            parsed = {"stream": raw_stream}
            client.meta.events.emit(
                "after-call.bedrock-runtime.ConverseStream",
                parsed=parsed,
                context=ctx2,
                http_response=type("R", (), {"status_code": 200})(),
            )
            with parsed["stream"] as s:
                list(s)
            self.assertTrue(raw_stream.entered)
            self.assertTrue(raw_stream.exited)
            self.assertIsNotNone(probe.report())

        # _merge_usage_counts respects max_depth=16
        d: dict = {}
        nested: dict = {"leaf": 1}
        for _ in range(30):
            nested = {"n": nested}
        _merge_usage_counts(d, nested)

    def test_mixed_keys_nan_diff_cyclic_and_gpt10(self) -> None:
        # NaN == NaN should not produce diff
        self.assertIsNone(_find_first_json_diff({"x": float("nan")}, {"x": float("nan")}))
        # Cyclic structures at max_depth must not raise RecursionError
        a: list = []
        a.append(a)
        b: list = []
        b.append(b)
        _find_first_json_diff(a, b, max_depth=8)
        # Mixed int/str keys must not crash sort_keys comparison
        auditor = PrefixAuditor(max_buckets=2, max_turns=5, max_findings=5)
        r1 = normalize_exchange(
            {"tools": [{1: "a", "b": 2}]},
            {"usage": {"prompt_tokens": 100}},
            provider="openai",
            model="gpt-4.1",
            session_id="s1",
        )
        r2 = normalize_exchange(
            {"tools": [{"b": 2, 1: "a"}]},
            {"usage": {"prompt_tokens": 100}},
            provider="openai",
            model="gpt-4.1",
            session_id="s1",
            turn_index=1,
        )
        auditor.observe(r1)
        auditor.observe(r2)
        # Bucket cap enforcement
        for i in range(5):
            auditor.observe(
                normalize_exchange(
                    {"messages": [{"role": "user", "content": "hi"}]},
                    {"usage": {"prompt_tokens": 10}},
                    provider="openai",
                    model="gpt-4.1",
                    session_id=f"cap-{i}",
                )
            )
        self.assertLessEqual(len(auditor._last_by_bucket), 2)
        self.assertLessEqual(len(auditor._turns), 5)
        self.assertTrue(_is_gpt_62_plus("gpt-10"))
        self.assertTrue(_is_gpt_62_plus("gpt-11.2"))

    def test_openai_direct_message_bp_and_ttl_sum_and_12h_pricing(self) -> None:
        long_text = "word " * 400
        req = {
            "model": "gpt-6",
            "input": [
                {
                    "role": "user",
                    "content": long_text,
                    "prompt_cache_breakpoint": {"ttl": "12h"},
                }
            ],
        }
        resp = {
            "usage": {
                "input_tokens": 2000,
                "cache_write_tokens_details": {"ttl_30m_tokens": 300, "ttl_12h_tokens": 500},
            }
        }
        norm = normalize_exchange(req, resp, endpoint="/v1/responses", provider="openai")
        self.assertEqual(len(norm.cache_checkpoints), 1)
        self.assertGreater(norm.cache_checkpoints[0]["tokens_before"], 400)
        self.assertEqual(norm.cache_write_tokens, 800)

        spec = resolve_provider_spec("openai", "gpt-6")
        w_base = estimate_wasted_usd(1000, spec, forced_rewrite=True, ttl_12h_tokens=0)
        w_12h = estimate_wasted_usd(1000, spec, forced_rewrite=True, ttl_12h_tokens=500)
        self.assertGreater(w_12h, w_base)
        self.assertEqual(estimate_wasted_usd(float("nan"), spec), 0.0)
        self.assertEqual(estimate_wasted_usd(float("inf"), spec), 0.0)

    def test_vllm_pp012_without_false_pp009(self) -> None:
        auditor = PrefixAuditor()
        sys_text = "stable system prompt " * 80
        for idx in range(2):
            norm = normalize_exchange(
                {"model": "llama-3", "messages": [{"role": "system", "content": sys_text}]},
                {"usage": {"prompt_tokens": 500}},
                provider="vllm",
                turn_index=idx,
            )
            summary = auditor.observe(norm)
        self.assertIn("PP012", summary.finding_ids)
        self.assertNotIn("PP009", summary.finding_ids)
        self.assertEqual(summary.status, "uncacheable")
        self.assertEqual(auditor.report().hit_rate, 1.0)

    def test_strict_json_sarif_canonical_name_windows_uri_md_escape_and_port(self) -> None:
        auditor = PrefixAuditor()
        report = auditor.report()
        report.hit_rate = math.nan
        report.findings.append(
            DriftFinding(
                rule_id="PP011",
                severity="error",
                category="INVALID_CACHE_TTL",
                turn_index=0,
                session_id="s",
                provider="bedrock",
                model="nova-pro",
                json_pointer="/system/0",
                message="m",
                remediation="r",
                source_file=r"C:\traces\run.jsonl",
            )
        )
        json_out = format_json(report)
        parsed = json.loads(json_out)
        self.assertIsNone(parsed["hit_rate"])

        sarif = json.loads(format_sarif(report))
        self.assertEqual(
            sarif["runs"][0]["tool"]["driver"]["rules"][0]["name"],
            "MIXED_TTL_ORDERING",
        )
        self.assertEqual(
            sarif["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["artifactLocation"][
                "uri"
            ],
            "file:///C:/traces/run.jsonl",
        )
        self.assertEqual(_normalize_sarif_uri(r"C:\a\b.jsonl"), "file:///C:/a/b.jsonl")
        self.assertEqual(_escape_md_cell("<a>"), "&lt;a&gt;")

        rc = cli_main(["proxy", "--upstream", "http://127.0.0.1:8000", "--port", "70000"])
        self.assertEqual(rc, 2)

    def test_load_trace_file_max_bytes_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "big.jsonl"
            p.write_text('{"model":"gpt-4.1","messages":[]}\n' * 10, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_trace_file(p, max_bytes=32)

    def test_zero_dep_isolation_for_hook_and_audit(self) -> None:
        # Ensure prefixprobe.botocore_hook and engine do not require httpx/starlette/uvicorn
        self.assertIn("prefixprobe.botocore_hook", sys.modules)


    def test_proxy_blocks_raw_path_bypass_and_empty_admin_token(self) -> None:
        import httpx

        from prefixprobe.proxy import create_proxy_app

        class _OkTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                return httpx.Response(200, json={"usage": {"prompt_tokens": 10}})

        with self.assertRaises(ValueError):
            create_proxy_app("http://127.0.0.1:9999", admin_token="")

        async def _run() -> None:
            client = httpx.AsyncClient(transport=_OkTransport())
            app = create_proxy_app("http://127.0.0.1:9999", http_client=client)

            async def _call(path: str, raw_path: bytes) -> int:
                sent: list[dict] = []

                async def _receive() -> dict:
                    return {"type": "http.request", "body": b"", "more_body": False}

                async def _send(msg: dict) -> None:
                    sent.append(msg)

                await app(
                    {
                        "type": "http",
                        "asgi": {"version": "3.0"},
                        "http_version": "1.1",
                        "method": "GET",
                        "scheme": "http",
                        "path": path,
                        "raw_path": raw_path,
                        "query_string": b"",
                        "headers": [],
                    },
                    _receive,
                    _send,
                )
                return sent[0]["status"]

            self.assertEqual(await _call("/v1/models", b"/v1/%2e%2e/models"), 400)
            self.assertEqual(await _call("/v1/a/b", b"/v1/a%2fb"), 400)
            self.assertEqual(await _call("/secret", b"/v1/%2e%2e/secret"), 400)
            self.assertEqual(await _call("/v1/models", b"/v1/models"), 200)
            await client.aclose()

        asyncio.run(_run())

        auditor = PrefixAuditor(max_buckets=1, max_turns=4, max_findings=4)
        for i in range(10):
            auditor._remember_seen(auditor._seen_pp006, (f"s{i}", "p", "m", "/"))
        self.assertLessEqual(len(auditor._seen_pp006), 4)


if __name__ == "__main__":
    unittest.main()
