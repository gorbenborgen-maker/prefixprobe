"""Regression tests for Verifier audit findings (proxy limits, errors, CLI, JUnit, hook)."""

from __future__ import annotations

import asyncio
import io
import tempfile
import unittest
import xml.etree.ElementTree as ET
from contextlib import redirect_stderr
from pathlib import Path

import httpx

from prefixprobe import PrefixAuditor, attach_botocore, create_proxy_app, normalize_exchange
from prefixprobe.cli import main as cli_main
from prefixprobe.proxy import scrub_headers
from prefixprobe.reporters import format_junit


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


class _FakeClient:
    def __init__(self) -> None:
        self.meta = type("Meta", (), {"events": _FakeEvents()})()


class TestHardeningRegressions(unittest.TestCase):
    def test_proxy_bounded_request_413_and_response_502(self) -> None:
        async def _big_upstream(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=b"x" * 2048)

        async def _run() -> tuple[int, int]:
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(_big_upstream)
            ) as http_client:
                app = create_proxy_app(
                    "http://mock-upstream.local",
                    http_client=http_client,
                    max_request_bytes=128,
                    max_response_bytes=512,
                )
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://test"
                ) as tc:
                    r_big_req = await tc.post("/v1/chat/completions", content=b"a" * 256)
                    r_big_resp = await tc.post("/v1/chat/completions", content=b"{}")
                    return r_big_req.status_code, r_big_resp.status_code

        req_code, resp_code = asyncio.run(_run())
        self.assertEqual(req_code, 413)
        self.assertEqual(resp_code, 502)

    def test_proxy_upstream_connect_error_502_and_timeout_504(self) -> None:
        async def _err_upstream(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/timeout":
                raise httpx.ReadTimeout("timed out")
            raise httpx.ConnectError("connection refused")

        async def _run() -> tuple[int, int]:
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(_err_upstream)
            ) as http_client:
                app = create_proxy_app("http://mock-upstream.local", http_client=http_client)
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://test"
                ) as tc:
                    r502 = await tc.post("/v1/chat/completions", content=b"{}")
                    r504 = await tc.post("/timeout", content=b"{}")
                    return r502.status_code, r504.status_code

        c502, c504 = asyncio.run(_run())
        self.assertEqual(c502, 502)
        self.assertEqual(c504, 504)

    def test_scrub_headers_covers_cloud_api_keys_and_cookies(self) -> None:
        out = scrub_headers(
            {
                "api-key": "az-123",
                "x-goog-api-key": "AIza-123",
                "x-amz-credential": "AKIA/2027",
                "Cookie": "sid=abc",
                "user-agent": "prefixprobe-test",
            }
        )
        self.assertEqual(out["api-key"], "[REDACTED]")
        self.assertEqual(out["x-goog-api-key"], "[REDACTED]")
        self.assertEqual(out["x-amz-credential"], "[REDACTED]")
        self.assertEqual(out["Cookie"], "[REDACTED]")
        self.assertEqual(out["user-agent"], "prefixprobe-test")

    def test_cli_audit_missing_and_malformed_trace_returns_2(self) -> None:
        err_buf = io.StringIO()
        with redirect_stderr(err_buf):
            rc_missing = cli_main(["audit", "/definitely/missing/trace.jsonl"])
        self.assertEqual(rc_missing, 2)

        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.jsonl"
            bad.write_text("{not valid json}\n", encoding="utf-8")
            err_buf2 = io.StringIO()
            with redirect_stderr(err_buf2):
                rc_bad = cli_main(["audit", str(bad)])
            self.assertEqual(rc_bad, 2)

    def test_junit_groups_findings_per_session_and_turn(self) -> None:
        auditor = PrefixAuditor()
        # Session A: turn 0 + turn 1 with drift
        auditor.observe(
            normalize_exchange(
                {"model": "gpt-4.1", "messages": [{"role": "system", "content": "A"}]},
                session_id="sessA",
                turn_index=0,
            )
        )
        auditor.observe(
            normalize_exchange(
                {"model": "gpt-4.1", "messages": [{"role": "system", "content": "B"}]},
                session_id="sessA",
                turn_index=1,
            )
        )
        # Session B: turn 0 + turn 1 clean hit (same turn_index=1!)
        auditor.observe(
            normalize_exchange(
                {"model": "gpt-4.1", "messages": [{"role": "system", "content": "X"}]},
                session_id="sessB",
                turn_index=0,
            )
        )
        auditor.observe(
            normalize_exchange(
                {"model": "gpt-4.1", "messages": [{"role": "system", "content": "X"}]},
                session_id="sessB",
                turn_index=1,
            )
        )
        xml_str = format_junit(auditor.report())
        root = ET.fromstring(xml_str)
        failures_per_case = {
            (tc.attrib["classname"], tc.attrib["name"]): len(tc.findall("failure"))
            for tc in root.findall("testcase")
        }
        self.assertEqual(failures_per_case[("prefixprobe.openai.sessA", "turn_1_gpt-4.1")], 1)
        self.assertEqual(failures_per_case[("prefixprobe.openai.sessB", "turn_1_gpt-4.1")], 0)

    def test_botocore_hook_orphan_before_call_does_not_collide(self) -> None:
        client = _FakeClient()
        with attach_botocore(client) as probe:
            # Failed call: before-call fires, after-call never fires
            client.meta.events.emit(
                "before-call.bedrock-runtime.Converse",
                params={"url_path": "/model/claude/converse", "body": b"{}"},
                context={},
            )
            # Subsequent successful call uses its own unique context key
            ctx_ok: dict[str, object] = {}
            client.meta.events.emit(
                "before-call.bedrock-runtime.Converse",
                params={"url_path": "/model/claude/converse", "body": b'{"messages": []}'},
                context=ctx_ok,
            )
            client.meta.events.emit(
                "after-call.bedrock-runtime.Converse",
                parsed={"usage": {"inputTokens": 10}},
                context=ctx_ok,
            )
            self.assertEqual(probe.report().total_turns, 1)


if __name__ == "__main__":
    unittest.main()
