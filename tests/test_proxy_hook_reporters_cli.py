"""Tests for botocore hook, async HTTP/SSE proxy, reporters (SARIF/JUnit/MD), and CLI."""

from __future__ import annotations

import asyncio
import io
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from contextlib import redirect_stdout
from pathlib import Path

import httpx

from prefixprobe import attach_botocore, create_proxy_app
from prefixprobe.cli import main as cli_main
from prefixprobe.proxy import scrub_headers, validate_upstream_url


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


class _FakeMeta:
    def __init__(self) -> None:
        self.events = _FakeEvents()


class _FakeBedrockClient:
    def __init__(self) -> None:
        self.meta = _FakeMeta()


class TestProxyHookReportersCli(unittest.TestCase):
    def test_validate_upstream_url_and_header_scrubbing(self) -> None:
        self.assertEqual(
            validate_upstream_url("http://127.0.0.1:11434/"), "http://127.0.0.1:11434"
        )
        with self.assertRaises(ValueError):
            validate_upstream_url("ftp://example.com")
        with self.assertRaises(ValueError):
            validate_upstream_url("http://127.0.0.1:11434?x=1")
        with self.assertRaises(ValueError):
            validate_upstream_url("http://127.0.0.1:11434#frag")

        scrubbed = scrub_headers(
            {
                "Authorization": "AWS4-HMAC-SHA256 Credential=AKIA...",
                "x-api-key": "sk-secret",
                "x-amz-security-token": "tok",
                "content-type": "application/json",
            }
        )
        self.assertEqual(scrubbed["Authorization"], "[REDACTED]")
        self.assertEqual(scrubbed["x-api-key"], "[REDACTED]")
        self.assertEqual(scrubbed["x-amz-security-token"], "[REDACTED]")
        self.assertEqual(scrubbed["content-type"], "application/json")

    def test_botocore_hook_records_turns_and_detaches(self) -> None:
        fake_client = _FakeBedrockClient()
        with tempfile.TemporaryDirectory() as td:
            trace_file = Path(td) / "hook.jsonl"
            with attach_botocore(fake_client, trace_path=trace_file) as probe:
                ctx0 = {"id": 0}
                fake_client.meta.events.emit(
                    "before-call.bedrock-runtime.Converse",
                    params={
                        "url_path": "/model/us.anthropic.claude-sonnet-4-20250514-v1:0/converse",
                        "body": json.dumps(
                            {
                                "system": [{"text": "Time: 2027-01-01T10:00:00Z"}],
                                "messages": [{"role": "user", "content": [{"text": "hi"}]}],
                            }
                        ).encode("utf-8"),
                    },
                    context=ctx0,
                )
                fake_client.meta.events.emit(
                    "after-call.bedrock-runtime.Converse",
                    parsed={"usage": {"inputTokens": 200, "cacheReadInputTokens": 0}},
                    context=ctx0,
                )

                ctx1 = {"id": 1}
                fake_client.meta.events.emit(
                    "before-call.bedrock-runtime.Converse",
                    params={
                        "url_path": "/model/us.anthropic.claude-sonnet-4-20250514-v1:0/converse",
                        "body": json.dumps(
                            {
                                "system": [{"text": "Time: 2027-01-01T10:01:00Z"}],
                                "messages": [{"role": "user", "content": [{"text": "hi2"}]}],
                            }
                        ).encode("utf-8"),
                    },
                    context=ctx1,
                )
                fake_client.meta.events.emit(
                    "after-call.bedrock-runtime.Converse",
                    parsed={"usage": {"inputTokens": 210, "cacheReadInputTokens": 0}},
                    context=ctx1,
                )

                rep = probe.report()
                self.assertEqual(rep.total_turns, 2)
                self.assertEqual(rep.drift_events, 1)
                self.assertTrue(any(f.rule_id == "PP001" for f in rep.findings))

            self.assertEqual(
                fake_client.meta.events._handlers["before-call.bedrock-runtime.Converse"], {}
            )
            lines = trace_file.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)

    def test_proxy_sync_and_sse_streaming_and_report_endpoint(self) -> None:
        async def _mock_upstream(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            if body.get("stream"):
                sse = (
                    b'data: {"model":"gpt-4.1","choices":[{"delta":{"content":"Hi"}}]}\n\n'
                    b'data: {"model":"gpt-4.1","usage":{"prompt_tokens":1200,'
                    b'"prompt_tokens_details":{"cached_tokens":1100}}}\n\n'
                    b"data: [DONE]\n\n"
                )
                return httpx.Response(
                    200, content=sse, headers={"content-type": "text/event-stream"}
                )
            return httpx.Response(
                200,
                json={
                    "model": "gpt-4.1",
                    "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                    "usage": {
                        "prompt_tokens": 1200,
                        "prompt_tokens_details": {"cached_tokens": 0},
                    },
                },
            )

        transport = httpx.MockTransport(_mock_upstream)
        with tempfile.TemporaryDirectory() as td:
            trace_file = Path(td) / "proxy.jsonl"

            async def _exercise() -> None:
                async with httpx.AsyncClient(transport=transport) as http_client:
                    app = create_proxy_app(
                        "http://mock-upstream.local",
                        trace_path=trace_file,
                        http_client=http_client,
                    )
                    asgi_transport = httpx.ASGITransport(app=app)
                    async with httpx.AsyncClient(
                        transport=asgi_transport, base_url="http://test"
                    ) as tc:
                        self.assertEqual((await tc.get("/_prefixprobe/health")).status_code, 200)
                        sys_msg = {"role": "system", "content": "Static prompt. " * 200}
                        r1 = await tc.post(
                            "/v1/chat/completions",
                            headers={"Authorization": "Bearer sk-topsecret"},
                            json={
                                "model": "gpt-4.1",
                                "messages": [sys_msg, {"role": "user", "content": "1"}],
                            },
                        )
                        self.assertEqual(r1.status_code, 200)

                        r2 = await tc.post(
                            "/v1/chat/completions",
                            headers={"Authorization": "Bearer sk-topsecret"},
                            json={
                                "model": "gpt-4.1",
                                "stream": True,
                                "messages": [
                                    sys_msg,
                                    {"role": "user", "content": "1"},
                                    {"role": "assistant", "content": "ok"},
                                    {"role": "user", "content": "2"},
                                ],
                            },
                        )
                        self.assertEqual(r2.status_code, 200)
                        self.assertIn("data: [DONE]", r2.text)

                        rep = (await tc.get("/_prefixprobe/report")).json()
                        self.assertEqual(rep["total_turns"], 2)
                        self.assertEqual(rep["cache_hits"], 1)
                        self.assertEqual(rep["total_cache_read_tokens"], 1100)

            asyncio.run(_exercise())
            trace_text = trace_file.read_text(encoding="utf-8")
            self.assertNotIn("sk-topsecret", trace_text)
            self.assertIn("[REDACTED]", trace_text)

    def test_cli_demo_and_audit_reporters_and_ci_gates(self) -> None:
        for fmt in ("text", "json", "md", "junit", "sarif"):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["demo", "--format", fmt])
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            if fmt == "json":
                data = json.loads(out)
                self.assertEqual(data["drift_events"], 2)
            elif fmt == "sarif":
                sarif = json.loads(out)
                self.assertEqual(sarif["version"], "2.1.0")
                self.assertGreaterEqual(len(sarif["runs"][0]["results"]), 2)
            elif fmt == "junit":
                root = ET.fromstring(out)
                self.assertEqual(root.tag, "testsuite")
            elif fmt == "md":
                self.assertIn("## prefixprobe KV/Prompt-Cache Audit", out)

        with tempfile.TemporaryDirectory() as td:
            trace = Path(td) / "t.jsonl"
            trace.write_text(
                json.dumps(
                    {
                        "provider": "openai",
                        "model": "gpt-4.1",
                        "request": {
                            "messages": [
                                {"role": "system", "content": "Now 2027-01-01T10:00:00Z"}
                            ]
                        },
                        "response": {"usage": {"prompt_tokens": 2000}},
                    }
                )
                + "\n"
                + json.dumps(
                    {
                        "provider": "openai",
                        "model": "gpt-4.1",
                        "request": {
                            "messages": [
                                {"role": "system", "content": "Now 2027-01-01T10:01:00Z"}
                            ]
                        },
                        "response": {"usage": {"prompt_tokens": 2000}},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            out_sarif = Path(td) / "out.sarif"
            rc = cli_main(
                [
                    "audit",
                    str(trace),
                    "--format",
                    "sarif",
                    "--output",
                    str(out_sarif),
                    "--fail-on-drift",
                ]
            )
            self.assertEqual(rc, 1)
            self.assertTrue(out_sarif.exists())
            self.assertEqual(
                json.loads(out_sarif.read_text(encoding="utf-8"))["version"], "2.1.0"
            )


if __name__ == "__main__":
    unittest.main()
