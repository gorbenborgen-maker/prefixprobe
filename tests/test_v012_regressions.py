"""Regression tests for prefixprobe v0.1.2 audit fixes."""

from __future__ import annotations

import asyncio
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zlib
from contextlib import redirect_stderr
from pathlib import Path

import httpx

from prefixprobe import (
    DriftFinding,
    PrefixAuditor,
    TurnAuditSummary,
    attach_botocore,
    create_proxy_app,
    format_junit,
    normalize_exchange,
)
from prefixprobe.cli import main as cli_main
from prefixprobe.models import AuditReport
from prefixprobe.proxy import _canonicalize_request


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


class TestV012Regressions(unittest.TestCase):
    def test_proxy_canonicalize_two_turns_zero_pp002_pp003_drift(self) -> None:
        async def _mock_upstream(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "usage": {
                        "inputTokens": 60,
                        "cacheReadInputTokens": 1200,
                        "cacheWriteInputTokens": 0,
                    }
                },
            )

        async def _run() -> None:
            transport = httpx.MockTransport(_mock_upstream)
            async with httpx.AsyncClient(transport=transport) as http_client:
                app = create_proxy_app(
                    "http://mock.local",
                    provider="bedrock",
                    http_client=http_client,
                    canonicalize=True,
                )
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://test"
                ) as tc:
                    cp = {"cachePoint": {"type": "default"}}
                    t1_raw = (
                        '{"toolConfig":{"tools":['
                        '{"toolSpec":{"name":"zebra","inputSchema":{"json":{"b":2,"a":1}}}},'
                        '{"toolSpec":{"name":"alpha","inputSchema":{"json":{"y":9,"x":8}}}},'
                        + json.dumps(cp)
                        + ']},"system":[{"text":"static sys"}],"messages":['
                        '{"role":"user","content":[{"text":"turn 1"}]}]}'
                    )
                    t2_raw = (
                        '{"system":[{"text":"static sys"}],"toolConfig":{"tools":['
                        '{"toolSpec":{"inputSchema":{"json":{"x":8,"y":9}},"name":"alpha"}},'
                        '{"toolSpec":{"inputSchema":{"json":{"a":1,"b":2}},"name":"zebra"}},'
                        + json.dumps(cp)
                        + ']},"messages":['
                        '{"role":"user","content":[{"text":"turn 1"}]},'
                        '{"role":"assistant","content":[{"text":"ok"}]},'
                        '{"role":"user","content":[{"text":"turn 2"}]}]}'
                    )
                    ep = "/model/us.anthropic.claude-sonnet-4-20250514-v1:0/converse"
                    hdrs = {"content-type": "application/json", "x-prefixprobe-session": "s1"}
                    r1 = await tc.post(ep, content=t1_raw.encode("utf-8"), headers=hdrs)
                    r2 = await tc.post(ep, content=t2_raw.encode("utf-8"), headers=hdrs)
                    self.assertEqual(r1.status_code, 200)
                    self.assertEqual(r2.status_code, 200)

                    rep = (await tc.get("/_prefixprobe/report")).json()
                    self.assertEqual(rep["total_turns"], 2)
                    drift_ids = [
                        f["rule_id"] for f in rep["findings"] if f["rule_id"] in ("PP002", "PP003")
                    ]
                    self.assertEqual(drift_ids, [])

        asyncio.run(_run())

    def test_canonicalize_preserves_anthropic_cache_control_barrier(self) -> None:
        req = {
            "tools": [
                {"name": "zebra"},
                {"name": "alpha"},
                {"name": "mid_barrier", "cache_control": {"type": "ephemeral"}},
                {"name": "delta"},
                {"name": "beta"},
            ]
        }
        out = _canonicalize_request(req)
        names = [t["name"] for t in out["tools"]]
        self.assertEqual(names, ["alpha", "zebra", "mid_barrier", "beta", "delta"])

    def test_isolated_botocore_hook_import_without_httpx_or_starlette(self) -> None:
        src_dir = str(Path(__file__).resolve().parents[1] / "src")
        env = dict(os.environ)
        env["PYTHONPATH"] = src_dir
        code = (
            "import sys\n"
            "sys.modules['httpx'] = None\n"
            "sys.modules['starlette'] = None\n"
            "sys.modules['uvicorn'] = None\n"
            "import prefixprobe\n"
            "import prefixprobe.botocore_hook as bh\n"
            "assert hasattr(bh, 'attach_botocore')\n"
            "assert prefixprobe.__version__ == '0.2.2'\n"
            "assert 'create_proxy_app' in prefixprobe.__all__\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_eventstream_overflowed_tail_extracts_metadata_usage(self) -> None:
        # First chunk overflows max_response_bytes with a truncated frame header/bytes;
        # second chunk is a complete metadata frame arriving in the tail buffer.
        broken_first = b"\x00\x00\x00\x40\x00\x00\x00\x10" + b"X" * 24
        meta_frame = _encode_eventstream_frame(
            {":event-type": "metadata"},
            b'{"usage":{"inputTokens":15,"cacheReadInputTokens":1337,"cacheWriteInputTokens":0}}',
        )

        class _ChunkedStream(httpx.AsyncByteStream):
            def __init__(self, chunks: list[bytes]) -> None:
                self._chunks = chunks

            async def __aiter__(self):
                for c in self._chunks:
                    yield c

        async def _mock_upstream(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "application/vnd.amazon.eventstream"},
                stream=_ChunkedStream([broken_first, meta_frame]),
            )

        async def _run() -> None:
            transport = httpx.MockTransport(_mock_upstream)
            async with httpx.AsyncClient(transport=transport) as http_client:
                app = create_proxy_app(
                    "http://mock.local",
                    provider="bedrock",
                    http_client=http_client,
                    max_response_bytes=16,
                )
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://test"
                ) as tc:
                    ep = "/model/us.anthropic.claude-sonnet-4-20250514-v1:0/converse-stream"
                    r = await tc.post(
                        ep,
                        json={"messages": [{"role": "user", "content": [{"text": "go"}]}]},
                    )
                    self.assertEqual(r.status_code, 200)
                    rep = (await tc.get("/_prefixprobe/report")).json()
                    self.assertEqual(rep["total_turns"], 1)
                    self.assertEqual(rep["total_cache_read_tokens"], 1337)

        asyncio.run(_run())

    def test_botocore_hook_unwritable_trace_path_does_not_crash(self) -> None:
        client = _FakeBedrockClient()
        with tempfile.TemporaryDirectory() as td:
            # A directory path cannot be opened as a file for writing -> OSError
            unwritable = Path(td)
            with attach_botocore(client, session_id="s-io", trace_path=unwritable) as probe:
                ctx: dict[str, object] = {}
                client.meta.events.emit(
                    "before-call.bedrock-runtime.Converse",
                    params={
                        "url_path": "/model/claude/converse",
                        "body": b'{"messages": []}',
                    },
                    context=ctx,
                )
                client.meta.events.emit(
                    "after-call.bedrock-runtime.Converse",
                    parsed={"usage": {"inputTokens": 42}},
                    context=ctx,
                    http_response=_FakeHttpResp(200),
                )
                self.assertEqual(probe.report().total_turns, 1)

    def test_cli_provider_choices_timeout_validation_and_output_oserror(self) -> None:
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
            with redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm_audit:
                    cli_main(["audit", "--provider", "bogus", str(trace)])
                self.assertEqual(cm_audit.exception.code, 2)

                with self.assertRaises(SystemExit) as cm_proxy:
                    cli_main(
                        ["proxy", "--upstream", "http://127.0.0.1:9999", "--provider", "bogus"]
                    )
                self.assertEqual(cm_proxy.exception.code, 2)

                self.assertEqual(
                    cli_main(
                        ["proxy", "--upstream", "http://127.0.0.1:9999", "--timeout", "nan"]
                    ),
                    2,
                )
                self.assertEqual(
                    cli_main(
                        ["proxy", "--upstream", "http://127.0.0.1:9999", "--timeout", "-1"]
                    ),
                    2,
                )

                # Output path is an existing directory -> OSError -> exit code 2
                self.assertEqual(cli_main(["audit", str(trace), "--output", td]), 2)
                self.assertEqual(cli_main(["demo", "--output", td]), 2)

    def test_pp006_per_model_dedup_and_junit_multifile_isolation(self) -> None:
        auditor = PrefixAuditor()
        cp = {"cachePoint": {"type": "default"}}
        short_req = {
            "system": [{"text": "Short"}, cp],
            "messages": [{"role": "user", "content": [{"text": "hi"}]}],
        }
        auditor.observe(
            normalize_exchange(
                short_req,
                endpoint="/model/us.anthropic.claude-sonnet-4-20250514-v1:0/converse",
                session_id="same-sess",
                turn_index=0,
            )
        )
        auditor.observe(
            normalize_exchange(
                short_req,
                endpoint="/model/anthropic.claude-3-haiku-20240307-v1:0/converse",
                session_id="same-sess",
                turn_index=0,
            )
        )
        pp006 = [f for f in auditor.report().findings if f.rule_id == "PP006"]
        self.assertEqual(len(pp006), 2)

        f_a = DriftFinding(
            rule_id="PP005",
            severity="warning",
            category="SYSTEM_PROMPT_MUTATION",
            turn_index=0,
            session_id="default",
            provider="openai",
            model="gpt-4.1",
            json_pointer="/system",
            message="File A drift",
            remediation="Fix A",
            source_file="a.jsonl",
        )
        t_a = TurnAuditSummary(
            turn_index=0,
            session_id="default",
            provider="openai",
            model="gpt-4.1",
            status="drift",
            shared_prefix_chars=0,
            shared_prefix_tokens_est=0,
            input_tokens=100,
            cache_read_tokens=0,
            cache_write_tokens=0,
            wasted_usd_est=0.01,
            source_file="a.jsonl",
        )
        t_b = TurnAuditSummary(
            turn_index=0,
            session_id="default",
            provider="openai",
            model="gpt-4.1",
            status="baseline",
            shared_prefix_chars=0,
            shared_prefix_tokens_est=0,
            input_tokens=100,
            cache_read_tokens=0,
            cache_write_tokens=0,
            wasted_usd_est=0.0,
            source_file="b.jsonl",
        )
        rep = AuditReport(
            total_turns=2,
            evaluated_turns=1,
            cache_hits=0,
            cache_misses=1,
            drift_events=1,
            hit_rate=0.0,
            total_input_tokens=200,
            total_cache_read_tokens=0,
            total_cache_write_tokens=0,
            total_invalidated_tokens_est=0,
            total_wasted_usd_est=0.01,
            projected_wasted_usd_per_1k_calls=10.0,
            avg_ttft_hit_ms=None,
            avg_ttft_miss_ms=None,
            findings=[f_a],
            turns=[t_a, t_b],
        )
        root = ET.fromstring(format_junit(rep))
        self.assertEqual(int(root.attrib["tests"]), 2)
        self.assertEqual(int(root.attrib["failures"]), 1)
        tcs = list(root.findall("testcase"))
        self.assertEqual(len(tcs[0].findall("failure")), 1)
        self.assertEqual(len(tcs[1].findall("failure")), 0)


if __name__ == "__main__":
    unittest.main()
