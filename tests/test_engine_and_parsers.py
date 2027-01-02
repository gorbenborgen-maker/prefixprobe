"""Tests for prefixbrace parsers, pricing, and all PP001-PP010 drift rules."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from prefixbrace.engine import PrefixAuditor
from prefixbrace.parsers import load_trace_file, normalize_exchange


class TestEngineAndParsers(unittest.TestCase):
    def _long_sys(self, prefix: str = "Static instructions.") -> str:
        return prefix + " " + ("bedrock prompt caching reference guide. " * 140)

    def test_clean_bedrock_cache_hit(self) -> None:
        auditor = PrefixAuditor()
        sys_text = self._long_sys()
        cp = {"cachePoint": {"type": "default"}}
        ep = "/model/us.anthropic.claude-sonnet-4-20250514-v1:0/converse"

        req0 = {
            "system": [{"text": sys_text}, cp],
            "messages": [{"role": "user", "content": [{"text": "Hi"}]}],
        }
        req1 = {
            "system": [{"text": sys_text}, cp],
            "messages": [
                {"role": "user", "content": [{"text": "Hi"}]},
                {"role": "assistant", "content": [{"text": "Hello!"}]},
                {"role": "user", "content": [{"text": "Next question?"}]},
            ],
        }
        auditor.observe(
            normalize_exchange(
                req0,
                {
                    "usage": {
                        "inputTokens": 1500,
                        "cacheWriteInputTokens": 1450,
                        "cacheReadInputTokens": 0,
                    }
                },
                endpoint=ep,
                turn_index=0,
                ttft_ms=800.0,
            )
        )
        s1 = auditor.observe(
            normalize_exchange(
                req1,
                {
                    "usage": {
                        "inputTokens": 1550,
                        "cacheWriteInputTokens": 0,
                        "cacheReadInputTokens": 1450,
                    }
                },
                endpoint=ep,
                turn_index=1,
                ttft_ms=180.0,
            )
        )
        self.assertEqual(s1.status, "hit")
        rep = auditor.report()
        self.assertEqual(rep.hit_rate, 1.0)
        self.assertEqual(rep.findings, [])
        self.assertAlmostEqual(rep.avg_ttft_hit_ms or 0.0, 180.0)

    def test_pp001_dynamic_timestamp_in_system(self) -> None:
        auditor = PrefixAuditor()
        ep = "/model/us.anthropic.claude-sonnet-4-20250514-v1:0/converse"
        auditor.observe(
            normalize_exchange(
                {"system": [{"text": self._long_sys("Now: 2027-01-01T10:00:00Z")}], "messages": []},
                {"usage": {"inputTokens": 1600, "cacheReadInputTokens": 0}},
                endpoint=ep,
                turn_index=0,
            )
        )
        s1 = auditor.observe(
            normalize_exchange(
                {"system": [{"text": self._long_sys("Now: 2027-01-01T10:01:00Z")}], "messages": []},
                {"usage": {"inputTokens": 1600, "cacheReadInputTokens": 0}},
                endpoint=ep,
                turn_index=1,
            )
        )
        self.assertEqual(s1.status, "drift")
        rep = auditor.report()
        self.assertTrue(any(f.rule_id == "PP001" for f in rep.findings))
        self.assertGreater(rep.total_wasted_usd_est, 0.0)

    def test_pp002_json_key_order_drift(self) -> None:
        auditor = PrefixAuditor()
        t0 = [{"type": "function", "function": {"name": "search", "parameters": {"a": 1, "b": 2}}}]
        t1 = [{"type": "function", "function": {"name": "search", "parameters": {"b": 2, "a": 1}}}]
        auditor.observe(
            normalize_exchange({"model": "gpt-4.1", "tools": t0, "messages": []}, turn_index=0)
        )
        auditor.observe(
            normalize_exchange({"model": "gpt-4.1", "tools": t1, "messages": []}, turn_index=1)
        )
        rep = auditor.report()
        self.assertTrue(any(f.rule_id == "PP002" for f in rep.findings))

    def test_pp003_tool_order_drift_mcp_race(self) -> None:
        auditor = PrefixAuditor()
        ta = {"type": "function", "function": {"name": "alpha", "parameters": {}}}
        tb = {"type": "function", "function": {"name": "beta", "parameters": {}}}
        auditor.observe(
            normalize_exchange(
                {"model": "gpt-4.1", "tools": [ta, tb], "messages": []}, turn_index=0
            )
        )
        auditor.observe(
            normalize_exchange(
                {"model": "gpt-4.1", "tools": [tb, ta], "messages": []}, turn_index=1
            )
        )
        rep = auditor.report()
        self.assertTrue(any(f.rule_id == "PP003" for f in rep.findings))

    def test_pp004_tool_schema_mutation(self) -> None:
        auditor = PrefixAuditor()
        ta = {"type": "function", "function": {"name": "alpha", "parameters": {}}}
        tb = {"type": "function", "function": {"name": "beta", "parameters": {}}}
        auditor.observe(
            normalize_exchange({"model": "gpt-4.1", "tools": [ta], "messages": []}, turn_index=0)
        )
        auditor.observe(
            normalize_exchange(
                {"model": "gpt-4.1", "tools": [ta, tb], "messages": []}, turn_index=1
            )
        )
        rep = auditor.report()
        self.assertTrue(any(f.rule_id == "PP004" for f in rep.findings))

    def test_pp005_system_prompt_mutation(self) -> None:
        auditor = PrefixAuditor()
        auditor.observe(
            normalize_exchange(
                {"model": "gpt-4.1", "messages": [{"role": "system", "content": "Be brief."}]},
                turn_index=0,
            )
        )
        auditor.observe(
            normalize_exchange(
                {"model": "gpt-4.1", "messages": [{"role": "system", "content": "Be verbose."}]},
                turn_index=1,
            )
        )
        rep = auditor.report()
        self.assertTrue(any(f.rule_id == "PP005" for f in rep.findings))

    def test_pp006_and_pp007_checkpoint_threshold_and_limit(self) -> None:
        auditor = PrefixAuditor()
        cp = {"cachePoint": {"type": "default"}}
        req = {
            "system": [
                {"text": "Tiny"},
                cp,
                {"text": "A"},
                cp,
                {"text": "B"},
                cp,
                {"text": "C"},
                cp,
                {"text": "D"},
                cp,
            ],
            "messages": [{"role": "user", "content": [{"text": "hi"}]}],
        }
        auditor.observe(
            normalize_exchange(
                req,
                endpoint="/model/us.anthropic.claude-sonnet-4-20250514-v1:0/converse",
                turn_index=0,
            )
        )
        ids = {f.rule_id for f in auditor.report().findings}
        self.assertIn("PP006", ids)
        self.assertIn("PP007", ids)

    def test_pp008_history_mutation(self) -> None:
        auditor = PrefixAuditor()
        auditor.observe(
            normalize_exchange(
                {
                    "model": "gpt-4.1",
                    "messages": [
                        {"role": "user", "content": "First question"},
                        {"role": "assistant", "content": "First answer"},
                    ],
                },
                turn_index=0,
            )
        )
        auditor.observe(
            normalize_exchange(
                {
                    "model": "gpt-4.1",
                    "messages": [
                        {"role": "user", "content": "First question EDITED"},
                        {"role": "assistant", "content": "First answer"},
                        {"role": "user", "content": "Follow up"},
                    ],
                },
                turn_index=1,
            )
        )
        self.assertTrue(any(f.rule_id == "PP008" for f in auditor.report().findings))

    def test_pp009_silent_cache_miss_with_ttl_hint(self) -> None:
        auditor = PrefixAuditor()
        sys_text = self._long_sys()
        cp = {"cachePoint": {"type": "default"}}
        ep = "/model/us.anthropic.claude-sonnet-4-20250514-v1:0/converse"
        req = {
            "system": [{"text": sys_text}, cp],
            "messages": [{"role": "user", "content": [{"text": "hi"}]}],
        }
        auditor.observe(
            normalize_exchange(
                req,
                {
                    "usage": {
                        "inputTokens": 1500,
                        "cacheWriteInputTokens": 1450,
                        "cacheReadInputTokens": 0,
                    }
                },
                endpoint=ep,
                turn_index=0,
                timestamp_s=1000.0,
            )
        )
        auditor.observe(
            normalize_exchange(
                req,
                {
                    "usage": {
                        "inputTokens": 1500,
                        "cacheWriteInputTokens": 1450,
                        "cacheReadInputTokens": 0,
                    }
                },
                endpoint=ep,
                turn_index=1,
                timestamp_s=1420.0,  # 420s > 300s TTL
            )
        )
        findings = [f for f in auditor.report().findings if f.rule_id == "PP009"]
        self.assertEqual(len(findings), 1)
        self.assertIn("420s elapsed", findings[0].message)

    def test_pp010_missing_checkpoint_on_bedrock(self) -> None:
        auditor = PrefixAuditor()
        sys_text = self._long_sys()
        ep = "/model/us.anthropic.claude-sonnet-4-20250514-v1:0/converse"
        req = {
            "system": [{"text": sys_text}],
            "messages": [{"role": "user", "content": [{"text": "hi"}]}],
        }
        auditor.observe(
            normalize_exchange(req, {"usage": {"inputTokens": 1500}}, endpoint=ep, turn_index=0)
        )
        auditor.observe(
            normalize_exchange(req, {"usage": {"inputTokens": 1500}}, endpoint=ep, turn_index=1)
        )
        self.assertTrue(any(f.rule_id == "PP010" for f in auditor.report().findings))

    def test_load_converse_local_cassette_and_anthropic_parser(self) -> None:
        cassette = {
            "version": 1,
            "interactions": [
                {
                    "request": {
                        "path": "/model/us.anthropic.claude-sonnet-4-20250514-v1:0/converse",
                        "body": {
                            "system": [{"text": "Runbook"}],
                            "messages": [{"role": "user", "content": [{"text": "hello"}]}],
                        },
                    },
                    "response": {
                        "body": {"usage": {"inputTokens": 100, "cacheReadInputTokens": 0}}
                    },
                }
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            cpath = Path(td) / "cassette.json"
            cpath.write_text(json.dumps(cassette), encoding="utf-8")
            recs = load_trace_file(cpath)
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0].provider, "bedrock")
            self.assertEqual(recs[0].model, "us.anthropic.claude-sonnet-4-20250514-v1:0")

        anth = normalize_exchange(
            {
                "model": "claude-sonnet-4-20250514",
                "system": [
                    {"type": "text", "text": "Hello", "cache_control": {"type": "ephemeral"}}
                ],
                "messages": [{"role": "user", "content": "hi"}],
            },
            {"usage": {"input_tokens": 500, "cache_read_input_tokens": 400}},
            endpoint="/v1/messages",
        )
        self.assertEqual(anth.provider, "anthropic")
        self.assertEqual(anth.cache_read_tokens, 400)
        self.assertEqual(len(anth.cache_checkpoints), 1)


if __name__ == "__main__":
    unittest.main()
