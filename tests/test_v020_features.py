"""Tests for prefixprobe v0.2.0 protocols, thresholds, PP011/PP012 rules, and fixtures."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

from prefixprobe.cli import main as cli_main
from prefixprobe.engine import PrefixAuditor
from prefixprobe.parsers import detect_provider, load_trace_file, normalize_exchange
from prefixprobe.pricing import resolve_provider_spec

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = REPO_ROOT / "fixtures"


class TestGeminiSupport(unittest.TestCase):
    def test_gemini_autodetect_and_usage_variants(self) -> None:
        self.assertEqual(
            detect_provider(
                request_body={"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}
            ),
            "gemini",
        )
        self.assertEqual(
            detect_provider(request_body={"systemInstruction": {"parts": [{"text": "sys"}]}}),
            "gemini",
        )
        self.assertEqual(
            detect_provider(response_body={"usageMetadata": {"promptTokenCount": 5000}}),
            "gemini",
        )
        self.assertEqual(
            detect_provider(
                response_body={"interaction": {"usage": {"total_cached_tokens": 4096}}}
            ),
            "gemini",
        )

        # camelCase usageMetadata
        r1 = normalize_exchange(
            {"systemInstruction": {"parts": [{"text": "rules"}]}, "contents": []},
            {"usageMetadata": {"promptTokenCount": 4500, "cachedContentTokenCount": 4096}},
            endpoint="/v1beta/models/gemini-4-pro:generateContent",
        )
        self.assertEqual(r1.provider, "gemini")
        self.assertEqual(r1.model, "gemini-4-pro")
        self.assertEqual(r1.input_tokens, 4500)
        self.assertEqual(r1.cache_read_tokens, 4096)

        # snake_case usage_metadata
        r2 = normalize_exchange(
            {"system_instruction": {"parts": [{"text": "rules"}]}, "contents": []},
            {"usage_metadata": {"prompt_token_count": 4600, "cached_content_token_count": 2048}},
            model="gemini-3-pro",
        )
        self.assertEqual(r2.input_tokens, 4600)
        self.assertEqual(r2.cache_read_tokens, 2048)

        # interaction.usage.total_cached_tokens
        r3 = normalize_exchange(
            {"contents": []},
            {"interaction": {"usage": {"total_input_tokens": 5000, "total_cached_tokens": 4096}}},
            model="gemini-2.5-pro",
        )
        self.assertEqual(r3.input_tokens, 5000)
        self.assertEqual(r3.cache_read_tokens, 4096)

    def test_gemini_pricing_specs(self) -> None:
        g4 = resolve_provider_spec("gemini", "gemini-4-pro")
        self.assertEqual(g4.min_cacheable_tokens, 4096)
        self.assertAlmostEqual(g4.cache_write_per_mtok_usd / g4.input_per_mtok_usd, 1.25)
        self.assertAlmostEqual(g4.cache_read_per_mtok_usd / g4.input_per_mtok_usd, 0.05)

        g3 = resolve_provider_spec("gemini", "gemini-3-pro")
        self.assertEqual(g3.min_cacheable_tokens, 4096)
        self.assertAlmostEqual(g3.cache_read_per_mtok_usd / g3.input_per_mtok_usd, 0.10)

        g25 = resolve_provider_spec("gemini", "gemini-2.5-pro")
        self.assertEqual(g25.min_cacheable_tokens, 4096)
        self.assertAlmostEqual(g25.cache_read_per_mtok_usd / g25.input_per_mtok_usd, 0.10)

        g2 = resolve_provider_spec("gemini", "gemini-2.0-flash")
        self.assertEqual(g2.min_cacheable_tokens, 2048)
        self.assertAlmostEqual(g2.cache_read_per_mtok_usd / g2.input_per_mtok_usd, 0.25)

    def test_gemini_thinking_and_response_schema_drift(self) -> None:
        auditor = PrefixAuditor()
        sys_txt = "Gemini static system prompt. " * 200
        req0 = {
            "systemInstruction": {"parts": [{"text": sys_txt}]},
            "generationConfig": {
                "responseMimeType": "application/json",
                "thinkingConfig": {"thinkingLevel": "LOW"},
            },
            "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
        }
        req1 = {
            "systemInstruction": {"parts": [{"text": sys_txt}]},
            "generationConfig": {
                "responseMimeType": "application/json",
                "thinkingConfig": {"thinkingLevel": "HIGH"},
            },
            "contents": [
                {"role": "user", "parts": [{"text": "hello"}]},
                {"role": "model", "parts": [{"text": "{}"}]},
                {"role": "user", "parts": [{"text": "next"}]},
            ],
        }
        resp = {"usageMetadata": {"promptTokenCount": 4200, "cachedContentTokenCount": 0}}
        auditor.observe(normalize_exchange(req0, resp, model="gemini-4-pro", turn_index=0))
        s1 = auditor.observe(normalize_exchange(req1, resp, model="gemini-4-pro", turn_index=1))
        self.assertEqual(s1.status, "drift")
        self.assertIn("PP005", s1.finding_ids)


class TestOpenAIResponsesAndGPT6(unittest.TestCase):
    def test_responses_api_usage_and_breakpoint(self) -> None:
        req = {
            "model": "gpt-6.2",
            "instructions": "Be concise.",
            "prompt_cache_key": "k1",
            "prompt_cache_options": {"ttl": "12h"},
            "input": [
                {"role": "developer", "content": "x" * 5000},
                {"type": "prompt_cache_breakpoint", "prompt_cache_breakpoint": {"ttl": "12h"}},
                {"role": "user", "content": "ping"},
            ],
        }
        resp = {
            "usage": {
                "input_tokens": 1500,
                "input_tokens_details": {"cached_tokens": 1280},
                "cache_write_tokens": 220,
                "cache_write_tokens_details": {"ttl_30m_tokens": 100, "ttl_12h_tokens": 120},
            }
        }
        norm = normalize_exchange(req, resp, endpoint="/v1/responses")
        self.assertEqual(norm.provider, "openai")
        self.assertEqual(norm.cache_read_tokens, 1280)
        self.assertEqual(norm.cache_write_tokens, 220)
        self.assertEqual(norm.cache_write_ttl_30m_tokens, 100)
        self.assertEqual(norm.cache_write_ttl_12h_tokens, 120)
        self.assertTrue(norm.uses_top_level_instructions)
        self.assertEqual(len(norm.cache_checkpoints), 1)

        auditor = PrefixAuditor()
        auditor.observe(norm)
        report = auditor.report()
        self.assertTrue(
            any(
                f.rule_id == "PP010" and f.category == "INSTRUCTIONS_UNCACHED_POSITION"
                for f in report.findings
            )
        )

    def test_gpt56_and_gpt6_pricing(self) -> None:
        g56 = resolve_provider_spec("openai", "gpt-5.6")
        self.assertEqual(g56.min_cacheable_tokens, 1024)
        self.assertAlmostEqual(g56.cache_read_per_mtok_usd / g56.input_per_mtok_usd, 0.10)
        self.assertAlmostEqual(g56.cache_write_per_mtok_usd / g56.input_per_mtok_usd, 1.25)
        self.assertIsNotNone(g56.cache_write_12h_per_mtok_usd)
        self.assertAlmostEqual(g56.cache_write_12h_per_mtok_usd / g56.input_per_mtok_usd, 2.50)

        g6 = resolve_provider_spec("openai", "gpt-6.2")
        self.assertEqual(g6.min_cacheable_tokens, 1024)
        self.assertAlmostEqual(g6.cache_read_per_mtok_usd / g6.input_per_mtok_usd, 0.05)

    def test_proxy_tool_barrier_preserves_prompt_cache_breakpoint(self) -> None:
        try:
            from prefixprobe.proxy import _is_tool_barrier, _sort_tools_preserving_barriers
        except ImportError:
            self.skipTest("proxy dependencies not installed")
        bp = {"type": "prompt_cache_breakpoint", "prompt_cache_breakpoint": {"ttl": "30m"}}
        self.assertTrue(_is_tool_barrier(bp))
        tools = [
            {"type": "function", "function": {"name": "z_tool"}},
            {"type": "function", "function": {"name": "a_tool"}},
            bp,
            {"type": "function", "function": {"name": "b_tool"}},
        ]
        out = _sort_tools_preserving_barriers(tools)
        self.assertEqual(out[0]["function"]["name"], "a_tool")
        self.assertEqual(out[1]["function"]["name"], "z_tool")
        self.assertEqual(out[2], bp)
        self.assertEqual(out[3]["function"]["name"], "b_tool")


class TestBedrockAnthropicThresholdsAndPP011(unittest.TestCase):
    def test_2026_2027_thresholds(self) -> None:
        self.assertEqual(
            resolve_provider_spec("bedrock", "claude-opus-5").min_cacheable_tokens, 512
        )
        self.assertEqual(
            resolve_provider_spec("anthropic", "claude-sonnet-5.5").min_cacheable_tokens, 512
        )
        self.assertEqual(
            resolve_provider_spec("anthropic", "claude-haiku-5.5").min_cacheable_tokens, 512
        )
        self.assertEqual(
            resolve_provider_spec("bedrock", "claude-opus-4-7").min_cacheable_tokens, 4096
        )
        self.assertEqual(
            resolve_provider_spec("anthropic", "claude-opus-4-7").min_cacheable_tokens, 2048
        )
        self.assertEqual(
            resolve_provider_spec("bedrock", "claude-opus-4-6").min_cacheable_tokens, 4096
        )
        self.assertEqual(
            resolve_provider_spec("bedrock", "claude-haiku-4-5").min_cacheable_tokens, 4096
        )
        self.assertEqual(
            resolve_provider_spec("bedrock", "amazon.nova-2-lite-v1:0").allowed_ttls, ("5m",)
        )

    def test_pp011_mixed_ttl_ordering_and_nova_ttl(self) -> None:
        auditor = PrefixAuditor()
        # 5m before 1h triggers PP011 MIXED_TTL_ORDERING
        req_mix = {
            "toolConfig": {
                "tools": [
                    {"toolSpec": {"name": "t1", "description": "x" * 5000}},
                    {"cachePoint": {"type": "default", "ttl": "5m"}},
                ]
            },
            "system": [
                {"text": "y" * 5000},
                {"cachePoint": {"type": "default", "ttl": "1h"}},
            ],
            "messages": [{"role": "user", "content": [{"text": "hi"}]}],
        }
        auditor.observe(
            normalize_exchange(
                req_mix,
                {"usage": {"inputTokens": 2000, "cacheReadInputTokens": 0}},
                endpoint="/model/us.anthropic.claude-sonnet-4-6-v1:0/converse",
                provider="bedrock",
            )
        )
        # Explicit 1h TTL on Nova triggers PP011 INVALID_CACHE_TTL
        req_nova = {
            "system": [
                {"text": "z" * 5000},
                {"cachePoint": {"type": "default", "ttl": "1h"}},
            ],
            "messages": [{"role": "user", "content": [{"text": "hi"}]}],
        }
        auditor.observe(
            normalize_exchange(
                req_nova,
                {"usage": {"inputTokens": 2000, "cacheReadInputTokens": 0}},
                endpoint="/model/amazon.nova-pro-v1:0/converse",
                provider="bedrock",
            )
        )
        findings = auditor.report().findings
        cats = {(f.rule_id, f.category) for f in findings}
        self.assertIn(("PP011", "MIXED_TTL_ORDERING"), cats)
        self.assertIn(("PP011", "INVALID_CACHE_TTL"), cats)


class TestLocalEnginesAndPP012(unittest.TestCase):
    def test_llamacpp_and_ollama_native_fields(self) -> None:
        llama = normalize_exchange(
            {"messages": [{"role": "user", "content": "hello"}]},
            {"timings": {"cache_n": 1024, "prompt_n": 128}},
            provider="auto",
        )
        self.assertEqual(llama.provider, "llamacpp")
        self.assertEqual(llama.cache_read_tokens, 1024)
        self.assertEqual(llama.input_tokens, 1152)

        ollama = normalize_exchange(
            {"messages": [{"role": "user", "content": "hello"}]},
            {"prompt_eval_count": 512, "prompt_eval_cached_count": 400},
            endpoint="/api/chat",
        )
        self.assertEqual(ollama.provider, "ollama")
        self.assertEqual(ollama.input_tokens, 512)
        self.assertEqual(ollama.cache_read_tokens, 400)

    def test_pp012_vllm_and_sglang_deduplicated(self) -> None:
        for prov, flag in (
            ("vllm", "--enable-prompt-tokens-details"),
            ("sglang", "--enable-cache-report"),
        ):
            auditor = PrefixAuditor()
            req = {"messages": [{"role": "user", "content": "a" * 1600}]}
            resp = {"usage": {"prompt_tokens": 400}}
            auditor.observe(
                normalize_exchange(req, resp, provider=prov, model="qwen3", turn_index=0)
            )
            auditor.observe(
                normalize_exchange(req, resp, provider=prov, model="qwen3", turn_index=1)
            )
            pp012 = [f for f in auditor.report().findings if f.rule_id == "PP012"]
            self.assertEqual(len(pp012), 1)
            self.assertEqual(pp012[0].severity, "note")
            self.assertIn(flag, pp012[0].remediation)


class TestFixturesAndIsolation(unittest.TestCase):
    def test_all_three_fixtures_via_cli_sarif(self) -> None:
        out_path = REPO_ROOT / ".tmp_test_sarif.json"
        try:
            code = cli_main(
                [
                    "audit",
                    str(FIXTURES_DIR / "bedrock_drift.jsonl"),
                    str(FIXTURES_DIR / "openai_responses_drift.jsonl"),
                    str(FIXTURES_DIR / "gemini_cache_drift.jsonl"),
                    "--format",
                    "sarif",
                    "--output",
                    str(out_path),
                ]
            )
            self.assertEqual(code, 0)
            sarif = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(sarif["runs"][0]["tool"]["driver"]["version"], "0.2.1")
            rule_ids = {r["ruleId"] for r in sarif["runs"][0]["results"]}
            for expected in ("PP001", "PP003", "PP005", "PP010", "PP011"):
                self.assertIn(expected, rule_ids)
        finally:
            if out_path.exists():
                out_path.unlink()

        # Verify each fixture parses cleanly
        for name in (
            "bedrock_drift.jsonl",
            "openai_responses_drift.jsonl",
            "gemini_cache_drift.jsonl",
        ):
            recs = load_trace_file(FIXTURES_DIR / name)
            self.assertGreaterEqual(len(recs), 2)

    def test_isolated_botocore_hook_import_without_httpx_or_starlette(self) -> None:
        src_dir = str(REPO_ROOT / "src")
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
            "assert prefixprobe.__version__ == '0.2.1'\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)


if __name__ == "__main__":
    unittest.main()


class TestV020AdversarialRegressions(unittest.TestCase):
    def test_openai_developer_breakpoint_and_contents_not_gemini(self) -> None:
        from prefixprobe.parsers import detect_provider, normalize_exchange

        self.assertEqual(
            detect_provider(
                endpoint="/v1/chat/completions",
                request_body={
                    "model": "gpt-4.1",
                    "messages": [{"role": "user", "content": "hi"}],
                    "contents": ["extra"],
                },
                response_body={"usage": {"prompt_tokens": 100}},
            ),
            "openai",
        )
        self.assertEqual(
            detect_provider(
                endpoint="/v1/responses",
                request_body={"model": "gpt-6.2", "input": "hi", "contents": ["extra"]},
                response_body={"usage": {"input_tokens": 100}},
            ),
            "openai",
        )
        req = normalize_exchange(
            {
                "model": "gpt-6.2",
                "input": [
                    {
                        "role": "developer",
                        "content": [
                            {
                                "type": "input_text",
                                "text": "x" * 2000,
                                "prompt_cache_breakpoint": {"ttl": "12h"},
                            }
                        ],
                    }
                ],
            },
            {"usage": {"input_tokens": 1200, "input_tokens_details": {"cached_tokens": 0}}},
            endpoint="/v1/responses",
        )
        self.assertEqual(len(req.cache_checkpoints), 1)
        self.assertEqual(req.cache_checkpoints[0]["ttl"], "12h")

    def test_gemini_nan_fallback_usage_metadata(self) -> None:
        from prefixprobe.parsers import normalize_exchange

        req = normalize_exchange(
            {"model": "gemini-4-pro", "contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
            {
                "usageMetadata": {
                    "promptTokenCount": float("nan"),
                    "prompt_token_count": 1234,
                    "cachedContentTokenCount": float("nan"),
                    "cached_content_token_count": 500,
                }
            },
        )
        self.assertEqual(req.input_tokens, 1234)
        self.assertEqual(req.cache_read_tokens, 500)
