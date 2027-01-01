"""CLI entry point for prefixprobe (proxy, audit, demo)."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

from prefixprobe import __version__
from prefixprobe.engine import PrefixAuditor
from prefixprobe.parsers import load_trace_file, normalize_exchange
from prefixprobe.reporters import (
    format_json,
    format_junit,
    format_markdown,
    format_sarif,
    format_text,
)


def _render_report(report, fmt: str) -> str:
    if fmt == "json":
        return format_json(report)
    if fmt == "md":
        return format_markdown(report)
    if fmt == "junit":
        return format_junit(report)
    if fmt == "sarif":
        return format_sarif(report, version=__version__)
    return format_text(report)


def _run_audit(args: argparse.Namespace) -> int:
    if args.fail_below_hit_rate is not None and not (0.0 <= args.fail_below_hit_rate <= 1.0):
        print(
            "prefixprobe error: --fail-below-hit-rate must be between 0.0 and 1.0",
            file=sys.stderr,
        )
        return 2
    if args.max_wasted_usd is not None and (
        not math.isfinite(args.max_wasted_usd) or args.max_wasted_usd < 0.0
    ):
        print("prefixprobe error: --max-wasted-usd must be >= 0.0", file=sys.stderr)
        return 2
    if args.min_turns is not None and args.min_turns < 0:
        print("prefixprobe error: --min-turns must be >= 0", file=sys.stderr)
        return 2

    auditor = PrefixAuditor()
    for trace_path in args.traces:
        try:
            records = load_trace_file(trace_path, provider=args.provider)
        except (OSError, json.JSONDecodeError, ValueError, RecursionError) as exc:
            print(f"prefixprobe error reading {trace_path}: {exc}", file=sys.stderr)
            return 2
        for rec in records:
            auditor.observe(rec)

    report = auditor.report()
    rendered = _render_report(report, args.format)
    if args.output:
        out_path = Path(args.output)
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(rendered + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"prefixprobe error writing {out_path}: {exc}", file=sys.stderr)
            return 2
    else:
        print(rendered)

    failed = False
    if args.min_turns is not None and report.total_turns < args.min_turns:
        failed = True
    if args.fail_below_hit_rate is not None and report.hit_rate < args.fail_below_hit_rate:
        failed = True
    if args.max_wasted_usd is not None and report.total_wasted_usd_est > args.max_wasted_usd:
        failed = True
    if args.fail_on_drift and report.drift_events > 0:
        failed = True
    return 1 if failed else 0


def _run_demo(args: argparse.Namespace) -> int:
    """Run a realistic 4-turn AWS Bedrock demo trace showing clean hit + 2 real drift bugs."""
    static_doc = "AWS Bedrock architecture runbook. " * 220
    tool_a = {
        "toolSpec": {
            "name": "query_metrics",
            "description": "Query CloudWatch metrics",
            "inputSchema": {
                "json": {"type": "object", "properties": {"metric": {"type": "string"}}}
            },
        }
    }
    tool_b = {
        "toolSpec": {
            "name": "list_alarms",
            "description": "List active alarms",
            "inputSchema": {
                "json": {"type": "object", "properties": {"region": {"type": "string"}}}
            },
        }
    }
    cp = {"cachePoint": {"type": "default"}}
    ep = "/model/us.anthropic.claude-sonnet-4-20250514-v1:0/converse"

    demo_turns = [
        (
            {
                "toolConfig": {"tools": [tool_a, tool_b, cp]},
                "system": [{"text": f"System time: 2027-01-01T10:00:00Z\n{static_doc}"}, cp],
                "messages": [{"role": "user", "content": [{"text": "Check latency."}]}],
            },
            {
                "usage": {
                    "inputTokens": 2100,
                    "cacheWriteInputTokens": 2050,
                    "cacheReadInputTokens": 0,
                }
            },
            890.0,
        ),
        (
            {
                "toolConfig": {"tools": [tool_a, tool_b, cp]},
                "system": [{"text": f"System time: 2027-01-01T10:00:00Z\n{static_doc}"}, cp],
                "messages": [
                    {"role": "user", "content": [{"text": "Check latency."}]},
                    {"role": "assistant", "content": [{"text": "p99 is 140ms."}]},
                    {"role": "user", "content": [{"text": "Any alarms?"}]},
                ],
            },
            {
                "usage": {
                    "inputTokens": 2140,
                    "cacheWriteInputTokens": 0,
                    "cacheReadInputTokens": 2050,
                }
            },
            210.0,
        ),
        (
            {
                "toolConfig": {"tools": [tool_a, tool_b, cp]},
                "system": [{"text": f"System time: 2027-01-01T10:01:12Z\n{static_doc}"}, cp],
                "messages": [
                    {"role": "user", "content": [{"text": "Check latency."}]},
                    {"role": "assistant", "content": [{"text": "p99 is 140ms."}]},
                    {"role": "user", "content": [{"text": "Any alarms?"}]},
                    {"role": "assistant", "content": [{"text": "None."}]},
                    {"role": "user", "content": [{"text": "Summarize."}]},
                ],
            },
            {
                "usage": {
                    "inputTokens": 2180,
                    "cacheWriteInputTokens": 2050,
                    "cacheReadInputTokens": 0,
                }
            },
            940.0,
        ),
        (
            {
                "toolConfig": {"tools": [tool_b, tool_a, cp]},
                "system": [{"text": f"System time: 2027-01-01T10:01:12Z\n{static_doc}"}, cp],
                "messages": [
                    {"role": "user", "content": [{"text": "Check latency."}]},
                    {"role": "assistant", "content": [{"text": "p99 is 140ms."}]},
                    {"role": "user", "content": [{"text": "Any alarms?"}]},
                    {"role": "assistant", "content": [{"text": "None."}]},
                    {"role": "user", "content": [{"text": "Summarize."}]},
                    {"role": "assistant", "content": [{"text": "All green."}]},
                    {"role": "user", "content": [{"text": "Thanks!"}]},
                ],
            },
            {
                "usage": {
                    "inputTokens": 2210,
                    "cacheWriteInputTokens": 2050,
                    "cacheReadInputTokens": 0,
                }
            },
            960.0,
        ),
    ]

    auditor = PrefixAuditor()
    for idx, (req, resp, ttft) in enumerate(demo_turns):
        auditor.observe(
            normalize_exchange(
                req,
                resp,
                endpoint=ep,
                provider="bedrock",
                session_id="demo",
                turn_index=idx,
                ttft_ms=ttft,
                source_file="demo_trace.jsonl",
            )
        )
    rendered = _render_report(auditor.report(), args.format)
    if args.output:
        out_path = Path(args.output)
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(rendered + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"prefixprobe error writing {out_path}: {exc}", file=sys.stderr)
            return 2
    else:
        print(rendered)
    return 0


def _run_proxy(args: argparse.Namespace) -> int:
    if not (1 <= args.port <= 65535):
        print("prefixprobe error: --port must be between 1 and 65535", file=sys.stderr)
        return 2
    if not math.isfinite(args.timeout) or args.timeout <= 0.0:
        print("prefixprobe error: --timeout must be a finite number > 0", file=sys.stderr)
        return 2

    import uvicorn

    from prefixprobe.proxy import create_proxy_app, validate_upstream_url

    try:
        upstream = validate_upstream_url(args.upstream)
    except ValueError as exc:
        print(f"prefixprobe error: {exc}", file=sys.stderr)
        return 2

    admin_token = args.admin_token or os.environ.get("PREFIXPROBE_ADMIN_TOKEN") or None
    auditor = PrefixAuditor()
    app = create_proxy_app(
        upstream,
        provider=args.provider,
        auditor=auditor,
        trace_path=args.trace,
        timeout_s=args.timeout,
        canonicalize=args.canonicalize,
        inject_include_usage=args.inject_include_usage,
        admin_token=admin_token,
        redact_bodies=args.redact_bodies,
    )
    print(f"prefixprobe v{__version__} listening on http://{args.host}:{args.port} -> {upstream}")
    print(f"Live audit report: http://{args.host}:{args.port}/_prefixprobe/report")
    try:
        uvicorn.run(
            app,
            host=args.host,
            port=args.port,
            log_level=args.log_level,
            access_log=False,
        )
    finally:
        print("\n" + format_text(auditor.report()))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prefixprobe",
        description=(
            "Runtime & CI KV/prompt-cache drift auditor for Bedrock, Anthropic, "
            "OpenAI, Gemini, vLLM, SGLang, llama.cpp, and Ollama."
        ),
    )
    parser.add_argument("--version", action="version", version=f"prefixprobe {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_proxy = sub.add_parser("proxy", help="Run transparent HTTP/SSE cache-auditing proxy.")
    p_proxy.add_argument(
        "--upstream", required=True, help="Upstream base URL (e.g. http://127.0.0.1:11434)"
    )
    p_proxy.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_proxy.add_argument("--port", type=int, default=8790, help="Bind port (default: 8790)")
    provider_choices = [
        "auto",
        "bedrock",
        "anthropic",
        "openai",
        "gemini",
        "vllm",
        "sglang",
        "llamacpp",
        "ollama",
    ]
    p_proxy.add_argument(
        "--provider",
        choices=provider_choices,
        default="auto",
        help="Provider hint: auto|bedrock|anthropic|openai|gemini|vllm|sglang|llamacpp|ollama",
    )
    p_proxy.add_argument("--trace", default=None, help="Optional JSONL path to record traces")
    p_proxy.add_argument(
        "--timeout", type=float, default=120.0, help="Upstream request timeout in seconds"
    )
    p_proxy.add_argument(
        "--canonicalize",
        action="store_true",
        help="Deterministically sort tools and JSON keys before forwarding requests",
    )
    p_proxy.add_argument(
        "--inject-include-usage",
        action="store_true",
        help="Inject stream_options.include_usage=true on OpenAI-compatible streaming requests",
    )
    p_proxy.add_argument("--log-level", default="info", help="Uvicorn log level")
    p_proxy.add_argument(
        "--admin-token",
        default=None,
        help="Optional Bearer token required for /_prefixprobe/report and /reset "
        "(or set PREFIXPROBE_ADMIN_TOKEN)",
    )
    p_proxy.add_argument(
        "--redact-bodies",
        action="store_true",
        help="Omit raw request bodies from --trace JSONL (write metadata and hashes only)",
    )

    p_audit = sub.add_parser(
        "audit", help="Audit recorded JSONL traces or converse-local VCR cassettes."
    )
    p_audit.add_argument("traces", nargs="+", help="Path(s) to JSONL traces or cassette JSON files")
    p_audit.add_argument(
        "--provider",
        choices=provider_choices,
        default="auto",
        help="Provider override (default: auto)",
    )
    p_audit.add_argument(
        "--format", choices=["text", "json", "md", "junit", "sarif"], default="text"
    )
    p_audit.add_argument("--output", default=None, help="Write report to file instead of stdout")
    p_audit.add_argument(
        "--min-turns",
        type=int,
        default=None,
        help="Exit 1 if total observed turns < threshold",
    )
    p_audit.add_argument(
        "--fail-below-hit-rate",
        type=float,
        default=None,
        help="Exit 1 if hit rate < threshold (0.0-1.0)",
    )
    p_audit.add_argument(
        "--max-wasted-usd",
        type=float,
        default=None,
        help="Exit 1 if estimated wasted USD > threshold",
    )
    p_audit.add_argument(
        "--fail-on-drift", action="store_true", help="Exit 1 if any prefix drift event occurred"
    )

    p_demo = sub.add_parser("demo", help="Run built-in 4-turn Bedrock cache-drift demo.")
    p_demo.add_argument(
        "--format", choices=["text", "json", "md", "junit", "sarif"], default="text"
    )
    p_demo.add_argument("--output", default=None, help="Write report to file instead of stdout")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "audit":
        return _run_audit(args)
    if args.command == "demo":
        return _run_demo(args)
    if args.command == "proxy":
        return _run_proxy(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
