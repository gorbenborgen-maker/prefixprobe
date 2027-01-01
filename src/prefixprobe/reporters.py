"""Output formatters (text, JSON, Markdown, JUnit XML, and SARIF v2.1.0)."""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from typing import Any
from urllib.parse import quote

from prefixprobe.models import AuditReport

SARIF_SCHEMA = (
    "https://raw.githubusercontent.com/oasis-tcs/sarif-spec/main/"
    "sarif-2.1/schema/sarif-schema-2.1.0.json"
)

_XML_ILLEGAL_RE = re.compile(r"[^\x09\x0A\x0D\x20-\uD7FF\uE000-\uFFFD]")


def _sanitize_json_value(val: Any) -> Any:
    """Replace NaN/Inf floats with None so JSON output is strictly RFC 8259 compliant."""
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, dict):
        return {k: _sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_sanitize_json_value(v) for v in val]
    if isinstance(val, tuple):
        return [_sanitize_json_value(v) for v in val]
    return val


def _strip_xml_illegal(text: str) -> str:
    return _XML_ILLEGAL_RE.sub("", text)


def _escape_md_cell(text: str) -> str:
    return (
        str(text)
        .replace("\r\n", " ")
        .replace("\n", " ")
        .replace("\r", " ")
        .replace("|", "\\|")
        .replace("`", "\\`")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _normalize_sarif_uri(raw: str) -> str:
    uri = (raw or "trace.jsonl").replace("\\", "/")
    if len(uri) >= 2 and uri[1] == ":" and uri[0].isalpha():
        return "file:///" + quote(uri, safe="/:")
    if uri.startswith("/") and not uri.startswith("//"):
        uri = uri.lstrip("/")
    return quote(uri, safe="/:")


def format_text(report: AuditReport) -> str:
    """Human-readable terminal report."""
    lines = [
        "=== prefixprobe KV/Prompt-Cache Audit Report ===",
        (
            f"Turns: {report.total_turns} total ({report.evaluated_turns} evaluated) | "
            f"Hits: {report.cache_hits} | Misses/Drifts: {report.cache_misses} "
            f"(drifts: {report.drift_events}) | Hit Rate: {report.hit_rate * 100:.1f}%"
        ),
        (
            f"Tokens: {report.total_input_tokens:,} input | "
            f"{report.total_cache_read_tokens:,} cache_read | "
            f"{report.total_cache_write_tokens:,} cache_write | "
            f"~{report.total_invalidated_tokens_est:,} invalidated"
        ),
        (
            f"Est. Wasted Cost: ${report.total_wasted_usd_est:.4f} this trace | "
            f"${report.projected_wasted_usd_per_1k_calls:.2f} / 1,000 calls "
            f"(pricing: {report.pricing_as_of})"
        ),
    ]
    if report.avg_ttft_hit_ms is not None or report.avg_ttft_miss_ms is not None:
        hit_s = f"{report.avg_ttft_hit_ms:.1f}ms" if report.avg_ttft_hit_ms is not None else "n/a"
        miss_s = (
            f"{report.avg_ttft_miss_ms:.1f}ms" if report.avg_ttft_miss_ms is not None else "n/a"
        )
        lines.append(f"Avg TTFT: hit={hit_s} | miss/drift={miss_s}")

    if not report.findings:
        lines.append("\nNo cache-drift or checkpoint issues detected.")
        return "\n".join(lines)

    lines.append(f"\nFindings ({len(report.findings)}):")
    for f in report.findings:
        cost_part = f" (~${f.wasted_usd_est:.4f})" if f.wasted_usd_est > 0 else ""
        lines.append(
            f"  [{f.severity.upper()}] {f.rule_id} {f.category} "
            f"(turn {f.turn_index}, {f.provider}/{f.model}, {f.json_pointer}){cost_part}"
        )
        lines.append(f"    {f.message}")
        if f.snippet_before or f.snippet_after:
            lines.append(f"    before: {f.snippet_before}")
            lines.append(f"    after:  {f.snippet_after}")
        lines.append(f"    fix:    {f.remediation}")
    return "\n".join(lines)


def format_json(report: AuditReport) -> str:
    return json.dumps(
        _sanitize_json_value(report.to_dict()),
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )


def format_markdown(report: AuditReport) -> str:
    """GitHub Step Summary / PR comment friendly Markdown report."""
    hit_pct = f"{report.hit_rate * 100:.1f}%"
    lines = [
        "## prefixprobe KV/Prompt-Cache Audit",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Evaluated Turns | {report.evaluated_turns} (of {report.total_turns}) |",
        (
            f"| Cache Hit Rate | **{hit_pct}** "
            f"({report.cache_hits} hits / {report.cache_misses} misses) |"
        ),
        f"| Drift Events | {report.drift_events} |",
        f"| Invalidated Tokens (est.) | ~{report.total_invalidated_tokens_est:,} |",
        (
            f"| Wasted Cost (est.) | **${report.total_wasted_usd_est:.4f}** "
            f"(${report.projected_wasted_usd_per_1k_calls:.2f} / 1k calls) |"
        ),
    ]
    if report.findings:
        lines.extend(
            [
                "",
                "### Findings",
                "",
                "| Rule | Severity | Turn | Pointer | Category | Est. Waste |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for f in report.findings:
            ptr = _escape_md_cell(f.json_pointer)
            cat = _escape_md_cell(f.category)
            rule = _escape_md_cell(f.rule_id)
            sev = _escape_md_cell(f.severity)
            lines.append(
                f"| `{rule}` | {sev} | {f.turn_index} | `{ptr}` | "
                f"`{cat}` | ${f.wasted_usd_est:.4f} |"
            )
    else:
        lines.extend(["", "No prompt-cache regressions detected."])
    return "\n".join(lines)


def format_junit(report: AuditReport) -> str:
    """JUnit XML report for CI test dashboards."""
    findings_by_turn: dict[tuple[str, str, int], list] = {}
    for f in report.findings:
        findings_by_turn.setdefault((f.source_file, f.session_id, f.turn_index), []).append(f)

    failed_testcases = sum(
        1 for t in report.turns if findings_by_turn.get((t.source_file, t.session_id, t.turn_index))
    )
    suite = ET.Element(
        "testsuite",
        attrib={
            "name": "prefixprobe",
            "tests": str(max(1, len(report.turns))),
            "failures": str(failed_testcases),
            "errors": "0",
        },
    )

    if not report.turns:
        ET.SubElement(suite, "testcase", attrib={"classname": "prefixprobe", "name": "empty_trace"})
    else:
        for t in report.turns:
            tc = ET.SubElement(
                suite,
                "testcase",
                attrib={
                    "classname": _strip_xml_illegal(f"prefixprobe.{t.provider}.{t.session_id}"),
                    "name": _strip_xml_illegal(f"turn_{t.turn_index}_{t.model}"),
                },
            )
            for f in findings_by_turn.get((t.source_file, t.session_id, t.turn_index), []):
                fail = ET.SubElement(
                    tc,
                    "failure",
                    attrib={
                        "type": _strip_xml_illegal(f.category),
                        "message": _strip_xml_illegal(f"{f.rule_id}: {f.message}"),
                    },
                )
                fail.text = _strip_xml_illegal(f"Pointer: {f.json_pointer}\nFix: {f.remediation}")

    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(suite, encoding="unicode")


RULE_METADATA: dict[str, dict[str, str]] = {
    "PP001": {
        "name": "DYNAMIC_TIMESTAMP_OR_UUID",
        "short": "Volatile timestamp, UUID, epoch, or ID inside system prompt",
    },
    "PP002": {
        "name": "JSON_KEY_ORDER_DRIFT",
        "short": "Semantically identical JSON with shifted wire key order",
    },
    "PP003": {
        "name": "TOOL_ORDER_DRIFT",
        "short": "Identical tool definitions reordered between turns",
    },
    "PP004": {
        "name": "TOOL_SCHEMA_MUTATION",
        "short": "Tool list or schema mutated mid-session",
    },
    "PP005": {
        "name": "SYSTEM_PROMPT_MUTATION",
        "short": "System prompt or cache-coupled generation config mutated mid-session",
    },
    "PP006": {
        "name": "CHECKPOINT_BELOW_MIN_TOKENS",
        "short": "Cache checkpoint placed below model minimum token threshold",
    },
    "PP007": {
        "name": "CHECKPOINT_LIMIT_EXCEEDED",
        "short": "Request exceeds provider cache checkpoint limit",
    },
    "PP008": {
        "name": "HISTORY_MUTATION",
        "short": "Prior conversation history rewritten or truncated in place",
    },
    "PP009": {
        "name": "SILENT_CACHE_MISS",
        "short": "Byte-identical prefix reported zero cached read tokens",
    },
    "PP010": {
        "name": "MISSING_CACHE_CHECKPOINT",
        "short": "Large repeated prefix missing cache checkpoint or uncached instructions",
    },
    "PP011": {
        "name": "MIXED_TTL_ORDERING",
        "short": "Mixed-TTL checkpoint ordering error or unsupported TTL on 5m-only model",
    },
    "PP012": {
        "name": "CACHE_TELEMETRY_MISSING",
        "short": "vLLM/SGLang response missing prompt_tokens_details cache telemetry",
    },
}


def format_sarif(report: AuditReport, version: str = "0.2.2") -> str:
    """SARIF v2.1.0 output for GitHub Code Scanning (100% open-source, no paid tier)."""
    rules_seen: dict[str, dict] = {}
    results: list[dict] = []

    valid_levels = {"error", "warning", "note", "none"}
    for f in report.findings:
        level = f.severity if f.severity in valid_levels else "warning"
        if f.rule_id not in rules_seen:
            meta = RULE_METADATA.get(f.rule_id, {})
            short_text = meta.get("short") or f.category.replace("_", " ").title()
            canonical_name = meta.get("name") or f.category
            rules_seen[f.rule_id] = {
                "id": f.rule_id,
                "name": canonical_name,
                "shortDescription": {"text": short_text},
                "help": {"text": f.remediation},
                "defaultConfiguration": {"level": level},
            }
        uri = _normalize_sarif_uri(f.source_file)
        results.append(
            {
                "ruleId": f.rule_id,
                "level": level,
                "message": {"text": f"{f.message} Fix: {f.remediation}"},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": uri},
                            "region": {"startLine": max(1, f.turn_index + 1)},
                        },
                        "logicalLocations": [
                            {
                                "fullyQualifiedName": (
                                    f"{f.session_id}:turn[{f.turn_index}]{f.json_pointer}"
                                ),
                                "kind": "member",
                            }
                        ],
                    }
                ],
                "properties": {
                    "provider": f.provider,
                    "model": f.model,
                    "jsonPointer": f.json_pointer,
                    "invalidatedTokensEst": f.invalidated_tokens_est,
                    "wastedUsdEst": round(f.wasted_usd_est, 6),
                },
            }
        )

    sarif = {
        "$schema": SARIF_SCHEMA,
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "prefixprobe",
                        "version": version,
                        "informationUri": "https://github.com/gorbenborgen-maker/prefixprobe",
                        "rules": list(rules_seen.values()),
                    }
                },
                "results": results,
            }
        ],
    }
    return json.dumps(
        _sanitize_json_value(sarif),
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )
