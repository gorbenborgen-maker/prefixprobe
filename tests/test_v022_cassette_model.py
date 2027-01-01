"""Regression tests for v0.2.2: converse-local cassette model_id/modelId extraction."""

from __future__ import annotations

import json
from pathlib import Path

from prefixprobe.parsers import load_trace_file


def test_jsonl_converse_local_cassette_extracts_model_id(tmp_path: Path) -> None:
    cassette = tmp_path / "converse_cassettes.jsonl"
    records = [
        {
            "model_id": "llama3.2:3b",
            "request": {
                "system": [{"text": "You are concise."}, {"cachePoint": {"type": "default"}}],
                "messages": [{"role": "user", "content": [{"text": "hi"}]}],
            },
            "response": {"usage": {"inputTokens": 50, "cacheWriteInputTokens": 20}},
        },
        {
            "modelId": "us.anthropic.claude-sonnet-4-20250514-v1:0",
            "request": {
                "system": [{"text": "You are concise."}, {"cachePoint": {"type": "default"}}],
                "messages": [{"role": "user", "content": [{"text": "hi again"}]}],
            },
            "response": {"usage": {"inputTokens": 55, "cacheReadInputTokens": 20}},
        },
    ]
    cassette.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    loaded = load_trace_file(cassette)
    assert len(loaded) == 2
    assert loaded[0].provider == "bedrock"
    assert loaded[0].model == "llama3.2:3b"
    assert loaded[1].provider == "bedrock"
    assert loaded[1].model == "us.anthropic.claude-sonnet-4-20250514-v1:0"


def test_single_doc_cassette_extracts_entry_model_id(tmp_path: Path) -> None:
    cassette = tmp_path / "vcr.json"
    doc = {
        "interactions": [
            {
                "model_id": "deepseek-r1:8b",
                "request": {
                    "path": "/converse",
                    "body": {"messages": [{"role": "user", "content": [{"text": "ping"}]}]},
                },
                "response": {"body": {"usage": {"inputTokens": 12}}},
            }
        ]
    }
    cassette.write_text(json.dumps(doc), encoding="utf-8")

    loaded = load_trace_file(cassette)
    assert len(loaded) == 1
    assert loaded[0].provider == "bedrock"
    assert loaded[0].model == "deepseek-r1:8b"


def test_model_extraction_skips_whitespace_and_non_string_values(tmp_path: Path) -> None:
    cassette = tmp_path / "edge.jsonl"
    records = [
        {"model": "   ", "model_id": "llama3.2:3b", "request": {}, "response": {}},
        {"model": 123, "modelId": "deepseek-r1:8b", "request": {}, "response": {}},
        {"model_id": "   ", "request": {"model_id": "inner-model"}, "response": {}},
    ]
    cassette.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    loaded = load_trace_file(cassette)
    assert [r.model for r in loaded] == ["llama3.2:3b", "deepseek-r1:8b", "inner-model"]
