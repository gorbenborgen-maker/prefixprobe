"""Data models for prefixprobe KV/prompt-cache auditing."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ProviderSpec:
    """Cache behavior and pricing parameters for a provider/model pair."""

    provider: str
    model_pattern: str
    input_per_mtok_usd: float
    cache_read_per_mtok_usd: float
    cache_write_per_mtok_usd: float
    min_cacheable_tokens: int
    max_checkpoints: int | None = None
    requires_explicit_checkpoint: bool = False
    block_size_tokens: int = 1
    ttl_seconds: int = 300
    notes: str = ""
    allowed_ttls: tuple[str, ...] | None = None
    cache_write_12h_per_mtok_usd: float | None = None


@dataclass
class NormalizedRequest:
    """Provider-agnostic representation of a single LLM request for prefix diffing."""

    provider: str
    model: str
    session_id: str = "default"
    turn_index: int = 0
    endpoint: str = ""
    tools: list[Any] = field(default_factory=list)
    system: list[Any] = field(default_factory=list)
    messages: list[Any] = field(default_factory=list)
    raw_tools_json: str = ""
    raw_system_json: str = ""
    raw_messages_json: str = ""
    cache_checkpoints: list[dict[str, Any]] = field(default_factory=list)
    estimated_prefix_tokens: int = 0
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    ttft_ms: float | None = None
    total_latency_ms: float | None = None
    timestamp_s: float | None = None
    source_file: str = ""
    has_prompt_tokens_details: bool = False
    uses_top_level_instructions: bool = False
    cache_write_ttl_30m_tokens: int = 0
    cache_write_ttl_12h_tokens: int = 0
    config_fingerprint: dict[str, Any] = field(default_factory=dict)


@dataclass
class DriftFinding:
    """Single cache-drift or misconfiguration finding on a request turn."""

    rule_id: str
    severity: str  # "error" | "warning" | "note"
    category: str
    turn_index: int
    session_id: str
    provider: str
    model: str
    json_pointer: str
    message: str
    remediation: str
    invalidated_tokens_est: int = 0
    wasted_usd_est: float = 0.0
    snippet_before: str = ""
    snippet_after: str = ""
    source_file: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TurnAuditSummary:
    """Per-turn cache hit/miss and latency metrics."""

    turn_index: int
    session_id: str
    provider: str
    model: str
    status: str  # "baseline" | "hit" | "miss" | "drift" | "uncacheable"
    shared_prefix_chars: int
    shared_prefix_tokens_est: int
    input_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    wasted_usd_est: float
    ttft_ms: float | None = None
    finding_ids: list[str] = field(default_factory=list)
    source_file: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AuditReport:
    """Aggregate report produced by PrefixAuditor across all observed turns."""

    total_turns: int
    evaluated_turns: int
    cache_hits: int
    cache_misses: int
    drift_events: int
    hit_rate: float
    total_input_tokens: int
    total_cache_read_tokens: int
    total_cache_write_tokens: int
    total_invalidated_tokens_est: int
    total_wasted_usd_est: float
    projected_wasted_usd_per_1k_calls: float
    avg_ttft_hit_ms: float | None
    avg_ttft_miss_ms: float | None
    findings: list[DriftFinding] = field(default_factory=list)
    turns: list[TurnAuditSummary] = field(default_factory=list)
    pricing_as_of: str = "2027-Q1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_turns": self.total_turns,
            "evaluated_turns": self.evaluated_turns,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "drift_events": self.drift_events,
            "hit_rate": round(self.hit_rate, 4),
            "total_input_tokens": self.total_input_tokens,
            "total_cache_read_tokens": self.total_cache_read_tokens,
            "total_cache_write_tokens": self.total_cache_write_tokens,
            "total_invalidated_tokens_est": self.total_invalidated_tokens_est,
            "total_wasted_usd_est": round(self.total_wasted_usd_est, 6),
            "projected_wasted_usd_per_1k_calls": round(
                self.projected_wasted_usd_per_1k_calls, 4
            ),
            "avg_ttft_hit_ms": (
                round(self.avg_ttft_hit_ms, 2) if self.avg_ttft_hit_ms is not None else None
            ),
            "avg_ttft_miss_ms": (
                round(self.avg_ttft_miss_ms, 2) if self.avg_ttft_miss_ms is not None else None
            ),
            "pricing_as_of": self.pricing_as_of,
            "findings": [f.to_dict() for f in self.findings],
            "turns": [t.to_dict() for t in self.turns],
        }
