"""prefixbrace: Runtime & CI KV/prompt-cache drift auditor for LLM stacks."""

from prefixbrace.botocore_hook import BotocoreProbeHandle, attach_botocore
from prefixbrace.engine import PrefixAuditor
from prefixbrace.models import AuditReport, DriftFinding, NormalizedRequest, TurnAuditSummary
from prefixbrace.parsers import load_trace_file, normalize_exchange
from prefixbrace.reporters import (
    format_json,
    format_junit,
    format_markdown,
    format_sarif,
    format_text,
)

__version__ = "0.3.0"

__all__ = [
    "AuditReport",
    "BotocoreProbeHandle",
    "DriftFinding",
    "NormalizedRequest",
    "PrefixAuditor",
    "TurnAuditSummary",
    "__version__",
    "attach_botocore",
    "create_proxy_app",
    "format_json",
    "format_junit",
    "format_markdown",
    "format_sarif",
    "format_text",
    "load_trace_file",
    "normalize_exchange",
]


def __getattr__(name: str):
    if name == "create_proxy_app":
        from prefixbrace.proxy import create_proxy_app

        return create_proxy_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
