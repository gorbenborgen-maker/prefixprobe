"""prefixprobe: Runtime & CI KV/prompt-cache drift auditor for LLM stacks."""

from prefixprobe.botocore_hook import BotocoreProbeHandle, attach_botocore
from prefixprobe.engine import PrefixAuditor
from prefixprobe.models import AuditReport, DriftFinding, NormalizedRequest, TurnAuditSummary
from prefixprobe.parsers import load_trace_file, normalize_exchange
from prefixprobe.reporters import (
    format_json,
    format_junit,
    format_markdown,
    format_sarif,
    format_text,
)

__version__ = "0.2.1"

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
        from prefixprobe.proxy import create_proxy_app

        return create_proxy_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
