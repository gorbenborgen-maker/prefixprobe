# prefixbrace
**Runtime & CI KV/prompt-cache drift auditor, transparent HTTP/SSE/EventStream proxy, and 1-line `botocore` hook for AWS Bedrock, Anthropic, OpenAI, Google Gemini, vLLM, SGLang, llama.cpp, and Ollama.**

Created and maintained by **[gorbenborgen-maker](https://github.com/gorbenborgen-maker)**.

Prompt caching and local KV-cache reuse are **byte-exact prefix matching**. A reordered MCP tool, a serialized JSON key flip, a `{{ now }}` timestamp in the system prompt, a mixed `5m`/`1h` checkpoint order, a `thinkingLevel` flip on Gemini, or a `cachePoint` placed below the model's minimum token threshold silently busts your cache and multiplies input cost and TTFT with zero HTTP errors.

Static linters only see source files on disk. **`prefixbrace`** inspects the **actual wire payloads** sent at runtime and in CI.

## 1-Command Quickstart

```bash
uvx prefixbrace audit fixtures/bedrock_drift.jsonl
```

Or install directly:

```bash
pip install prefixbrace
prefixbrace demo
```

## Architecture

```mermaid
flowchart LR
    App["LLM App / Agent / CI Suite"] -->|botocore hook| Hook["prefixbrace.botocore_hook\n(zero extra deps)"]
    App -->|HTTP / SSE / EventStream| Proxy["prefixbrace proxy\n(--canonicalize, safe redaction)"]
    Traces["JSONL / VCR Cassettes"] --> Audit["prefixbrace audit"]
    Hook --> Engine["PrefixAuditor Engine\n(PP001–PP012)"]
    Proxy --> Engine
    Audit --> Engine
    Engine --> Out["text · JSON · Markdown · JUnit · SARIF v2.1.0"]
```

## Provider Matrix (All 8 Providers)

| Provider | Wire Format / Telemetry | Caching & Drift Features |
| --- | --- | --- |
| **`bedrock`** | Converse & ConverseStream (`cachePoint`, EventStream `metadata.usage`) | Inclusive token accounting, Claude 5/4.8/4.7/4.6/4.5 thresholds, Nova 5m-only TTL (`PP011`) |
| **`anthropic`** | Messages API (`cache_control`) | Claude 5.5/5 (`512`, `0.05x`), Opus 4.7 (`2048`), Opus 4.5/4.6 & Haiku 4.5 (`4096`), mixed-TTL check (`PP011`) |
| **`openai`** | Chat Completions & Responses API (`/v1/responses`) | `input`, `prompt_cache_breakpoint`, `cache_write_tokens_details`, GPT-5.6/6 pricing, GPT-6.2+ `instructions` warning (`PP010`) |
| **`gemini`** | `generateContent` (`usageMetadata`, `interaction.usage`) | `systemInstruction`, Gemini 4/3/2.5/2 thresholds, `responseMimeType`/`thinkingLevel` drift (`PP005`) |
| **`vllm`** | OpenAI-compatible (`/v1/chat/completions`) | Automatic Prefix Caching (16-token blocks), telemetry hint (`PP012`: `--enable-prompt-tokens-details`) |
| **`sglang`** | OpenAI-compatible (`/v1/chat/completions`) | RadixAttention prefix cache, telemetry hint (`PP012`: `--enable-cache-report`) |
| **`llamacpp`** | `/completion` & OpenAI-compatible (`timings.cache_n`) | Reads `cache_n` and `prompt_n + cache_n` directly from server timings |
| **`ollama`** | `/api/chat` & `/v1` (`prompt_eval_cached_count`) | Native `prompt_eval_count` & `prompt_eval_cached_count` extraction |

## Rules Detected (`PP001`–`PP012`)

| Rule | Severity | Category | What It Catches |
| --- | --- | --- | --- |
| `PP001` | error | `DYNAMIC_TIMESTAMP_OR_UUID` | ISO timestamps, RFC2822 dates, UUIDs, Unix epochs, or request IDs inside `system` |
| `PP002` | error | `JSON_KEY_ORDER_DRIFT` | Semantically identical JSON whose wire key order changed |
| `PP003` | error | `TOOL_ORDER_DRIFT` | Same tools reordered between turns (classic MCP aggregator race) |
| `PP004` | error | `TOOL_SCHEMA_MUTATION` | Tool list or schema mutated mid-session |
| `PP005` | warning | `SYSTEM_PROMPT_MUTATION` | System prompt or Gemini `generationConfig`/`thinkingConfig` mutated mid-session |
| `PP006` | warning | `CHECKPOINT_BELOW_MIN_TOKENS` | `cachePoint` / `cache_control` placed below model minimum tokens |
| `PP007` | error | `CHECKPOINT_LIMIT_EXCEEDED` | More than 4 cache checkpoints in a Bedrock/Anthropic request |
| `PP008` | warning | `HISTORY_MUTATION` | Earlier turns in `messages` rewritten or truncated in place |
| `PP009` | warning | `SILENT_CACHE_MISS` | Byte-identical prefix above threshold returned `0` cached read tokens |
| `PP010` | warning | `MISSING_CACHE_CHECKPOINT` / `INSTRUCTIONS_UNCACHED_POSITION` | Missing Bedrock/Anthropic checkpoints, or GPT-6.2+ top-level `instructions` in Responses API |
| `PP011` | error | `MIXED_TTL_ORDERING` / `INVALID_CACHE_TTL` | `5m` checkpoint before `1h` checkpoint, or explicit TTL on 5m-only Amazon Nova |
| `PP012` | note | `CACHE_TELEMETRY_MISSING` | Multi-turn vLLM/SGLang trace missing `prompt_tokens_details` telemetry flag |

## Usage

### 1. Zero-Proxy `botocore` Hook (AWS Bedrock `Converse` & `ConverseStream`)

Install the optional AWS extra with `pip install "prefixbrace[aws]"`.

```python
import boto3
from prefixbrace import attach_botocore, format_text

client = boto3.client("bedrock-runtime")
with attach_botocore(client, trace_path="bedrock_trace.jsonl") as probe:
    ...
    print(format_text(probe.report()))
```

### 2. Transparent HTTP/SSE/EventStream Proxy

```bash
prefixbrace proxy --upstream http://127.0.0.1:11434 --port 8790 \
  --canonicalize --inject-include-usage --timeout 120 --trace session.jsonl
curl http://127.0.0.1:8790/_prefixbrace/report
```

- `--canonicalize`: deterministically sorts `tools` by name (preserving `cachePoint`, `cache_control`, and `prompt_cache_breakpoint` barriers) and serializes JSON with `sort_keys=True`.
- `--inject-include-usage`: injects `stream_options.include_usage=true` on OpenAI-compatible Chat Completions streams only (automatically skipped for Bedrock EventStream, Anthropic Messages, OpenAI `/v1/responses`, and Gemini endpoints).
- `--admin-token <token>` (or env `PREFIXBRACE_ADMIN_TOKEN`): requires `Authorization: Bearer <token>` on `/_prefixbrace/report` and `/_prefixbrace/reset`.
- `--redact-bodies`: omits raw request bodies from `--trace` JSONL, writing SHA-256 hashes and structural metadata only (trace files are created with `0o600` permissions).
- When running via Docker, bind to localhost unless you protect the port: `docker run -p 127.0.0.1:8790:8790 ghcr.io/gorbenborgen-maker/prefixbrace`.

### 3. GitHub Action + SARIF Code Scanning

```yaml
permissions:
  contents: read
  security-events: write

steps:
  - uses: actions/checkout@v4
    with:
      persist-credentials: false
  - uses: gorbenborgen-maker/prefixbrace@v0.3.0
    with:
      traces: fixtures/bedrock_drift.jsonl
      format: sarif
      output: prefixbrace.sarif
      fail-below-hit-rate: "0.80"
  - name: Upload SARIF to GitHub Code Scanning
    if: always()
    uses: github/codeql-action/upload-sarif@v4
    with:
      sarif_file: prefixbrace.sarif
```

Native cassette support for **`converse-local` VCR cassettes** (`prefixbrace audit cassette.json`). For dedicated runtime canonicalization/caching proxy workloads alongside `prefixbrace` auditing, see **[CallBrace](https://github.com/gorbenborgen-maker/callbrace)** and **[converse-local](https://github.com/gorbenborgen-maker/converse-local)**.

## Honest Limitations

- **Token estimation is heuristic** (~4 chars/token) when provider usage counters are absent or unavailable offline.
- **Cost estimates are reference list prices** (`pricing_as_of: 2027-Q1`) and do not reflect custom enterprise discounts, regional uplifts, or batch tiers.
- **Server-side eviction is not directly observable**: `PP009` can flag TTL expiration or cross-region routing misses, but cannot inspect internal GPU KV-cache eviction queues.
- **No TLS-MITM certificate generation**: use `attach_botocore` or point your SDK's `base_url` at `prefixbrace proxy` over localhost/private VPC.
- **Streaming usage capture** depends on the upstream emitting usage events (e.g. `stream_options.include_usage` for OpenAI-compatible chat streams, or `--enable-prompt-tokens-details` / `--enable-cache-report` on vLLM/SGLang).

## Part of the Local-First AI Agent Stack

Built and maintained by **[gorbenborgen-maker](https://github.com/gorbenborgen-maker)** — all 7 tools are **Apache-2.0**, offline-first, zero-telemetry, and verified together in a single Python 3.10–3.13 environment with **zero dependency conflicts**.

<p align="center">
  <a href="https://github.com/gorbenborgen-maker">
    <img src="https://raw.githubusercontent.com/gorbenborgen-maker/gorbenborgen-maker/main/stack-architecture.svg" alt="Local-First AI Agent Stack Architecture" width="100%">
  </a>
</p>

### Why connect `prefixbrace` with the rest of the stack?

- **Live alert → exact byte-level root cause:** When `ctxhud` Cache Doctor flags `SUBAGENT_PREFIX_SHIFT` or `INSTRUCTION_EDIT` during a coding-agent session, run `prefixbrace` to pinpoint the exact header, tool schema, or system prompt line that invalidated the KV cache.
- **Zero-cost local Bedrock & OpenAI trace capture:** Chain `prefixbrace` (`:8790`) → `converse-local` (`:8788`) → `CallBrace` (`:8787`) to capture clean traces and audit `converse-local` VCR cassettes directly (`prefixbrace audit cassettes/`).
- **3-layer offline CI quality gate:** Pair `prefixbrace` (prompt/KV-cache drift) with `quantbrace` (GGUF quantization drift) and `sigdiff` (statistical eval pass-rate drift) — all three emit native GitHub **SARIF** and **JUnit**.

```bash
# Install the entire stack in one clean venv (zero dependency conflicts)
pip install callbrace converse-local prefixbrace ctxhud sigdiff mcpbrace quantbrace

# Proxy live traffic through converse-local (:8788) -> CallBrace (:8787)
prefixbrace proxy --upstream http://127.0.0.1:8788 --port 8790 --provider bedrock --trace trace.jsonl

# Unified CI gates (KV-cache + quantization + statistical eval)
prefixbrace audit trace.jsonl --format sarif -o prefixbrace.sarif
quantbrace diff --baseline q8.jsonl --candidate q4.jsonl --format sarif -o quantbrace.sarif
sigdiff compare baseline_eval.jsonl candidate_eval.jsonl --format sarif -o sigdiff.sarif
```

| Project | Latest | Port / Mode | Role in the Stack |
| :--- | :---: | :---: | :--- |
| **[CallBrace](https://github.com/gorbenborgen-maker/callbrace)** | `v2.4.8` | `:8787` | OpenAI/Anthropic/Responses tool-call repair proxy, MCP schema diet & loop guard |
| **[converse-local](https://github.com/gorbenborgen-maker/converse-local)** | `v0.3.6` | `:8788` | Local AWS Bedrock Converse / ConverseStream emulator, guardrails & VCR cassettes |
| **[prefixbrace](https://github.com/gorbenborgen-maker/prefixbrace)** *(this repo)* | `v0.3.0` | `:8790 / CLI` | Runtime & CI prompt/KV-cache drift auditor (`PP001`–`PP012`, SARIF/JUnit) |
| **[ctxhud](https://github.com/gorbenborgen-maker/ctxhud)** | `v0.1.1` | `TUI / CLI` | Live terminal HUD, cache doctor, MCP bloat audit & HTML/SVG flamegraph |
| **[mcpbrace](https://github.com/gorbenborgen-maker/mcpbrace)** | `v1.0.0` | `stdio / CLI` | Zero-dependency sandbox, schema lockfile & policy firewall for local MCP servers |
| **[quantbrace](https://github.com/gorbenborgen-maker/quantbrace)** | `v1.0.0` | `CLI / CI` | Zero-dependency GGUF inspector & quantization-drift CI gate (JSON/tool/KL) |
| **[sigdiff](https://github.com/gorbenborgen-maker/sigdiff)** | `v1.0.0` | `CLI / CI` | Zero-dependency statistical CI regression gate (Wilson CI, McNemar, Bootstrap, SPRT) |

## License

Apache License 2.0 — see `LICENSE` and `NOTICE`.
