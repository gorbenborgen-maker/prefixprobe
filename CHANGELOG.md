# Changelog

All notable changes to `prefixbrace` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0]

- Renamed package, CLI, Docker image, and GitHub Action to **`prefixbrace`** to align with the Local-First AI Agent Stack (`callbrace`, `mcpbrace`, `prefixbrace`).

## [0.2.2] - 2027-01-01

Cross-project integration fix by **gorbenborgen-maker**.

### Fixed
- **Cassette model extraction (`parsers.py`)**: Extract `model_id` and `modelId` from `converse-local` JSONL and single-document VCR cassettes (`converse_cassettes.jsonl`) so `prefixbrace audit` reports the exact model (e.g. `bedrock/llama3.2:3b`) instead of `bedrock/unknown`.

## [0.2.1] - 2027-01-01

### Security & Hardening
- **Zero Gemini `?key=...` / query-string leaks**: disabled Uvicorn `access_log` by default, sanitized `502`/`504` error responses (no raw `str(exc)`), tightened `_GEMINI_MODEL_RE` / `_BEDROCK_MODEL_RE`, and stripped query/fragment/userinfo via `urlsplit(...).path` in `parsers.py` and `botocore_hook.py`.
- **Proxy URL, path & header hardening**: blocked `@` in `netloc`, CRLF, and backslashes in `validate_upstream_url`; validated raw ASGI path and decoded path against `//`, `\`, `%5c`, `%2f`, `..`, `%2e%2e` plus `(scheme, netloc)` verification; expanded `scrub_headers`; stripped `x-prefixbrace-session` and dynamic RFC 9110 `Connection:` hop-by-hop headers.
- **Management auth, safe redaction & `0o600` trace files**: added `--admin-token` (`PREFIXBRACE_ADMIN_TOKEN`) Bearer auth for `/_prefixbrace/report` and `/reset`, `--redact-bodies` metadata/hash-only tracing, inline secret redaction in `engine._truncate`, and `0o600` + `O_NOFOLLOW` trace file opens.
- **Fail-open inference & DoS bounds**: isolated trace I/O lock from state lock, added `asyncio.Lock` for lazy HTTP client init, fail-open `_record_turn` / `_finalize_turn`, `max_depth=16` on usage merges, `PrefixAuditor` memory caps (`max_buckets=1024`, `max_turns=10000`, `max_findings=5000`), streaming `load_trace_file(max_bytes=100 MiB)`, and EventStream/SSE overflow tail correctness.
- **CI/CD & container hardening**: added `persist-credentials: false`, empty top-level permissions, isolated `build`/`publish` PyPI jobs with tag check, GHCR `:latest` prerelease gate, pinned `action.yml` default `0.2.1` with PEP 440 & option-injection validation, fixed UID `10001` nologin user in `Dockerfile`, expanded `.dockerignore`, and added `.github/dependabot.yml` + `ISSUE_TEMPLATE/config.yml`.

### Fixed
- Guarded `json.dumps(..., sort_keys=True)` against mixed `int`/`str` keys, handled `NaN == NaN` and `RecursionError` in `_find_first_json_diff`, and extended `_GPT_62_PLUS_RE` to `gpt-10+`.
- Suppressed false `PP009` misses when vLLM/SGLang lacks `prompt_tokens_details` telemetry (`PP012`).
- Counted OpenAI direct message `prompt_cache_breakpoint` tokens before appending checkpoint, summed `ttl_30m_tokens`/`ttl_12h_tokens` into `cache_write_tokens` when omitted, and added `math.isfinite` guards + 12h rewrite pricing in `pricing.py`.
- Enforced strict RFC 8259 JSON (`allow_nan=False` after `NaN`/`Inf` sanitization) in `format_json` and `format_sarif`, canonical `RULE_METADATA` names in SARIF, `file:///C:/...` Windows URIs, `<`/`>` escaping in Markdown, `--port` validation, and `[tool.setuptools.package-data]` for `py.typed`.

## [0.2.0] - 2027-01-01

### Added
- **Google Gemini API (`gemini`)** support: auto-detection, `systemInstruction` / `system_instruction`, `tools`, `contents`, `usageMetadata` / `usage_metadata` / `interaction.usage.total_cached_tokens`, Gemini 4 / 3 / 2.5 / 2 pricing specs, and mid-session `generationConfig` / `thinkingConfig` drift detection (`PP005`).
- **OpenAI GPT-5.6+ & Responses API (`/v1/responses`)** support: `input`, `instructions`, `prompt_cache_options`, `prompt_cache_key`, `usage.cache_write_tokens`, `ttl_30m_tokens`/`ttl_12h_tokens`, `prompt_cache_breakpoint` barrier preservation, and GPT-6.2+ top-level `instructions` uncached-position warning (`PP010`).
- **`PP011` (`MIXED_TTL_ORDERING` / `INVALID_CACHE_TTL`)**: detects `5m` checkpoints preceding `1h` checkpoints on Anthropic/Bedrock and explicit unsupported TTL values on 5m-only Amazon Nova models.
- **`PP012` (`CACHE_TELEMETRY_MISSING`)**: low-severity hint for vLLM (`--enable-prompt-tokens-details`) and SGLang (`--enable-cache-report`) multi-turn traces missing `prompt_tokens_details`.
- **`llamacpp` & Ollama native cache fields**: `timings.cache_n` / `timings.prompt_n` for llama.cpp and `prompt_eval_cached_count` for Ollama.
- PEP 561 `src/prefixbrace/py.typed` marker.
- Composite GitHub Action (`action.yml`) with safe `env:` input handling.
- Reproducible trace fixtures under `fixtures/` and Charmbracelet VHS `demo.tape`.
- Community & trust files: `CHANGELOG.md`, `SECURITY.md`, `CONTRIBUTING.md`, and issue templates.

### Changed
- Updated Bedrock & Anthropic 2026–2027 model thresholds (Claude 5/5.5 min 512 / 0.05x read, Opus 4.8 / Sonnet 4.6 / Sonnet 5 min 1024, Opus 4.7 min 2048 Anthropic / 4096 Bedrock, Opus 4.5/4.6 & Haiku 4.5 min 4096, Nova 5m-only).
- Guarded `proxy.py --inject-include-usage` so `stream_options` is never injected on `/v1/responses` or Gemini endpoints.
- Upgraded `.github/workflows/docker.yml` to multi-arch (`linux/amd64,linux/arm64`) with provenance, SBOM, GHA cache, and OCI annotations.
- Upgraded `.github/workflows/publish.yml` with `actions/attest@v4` build provenance attestations.
- Added OCI `LABEL`s to `Dockerfile`.

## [0.1.2] - 2026-12-01

### Fixed
- Kept `botocore_hook`, `audit`, and `demo` free of eager `httpx`/`starlette`/`uvicorn` imports.
- Added overflow tail extraction for AWS Bedrock binary EventStream `metadata.usage`.
- Tightened header redaction and bounded streaming capture buffers in the HTTP proxy.

## [0.1.1] - 2026-11-01

### Fixed
- Fixed Bedrock inclusive token accounting for `cacheReadInputTokens` and `cacheWriteInputTokens`.
- Added `ttl: "1h"` awareness in `PP009` TTL expiration hints.
- Hardened SARIF URI normalization, XML illegal-character stripping in JUnit, and Markdown table escaping.

## [0.1.0] - 2026-10-01

### Added
- Initial public release with `audit`, `proxy`, and `demo` CLI commands.
- Zero-proxy `botocore` hook for AWS Bedrock `Converse` and `ConverseStream`.
- Rules `PP001`–`PP010` and formatters for terminal text, JSON, Markdown, JUnit XML, and SARIF v2.1.0.

[0.2.2]: https://github.com/gorbenborgen-maker/prefixbrace/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/gorbenborgen-maker/prefixbrace/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/gorbenborgen-maker/prefixbrace/compare/v0.1.2...v0.2.0
[0.1.2]: https://github.com/gorbenborgen-maker/prefixbrace/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/gorbenborgen-maker/prefixbrace/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/gorbenborgen-maker/prefixbrace/releases/tag/v0.1.0
