# Contributing to prefixprobe

Thank you for contributing to `prefixprobe`!

## Development Setup

```bash
git clone https://github.com/gorbenborgen-maker/prefixprobe.git
cd prefixprobe
python3 -m pip install -e ".[dev]"
```

## Checks Before Opening a PR

```bash
ruff check src tests examples
pytest -W error -v
```

Keep these invariants intact:
- Maximum line length: **100 characters** across `src/`, `tests/`, and `examples/`.
- **Zero eager heavy imports** (`httpx`, `starlette`, `uvicorn`) in `prefixprobe`, `botocore_hook`, `audit`, or `demo`.
- Zero unredacted auth/API key headers written to JSONL traces.

## Adding a Provider

1. Add model pricing and cache thresholds to `src/prefixprobe/pricing.py` (ordered most-specific first).
2. Add auto-detection and request/usage normalization in `src/prefixprobe/parsers.py`.
3. Add the provider name to `provider_choices` in `src/prefixprobe/cli.py`.
4. Add unit tests covering detection, usage extraction, and drift classification.
5. Update `README.md` provider matrix if applicable.

## Adding a Lint/Drift Rule

1. Implement the rule in `src/prefixprobe/engine.py` using the next `PPxxx` ID.
2. Add concise metadata to `RULE_METADATA` in `src/prefixprobe/reporters.py`.
3. Add unit tests verifying trigger conditions, deduplication, and remediation text.
4. Document the rule in the `README.md` rules table.
