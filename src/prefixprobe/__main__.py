"""Allow running prefixprobe via `python -m prefixprobe`."""

from __future__ import annotations

import sys

from prefixprobe.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
