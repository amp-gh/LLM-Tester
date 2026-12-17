"""Generate SHA-256 checksum manifest for Gateway Bench Ultra files."""

from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "checksums.sha256"

INCLUDE_PATTERNS = (
    "pyproject.toml",
    "LICENSE",
    "NOTICE",
    "ATTRIBUTIONS.md",
    "upstream/UPSTREAM_REF",
    "scripts/sync_upstream.sh",
    "src/gateway_bench_ultra/**/*.py",
)


def main() -> int:
    files: list[Path] = []
    for pattern in INCLUDE_PATTERNS:
        if "*" in pattern:
            files.extend(sorted(ROOT.glob(pattern)))
        else:
            p = ROOT / pattern
            if p.is_file():
                files.append(p)

    seen: set[Path] = set()
    lines: list[str] = []
    for path in sorted(files):
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        rel = path.relative_to(ROOT).as_posix()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {rel}")

    with open(OUTPUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {len(lines)} checksums to {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
