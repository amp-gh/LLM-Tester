"""Tests for installer bash syntax, checksum manifest, and CLI compat flags."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_bash_scripts_valid_syntax() -> None:
    git_bash = Path(r"C:\Program Files\Git\bin\bash.exe")
    bash_cmd = str(git_bash) if git_bash.is_file() else "bash"
    for script_name in ("install.sh", "scripts/sync_upstream.sh"):
        script_path = ROOT / script_name
        assert script_path.is_file()
        proc = subprocess.run(
            [bash_cmd, "-n", script_name],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"{script_name} failed bash -n: {proc.stderr}"


def test_checksum_manifest_matches_repo_files() -> None:
    manifest = ROOT / "checksums.sha256"
    assert manifest.is_file()
    entries = [
        line.strip()
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(entries) >= 15
    for line in entries:
        expected, rel = line.split(None, 1)
        target = ROOT / rel.lstrip("*").strip()
        assert target.is_file(), f"Missing checksummed file: {rel}"
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        assert actual == expected, f"Checksum mismatch for {rel}"


def test_cli_check_compat_runs() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "gateway_bench_ultra.cli.main", "--check-compat"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "NVIDIA AIPerf:" in proc.stdout
    assert "0.16.0" in proc.stdout
