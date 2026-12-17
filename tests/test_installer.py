"""Tests for installer bash syntax, checksum manifest, and CLI compat flags."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_bash_scripts_valid_syntax() -> None:
    git_bash = Path(r"C:\Program Files\Git\bin\bash.exe")
    bash_cmd = str(git_bash) if git_bash.is_file() else (shutil.which("bash") or "/bin/bash")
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


def test_python_314_plus_supported(tmp_path: Path) -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    requires_python = pyproject["project"]["requires-python"]
    assert requires_python == ">=3.11"
    assert "<3.14" not in requires_python

    install_text = (ROOT / "install.sh").read_text(encoding="utf-8")
    assert "<3.14" not in install_text
    assert "-le 13" not in install_text
    assert "--ignore-requires-python" in install_text

    # Extract find_compatible_python from install.sh and test with stubbed python3 binaries
    func_lines: list[str] = []
    in_func = False
    for line in install_text.splitlines():
        if line.startswith("find_compatible_python()"):
            in_func = True
        if in_func:
            func_lines.append(line)
            if line == "}":
                break
    func_def = "\n".join(func_lines)
    assert func_def

    git_bash = Path(r"C:\Program Files\Git\bin\bash.exe")
    bash_cmd = str(git_bash) if git_bash.is_file() else (shutil.which("bash") or "/bin/bash")

    stub_314 = tmp_path / "bin314"
    stub_314.mkdir()
    py_314 = stub_314 / "python3"
    py_314.write_text("#!/usr/bin/env bash\necho '3.14'\n", encoding="utf-8")
    py_314.chmod(0o755)
    proc_314 = subprocess.run(
        [bash_cmd, "-c", f"{func_def}\nfind_compatible_python"],
        env={"PATH": f"{stub_314}:/usr/bin:/bin"},
        capture_output=True,
        text=True,
    )
    assert proc_314.returncode == 0, proc_314.stderr
    assert proc_314.stdout.strip() == "python3"

    stub_310 = tmp_path / "bin310"
    stub_310.mkdir()
    py_310 = stub_310 / "python3"
    py_310.write_text("#!/usr/bin/env bash\necho '3.10'\n", encoding="utf-8")
    py_310.chmod(0o755)
    proc_310 = subprocess.run(
        [bash_cmd, "-c", f"{func_def}\nfind_compatible_python"],
        env={"PATH": str(stub_310)},
        capture_output=True,
        text=True,
    )
    assert proc_310.returncode != 0
