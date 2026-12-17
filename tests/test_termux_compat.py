"""Tests simulating Termux (Android ARM64) without heavy/native optional dependencies."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.mock_openai_server import MockOpenAIServer, MockServerConfig

_BLOCKED_PACKAGES = (
    "orjson",
    "tiktoken",
    "numpy",
    "psutil",
    "msgspec",
    "PIL",
    "ffmpeg",
    "pyarrow",
    "datasets",
    "kaleido",
    "pyzmq",
    "uvloop",
    "nvidia_ml_py",
    "pynvml",
    "transformers",
    "scipy",
    "matplotlib",
    "seaborn",
    "pandas",
    "soundfile",
    "fastapi",
    "uvicorn",
    "textual",
    "dash",
    "plotly",
    "optuna",
)


@pytest.mark.asyncio
async def test_simulated_termux_arm64_without_native_deps(tmp_path: Path) -> None:
    """Block native/heavy deps via sys.meta_path and run full benchmark using AIPerf."""
    async with MockOpenAIServer(MockServerConfig(base_delay_s=0.005)) as srv:
        script = f"""
import importlib.abc
import json
import os
import sys
from pathlib import Path

BLOCKED = set({list(_BLOCKED_PACKAGES)!r})

class _Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        top = fullname.split(".", 1)[0]
        if top in BLOCKED:
            raise ImportError(f"Simulated Termux missing optional package: {{fullname}}")
        return None

sys.meta_path.insert(0, _Blocker())
os.environ["TERMUX_VERSION"] = "0.118.0"
os.environ["PREFIX"] = "/data/data/com.termux/files/usr"

import asyncio
from gateway_bench_ultra.compat.termux import install_compat_shims
from gateway_bench_ultra.discovery.capabilities import probe_capabilities
from gateway_bench_ultra.engine.aiperf_adapter import AIPerfEngine
from gateway_bench_ultra.profiles import ProfileConfig, ProfileName
from gateway_bench_ultra.runner.benchmark_runner import BenchmarkRunner

status = install_compat_shims()
assert "orjson->stdlib-json" in status.shims_active
assert "psutil->termux-stub" in status.shims_active
assert "msgspec->pure-python" in status.shims_active
assert "numpy->pure-python-rng" in status.shims_active
assert status.platform.is_termux is True

async def main():
    profile = ProfileConfig(
        name=ProfileName.QUICK,
        description="termux-sim",
        duration_s=10.0,
        request_limit=4,
        token_budget=None,
        initial_concurrency=2,
        min_concurrency=1,
        max_concurrency=4,
        input_tokens_range=(128, 256),
        output_tokens_range=(32, 64),
        workload_weights={{"aiperf_synthetic": 0.5, "coding": 0.5}},
    )
    async with AIPerfEngine({srv.base_url!r}, "sk-termux-test") as engine:
        caps = await probe_capabilities(engine, "gpt-ultra-reasoner")
        runner = BenchmarkRunner(
            engine=engine,
            model_id="gpt-ultra-reasoner",
            profile=profile,
            capabilities=caps,
            runs_dir=Path({str(tmp_path)!r}),
        )
        res = await runner.run(tick_interval_s=0.02)
        assert res.snapshot.successful_requests == 4
        assert res.snapshot.tokens_consumed > 0
        print(json.dumps({{
            "ok": True,
            "aiperf_version": status.aiperf_version,
            "shims": list(status.shims_active),
            "requests": res.snapshot.successful_requests,
            "tokens": res.snapshot.tokens_consumed,
        }}))

asyncio.run(main())
"""
        proc = await asyncio.to_thread(
            subprocess.run,
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        assert payload["ok"] is True
        assert payload["requests"] == 4
        assert payload["tokens"] > 0
