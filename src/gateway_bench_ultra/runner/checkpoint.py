"""Atomic state checkpointing, endurance resume, and sanitized report export."""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from gateway_bench_ultra.accounting.tokens import TokenLedger
from gateway_bench_ultra.security.redact import SecretScrubber, sanitize_url


def default_runs_dir() -> Path:
    env_dir = os.environ.get("GBU_RUNS_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".gateway-bench-ultra" / "runs"


@dataclass
class RunState:
    """Serializable benchmark checkpoint state (contains NO secrets)."""

    run_id: str
    endpoint_url: str
    model_id: str
    profile: str
    created_at: str
    updated_at: str
    elapsed_active_s: float
    total_requests: int
    successful_requests: int
    failed_requests: int
    rate_limit_errors: int
    current_concurrency: int
    best_concurrency: int
    seed: int
    completed: bool
    stop_reason: str | None = None
    ledger: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RunState":
        return cls(
            run_id=str(data["run_id"]),
            endpoint_url=str(data["endpoint_url"]),
            model_id=str(data["model_id"]),
            profile=str(data["profile"]),
            created_at=str(data.get("created_at", "")),
            updated_at=str(data.get("updated_at", "")),
            elapsed_active_s=float(data.get("elapsed_active_s", 0.0)),
            total_requests=int(data.get("total_requests", 0)),
            successful_requests=int(data.get("successful_requests", 0)),
            failed_requests=int(data.get("failed_requests", 0)),
            rate_limit_errors=int(data.get("rate_limit_errors", 0)),
            current_concurrency=int(data.get("current_concurrency", 2)),
            best_concurrency=int(data.get("best_concurrency", 2)),
            seed=int(data.get("seed", 42)),
            completed=bool(data.get("completed", False)),
            stop_reason=data.get("stop_reason"),
            ledger=dict(data.get("ledger", {})),
        )


def _atomic_write_json(path: Path, payload: Any, scrubber: SecretScrubber) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sanitized = scrubber.scrub_structure(payload)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(sanitized, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp_path, path)


def find_resumable_run(
    endpoint_url: str,
    model_id: str,
    profile: str,
    *,
    base_dir: Path | None = None,
) -> RunState | None:
    """Return the most recent incomplete RunState matching endpoint, model, and profile."""
    runs_dir = base_dir or default_runs_dir()
    if not runs_dir.is_dir():
        return None
    target_url = sanitize_url(endpoint_url).rstrip("/")
    candidates: list[RunState] = []
    for state_file in runs_dir.glob("*/state.json"):
        try:
            with open(state_file, encoding="utf-8") as f:
                data = json.load(f)
            state = RunState.from_dict(data)
            if (
                not state.completed
                and sanitize_url(state.endpoint_url).rstrip("/") == target_url
                and state.model_id == model_id
                and state.profile.upper() == profile.upper()
            ):
                candidates.append(state)
        except Exception:
            continue
    if not candidates:
        return None
    candidates.sort(key=lambda s: s.updated_at, reverse=True)
    return candidates[0]


class CheckpointManager:
    """Manages atomic state.json checkpoints and sanitized report.json exports."""

    def __init__(
        self,
        *,
        run_id: str | None = None,
        base_dir: Path | None = None,
        scrubber: SecretScrubber | None = None,
    ) -> None:
        self.run_id = run_id or f"run-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        self.base_dir = base_dir or default_runs_dir()
        self.run_dir = self.base_dir / self.run_id
        self.state_path = self.run_dir / "state.json"
        self.report_path = self.run_dir / "report.json"
        self.scrubber = scrubber or SecretScrubber()

    def save_state(self, state: RunState) -> Path:
        _atomic_write_json(self.state_path, state.to_dict(), self.scrubber)
        return self.state_path

    def load_state(self) -> RunState | None:
        if not self.state_path.is_file():
            return None
        with open(self.state_path, encoding="utf-8") as f:
            return RunState.from_dict(json.load(f))

    def save_report(self, report: dict[str, Any]) -> Path:
        _atomic_write_json(self.report_path, report, self.scrubber)
        return self.report_path

    @staticmethod
    def build_state(
        *,
        run_id: str,
        endpoint_url: str,
        model_id: str,
        profile: str,
        created_at: str,
        elapsed_active_s: float,
        total_requests: int,
        successful_requests: int,
        failed_requests: int,
        rate_limit_errors: int,
        current_concurrency: int,
        best_concurrency: int,
        seed: int,
        completed: bool,
        stop_reason: str | None,
        ledger: TokenLedger,
    ) -> RunState:
        now_iso = datetime.now(timezone.utc).isoformat()
        return RunState(
            run_id=run_id,
            endpoint_url=sanitize_url(endpoint_url),
            model_id=model_id,
            profile=profile,
            created_at=created_at or now_iso,
            updated_at=now_iso,
            elapsed_active_s=round(elapsed_active_s, 3),
            total_requests=total_requests,
            successful_requests=successful_requests,
            failed_requests=failed_requests,
            rate_limit_errors=rate_limit_errors,
            current_concurrency=current_concurrency,
            best_concurrency=best_concurrency,
            seed=seed,
            completed=completed,
            stop_reason=stop_reason,
            ledger=ledger.to_dict(),
        )
