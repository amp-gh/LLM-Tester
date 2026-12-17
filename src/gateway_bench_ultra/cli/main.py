"""Interactive CLI wizard and command-line entrypoint for Gateway Bench Ultra."""

from __future__ import annotations

import argparse
import asyncio
import getpass
import os
import signal
import sys
from typing import Any

from gateway_bench_ultra import __version__
from gateway_bench_ultra.compat.termux import install_compat_shims
from gateway_bench_ultra.discovery.capabilities import ModelCapabilities, probe_capabilities
from gateway_bench_ultra.discovery.models import list_models, probe_models
from gateway_bench_ultra.engine.aiperf_adapter import AIPerfEngine, normalize_base_url
from gateway_bench_ultra.profiles import (
    MAX_TOKEN_BUDGET,
    MIN_TOKEN_BUDGET,
    PROFILES,
    ProfileConfig,
    ProfileName,
    get_profile,
    validate_token_budget,
)
from gateway_bench_ultra.runner.benchmark_runner import BenchmarkRunner
from gateway_bench_ultra.runner.checkpoint import find_resumable_run
from gateway_bench_ultra.security.redact import sanitize_url
from gateway_bench_ultra.ui.selector import SelectorOption, select_option
from gateway_bench_ultra.ui.tui import KeyReader, TerminalTUI, format_hms


def _prompt_endpoint(default_url: str | None = None) -> str:
    env_url = default_url or os.environ.get("GBU_ENDPOINT") or os.environ.get("OPENAI_BASE_URL") or ""
    while True:
        prompt = f"API Endpoint [{env_url}]: " if env_url else "API Endpoint (e.g. https://api.openai.com/v1): "
        raw = input(prompt).strip()
        chosen = raw or env_url
        if not chosen:
            print("Endpoint cannot be empty.")
            continue
        try:
            return normalize_base_url(chosen)
        except ValueError as exc:
            print(f"Invalid URL: {exc}")


def _prompt_api_key() -> str:
    env_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("GBU_API_KEY") or ""
    if env_key:
        ans = input("API Key (Enter to use OPENAI_API_KEY from env, or type new): ")
        if ans.strip():
            return ans.strip()
        return env_key
    while True:
        try:
            key = getpass.getpass("API Key (hidden, Enter if none required): ").strip()
        except Exception:
            key = input("API Key (Enter if none required): ").strip()
        return key


def _select_models_to_probe(all_models: list[str]) -> list[str]:
    if len(all_models) <= 15:
        return all_models
    print(f"\nFound {len(all_models)} models. Press Enter to probe first 15, 'all' for all, or enter comma-separated filter/indices:")
    for idx, mid in enumerate(all_models[:30], start=1):
        print(f"  {idx:2d}. {mid}")
    if len(all_models) > 30:
        print(f"  ... ({len(all_models) - 30} more)")
    choice = input("Models to probe [first 15]: ").strip()
    if not choice:
        return all_models[:15]
    if choice.lower() == "all":
        return all_models
    if all(part.strip().isdigit() for part in choice.split(",")):
        picked: list[str] = []
        for part in choice.split(","):
            i = int(part.strip()) - 1
            if 0 <= i < len(all_models):
                picked.append(all_models[i])
        return picked or all_models[:15]
    terms = [t.strip().lower() for t in choice.split(",") if t.strip()]
    matched = [m for m in all_models if any(t in m.lower() for t in terms)]
    return matched or all_models[:15]


def _prompt_optional_int(prompt_text: str, default: int | None, *, min_val: int | None = None, max_val: int | None = None) -> int | None:
    suffix = f"[{default:,}]" if default is not None else "[unlimited]"
    while True:
        raw = input(f"{prompt_text} {suffix}: ").strip().replace(",", "").replace("_", "")
        if not raw:
            return default
        if raw.lower() in ("none", "unlimited", "0") and min_val is None:
            return None
        try:
            val = int(raw)
        except ValueError:
            print("Enter an integer value.")
            continue
        if min_val is not None and val < min_val:
            print(f"Value must be >= {min_val:,}.")
            continue
        if max_val is not None and val > max_val:
            print(f"Value must be <= {max_val:,}.")
            continue
        return val


def _prompt_optional_float(prompt_text: str, default: float | None) -> float | None:
    suffix = f"[{int(default)}]" if default is not None else "[unlimited]"
    while True:
        raw = input(f"{prompt_text} {suffix}: ").strip()
        if not raw:
            return default
        if raw.lower() in ("none", "unlimited", "0"):
            return None
        try:
            val = float(raw)
            if val <= 0:
                print("Value must be > 0.")
                continue
            return val
        except ValueError:
            print("Enter a numeric value.")


def _configure_limits(profile: ProfileConfig) -> tuple[int | None, float | None, int | None, float | None, float | None, int | None]:
    token_budget = profile.token_budget
    duration_s = profile.duration_s
    request_limit = profile.request_limit
    max_rpm: float | None = None
    max_tpm: float | None = None
    max_conc: int | None = None

    print(
        f"\nProfile {profile.name.value}: "
        f"budget={f'{token_budget:,}' if token_budget else 'unlimited'}, "
        f"duration={format_hms(duration_s) if duration_s else 'unlimited'}"
    )
    customize = input("Customize budget or RPM/TPM/concurrency limits? [y/N]: ").strip().lower()
    if customize in ("y", "yes"):
        token_budget = _prompt_optional_int(
            "Token budget (1,000,000 - 1,000,000,000)",
            token_budget,
            min_val=MIN_TOKEN_BUDGET,
            max_val=MAX_TOKEN_BUDGET,
        )
        duration_s = _prompt_optional_float("Time limit in seconds", duration_s)
        request_limit = _prompt_optional_int("Request count limit", request_limit, min_val=1)
        max_rpm = _prompt_optional_float("Max RPM limit", None)
        max_tpm = _prompt_optional_float("Max TPM limit", None)
        max_conc = _prompt_optional_int("Max concurrency cap", profile.max_concurrency, min_val=1, max_val=512)

    return token_budget, duration_s, request_limit, max_rpm, max_tpm, max_conc


async def _run_benchmark_session(
    *,
    engine: AIPerfEngine,
    model_id: str,
    profile: ProfileConfig,
    caps: ModelCapabilities,
    token_budget: int | None,
    duration_limit_s: float | None,
    request_limit: int | None,
    max_rpm: float | None,
    max_tpm: float | None,
    max_concurrency: int | None,
    resume_state: Any = None,
) -> None:
    runner = BenchmarkRunner(
        engine=engine,
        model_id=model_id,
        profile=profile,
        capabilities=caps,
        token_budget=token_budget,
        duration_limit_s=duration_limit_s,
        request_limit=request_limit,
        max_rpm=max_rpm,
        max_tpm=max_tpm,
        max_concurrency=max_concurrency,
        resume_state=resume_state,
    )

    loop = asyncio.get_running_loop()
    prev_handlers: dict[int, Any] = {}
    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is None:
            continue
        try:
            prev_handlers[sig] = signal.getsignal(sig)
            loop.add_signal_handler(sig, runner.request_stop, f"signal_{sig_name.lower()}")
        except (NotImplementedError, ValueError, RuntimeError):
            # Windows ProactorEventLoop does not support add_signal_handler; use signal.signal
            try:
                signal.signal(sig, lambda *_: runner.request_stop(f"signal_{sig_name.lower()}"))
            except Exception:
                pass

    tui = TerminalTUI()
    try:
        with KeyReader() as keys:
            def _on_tick(snap, r: BenchmarkRunner) -> None:
                cmd = keys.poll_command()
                if cmd == "P":
                    r.pause()
                elif cmd == "R":
                    r.resume()
                elif cmd == "Q":
                    r.request_stop("user_stopped")
                tui.render(
                    model_id=model_id,
                    profile_name=profile.name.value,
                    snap=snap,
                    paused=r.is_paused,
                    force=r.stop_requested,
                )

            result = await runner.run(on_tick=_on_tick)
    finally:
        for sig, handler in prev_handlers.items():
            try:
                loop.remove_signal_handler(sig)
            except Exception:
                pass
            try:
                if handler is not None:
                    signal.signal(sig, handler)
            except Exception:
                pass

    s = result.snapshot
    print(f"\nCompleted ({result.stop_reason}).")
    print(
        f"Tokens: total={s.tokens_consumed:,}"
        f"{' (approx)' if s.has_approximate_tokens else ''} "
        f"(input={s.input_tokens:,}, output={s.output_tokens:,}, "
        f"cached={s.cached_tokens:,}, reasoning={s.reasoning_tokens:,})"
    )
    print(
        f"Latency P50/P95/P99: "
        f"TTFT={s.ttft_p50_s or 0:.2f}s/{s.ttft_p95_s or 0:.2f}s/{s.ttft_p99_s or 0:.2f}s | "
        f"Best concurrency={s.best_concurrency}"
    )
    print(f"Sanitized report saved (API key NOT saved): {result.report_path}")


async def _interactive_flow() -> int:
    print("GATEWAY BENCH ULTRA (powered by NVIDIA AIPerf)")
    endpoint_url = _prompt_endpoint()
    api_key = _prompt_api_key()

    async with AIPerfEngine(endpoint_url, api_key) as engine:
        print(f"\nFetching models from {sanitize_url(endpoint_url)}...")
        try:
            models = await list_models(engine)
        except Exception as exc:
            print(f"Failed to list models: {engine.scrubber.scrub_text(str(exc))}")
            return 1

        if not models:
            print("No models returned by /models.")
            return 1

        to_probe = _select_models_to_probe(models)
        print(f"Probing {len(to_probe)} model(s)...")
        summary = await probe_models(engine, to_probe)

        print("\nWorking models:")
        if summary.working:
            for m in summary.working:
                print(f"  ✓ {m.model_id} ({m.latency_ms:.0f} ms)")
        else:
            print("  (none)")

        if summary.unavailable:
            print("\nUnavailable models:")
            for m in summary.unavailable:
                print(f"  ✗ {m.model_id} ({m.error_summary})")

        if not summary.working:
            print("\nNo working models found.")
            return 1

        model_options = [
            SelectorOption(
                value=m.model_id,
                label=m.model_id,
                detail=f"{m.latency_ms:.0f} ms",
            )
            for m in summary.working
        ]
        chosen_model_opt = select_option("\nSelect model to benchmark:", model_options)
        selected_model = chosen_model_opt.value

        print(f"Inspecting capabilities for {selected_model}...")
        caps = await probe_capabilities(engine, selected_model)
        print(
            f"Capabilities: stream={caps.supports_streaming}, "
            f"usage={caps.reports_usage}, "
            f"reasoning={caps.reasoning_effort_status} "
            f"(max={caps.max_reasoning_effort or 'none'})"
        )
        print(f"  Note: {caps.reasoning_verification_note}")

        profile_options = [
            SelectorOption(
                value=p.name.value,
                label=p.name.value,
                detail=p.description,
            )
            for p in PROFILES.values()
        ]
        chosen_profile_opt = select_option("\nSelect load profile:", profile_options, default_index=1)
        profile = get_profile(chosen_profile_opt.value)

        token_budget, duration_s, req_limit, max_rpm, max_tpm, max_conc = _configure_limits(profile)

        if profile.requires_confirmation:
            hours = (duration_s or 0) / 3600.0
            budget_label = f"{token_budget:,}" if token_budget is not None else "unlimited"
            confirm = input(
                f"\nConfirm ENDURANCE run: budget={budget_label} tokens, "
                f"max duration={hours:.1f}h? [y/N]: "
            ).strip().lower()
            if confirm not in ("y", "yes"):
                print("Cancelled.")
                return 0

        resume_state = None
        if profile.enable_checkpointing:
            existing = find_resumable_run(endpoint_url, selected_model, profile.name.value)
            if existing is not None:
                ans = input(
                    f"\nFound interrupted {profile.name.value} run {existing.run_id} "
                    f"({existing.ledger.get('total_tokens', 0):,} tokens). Resume? [Y/n]: "
                ).strip().lower()
                if ans in ("", "y", "yes"):
                    resume_state = existing

        await _run_benchmark_session(
            engine=engine,
            model_id=selected_model,
            profile=profile,
            caps=caps,
            token_budget=token_budget,
            duration_limit_s=duration_s,
            request_limit=req_limit,
            max_rpm=max_rpm,
            max_tpm=max_tpm,
            max_concurrency=max_conc,
            resume_state=resume_state,
        )
    return 0


async def _non_interactive_flow(args: argparse.Namespace) -> int:
    endpoint_url = normalize_base_url(args.endpoint)
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY") or ""
    profile = get_profile(args.profile)
    token_budget = validate_token_budget(args.token_budget) if args.token_budget else profile.token_budget

    async with AIPerfEngine(endpoint_url, api_key) as engine:
        models = await list_models(engine)
        model_id = args.model or (models[0] if models else "")
        if not model_id:
            print("No model available.", file=sys.stderr)
            return 1
        caps = await probe_capabilities(engine, model_id)
        await _run_benchmark_session(
            engine=engine,
            model_id=model_id,
            profile=profile,
            caps=caps,
            token_budget=token_budget,
            duration_limit_s=args.duration if args.duration is not None else profile.duration_s,
            request_limit=args.requests if args.requests is not None else profile.request_limit,
            max_rpm=args.max_rpm,
            max_tpm=args.max_tpm,
            max_concurrency=args.max_concurrency,
        )
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gateway-bench-ultra",
        description="Interactive OpenAI-compatible LLM gateway benchmark powered by NVIDIA AIPerf",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--check-compat",
        action="store_true",
        help="Print NVIDIA AIPerf & Termux/platform compatibility status and exit",
    )
    parser.add_argument("--non-interactive", action="store_true", help="Run without prompts (for CI/tests)")
    parser.add_argument("--endpoint", default="", help="OpenAI-compatible base URL (non-interactive)")
    parser.add_argument("--api-key", default="", help="API key (prefer interactive prompt or OPENAI_API_KEY)")
    parser.add_argument("--model", default="", help="Target model ID (non-interactive)")
    parser.add_argument("--profile", default="QUICK", help="Load profile: QUICK, BALANCED, ULTRA, ENDURANCE")
    parser.add_argument("--token-budget", type=int, default=None, help="Token budget (1M..1B)")
    parser.add_argument("--duration", type=float, default=None, help="Duration limit in seconds")
    parser.add_argument("--requests", type=int, default=None, help="Request count limit")
    parser.add_argument("--max-rpm", type=float, default=None, help="Max requests per minute")
    parser.add_argument("--max-tpm", type=float, default=None, help="Max tokens per minute")
    parser.add_argument("--max-concurrency", type=int, default=None, help="Max concurrency cap")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.check_compat:
        status = install_compat_shims()
        plat = status.platform
        print(f"Gateway Bench Ultra: {__version__}")
        print(f"NVIDIA AIPerf:       {status.aiperf_version}")
        if plat is not None:
            print(
                f"Platform:            {plat.os_name}/{plat.arch} "
                f"(termux={plat.is_termux}, android_arm64={plat.is_android_arm64}, wsl={plat.is_wsl})"
            )
            print(f"Python:              {plat.python_version} (ulimit_nofile={plat.ulimit_nofile})")
        print(
            f"Accelerators:        orjson={status.has_orjson}, tiktoken={status.has_tiktoken}, "
            f"numpy={status.has_numpy}, psutil={status.has_psutil}, msgspec={status.has_msgspec}, uvloop={status.has_uvloop}"
        )
        print(f"Active shims:        {', '.join(status.shims_active) if status.shims_active else 'none'}")
        return 0

    try:
        if args.non_interactive:
            if not args.endpoint:
                parser.error("--endpoint is required with --non-interactive")
            return asyncio.run(_non_interactive_flow(args))
        return asyncio.run(_interactive_flow())
    except KeyboardInterrupt:
        print("\nStopped by user.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
