"""All 7 workload generators built on NVIDIA AIPerf Turn & PromptGenerator models.

Generates unique, bounded, token-measurable prompts across:
1. aiperf_synthetic (NVIDIA AIPerf PromptGenerator + bundled Shakespeare corpus)
2. unique_long_context (high-entropy unique telemetry/trace/log documents)
3. complex_math (solvable parameterized congruences, recurrences, matrices)
4. coding (realistic async/systems tasks referencing AIPerf coding_content patterns)
5. large_doc_analysis (multi-section RFC/spec cross-consistency audits)
6. multi_turn (stateful 3-5 turn dialogues building on assistant replies)
7. reasoning_intensive (constraint satisfaction & scheduling puzzles)
"""

from __future__ import annotations

import hashlib
import random
import threading
from dataclasses import dataclass, field
from typing import Any

from gateway_bench_ultra.compat.termux import create_tokenizer, install_compat_shims

install_compat_shims()

from aiperf.common import random_generator as aiperf_rng  # noqa: E402
from aiperf.common.enums import PromptCorpus  # noqa: E402
from aiperf.common.exceptions import InvalidStateError  # noqa: E402
from aiperf.common.models import Turn  # noqa: E402
from aiperf.config.dataset.content import PrefixPromptConfig, PromptConfig  # noqa: E402
from aiperf.dataset.generator import coding_content  # noqa: E402
from aiperf.dataset.generator.prompt import PromptGenerator  # noqa: E402

ALL_WORKLOAD_TYPES = (
    "aiperf_synthetic",
    "unique_long_context",
    "complex_math",
    "coding",
    "large_doc_analysis",
    "multi_turn",
    "reasoning_intensive",
)

_AIPERF_RNG_LOCK = threading.Lock()


@dataclass
class WorkloadSample:
    """A generated workload request or multi-turn session template."""

    workload_type: str
    messages: list[dict[str, Any]]
    turns: list[Turn]
    target_input_tokens: int
    target_output_tokens: int
    estimated_input_tokens: int
    multi_turn_followups: list[str] = field(default_factory=list)


class WorkloadMixer:
    """Thread-safe/async-safe generator producing unique AIPerf Turn payloads."""

    def __init__(
        self,
        *,
        seed: int = 42,
        weights: dict[str, float] | None = None,
        input_tokens_range: tuple[int, int] = (512, 2048),
        output_tokens_range: tuple[int, int] = (256, 768),
    ) -> None:
        self.seed = seed
        self._rng = random.Random(seed)
        self.weights = dict(weights or {w: 1.0 for w in ALL_WORKLOAD_TYPES})
        self.input_tokens_range = input_tokens_range
        self.output_tokens_range = output_tokens_range
        self._seq = 0

        self.tokenizer, self.tokenizer_is_approximate = create_tokenizer()
        raw_tok = getattr(self.tokenizer, "_inner", self.tokenizer)

        with _AIPERF_RNG_LOCK:
            try:
                aiperf_rng.init(seed)
            except InvalidStateError:
                pass
            self._prompt_gen = PromptGenerator(
                prompts=PromptConfig(corpus=PromptCorpus.SONNET),
                prefix_prompts=PrefixPromptConfig(),
                tokenizer=raw_tok,
                corpus=PromptCorpus.SONNET,
            )

    def set_context_bounds(self, min_tokens: int, max_tokens: int) -> None:
        """Adjust target input context bounds (e.g. step down on gateway 400 errors)."""
        lo = max(64, int(min_tokens))
        hi = max(lo, int(max_tokens))
        self.input_tokens_range = (lo, hi)

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text))

    def _pick_type(self) -> str:
        types = [t for t in self.weights if self.weights[t] > 0]
        if not types:
            return "aiperf_synthetic"
        w = [self.weights[t] for t in types]
        return self._rng.choices(types, weights=w, k=1)[0]

    def _pick_target_lengths(self) -> tuple[int, int]:
        in_lo, in_hi = self.input_tokens_range
        out_lo, out_hi = self.output_tokens_range
        return self._rng.randint(in_lo, in_hi), self._rng.randint(out_lo, out_hi)

    def _pad_to_tokens(self, header: str, body_builder, footer: str, target_tokens: int) -> str:
        """Append unique structured blocks until the prompt reaches target_tokens."""
        chunks: list[str] = [header]
        current_tokens = self.count_tokens(header + "\n" + footer)
        block_idx = 0
        # Fast estimate ~120 tokens per block, then refine
        while current_tokens < target_tokens - 32 and block_idx < 2500:
            block = body_builder(block_idx)
            chunks.append(block)
            current_tokens += self.count_tokens(block)
            block_idx += 1
        chunks.append(footer)
        text = "\n".join(chunks)
        # Trim slightly if significantly oversized
        encoded = self.tokenizer.encode(text)
        if len(encoded) > target_tokens + 64 and target_tokens > 128:
            footer_toks = self.tokenizer.encode("\n" + footer)
            keep = max(32, target_tokens - len(footer_toks))
            body_text = self.tokenizer.decode(encoded[:keep])
            return body_text + "\n" + footer
        return text

    def generate(self, workload_type: str | None = None) -> WorkloadSample:
        """Generate a unique WorkloadSample with AIPerf Turn objects."""
        self._seq += 1
        seq_id = self._seq
        wtype = workload_type or self._pick_type()
        target_in, target_out = self._pick_target_lengths()
        uid = hashlib.blake2b(f"{self.seed}:{seq_id}:{wtype}".encode(), digest_size=6).hexdigest()

        if wtype == "aiperf_synthetic":
            prompt_text, followups = self._gen_aiperf_synthetic(uid, target_in, target_out)
        elif wtype == "unique_long_context":
            prompt_text, followups = self._gen_unique_long_context(uid, seq_id, target_in)
        elif wtype == "complex_math":
            prompt_text, followups = self._gen_complex_math(uid, seq_id, target_in)
        elif wtype == "coding":
            prompt_text, followups = self._gen_coding(uid, seq_id, target_in)
        elif wtype == "large_doc_analysis":
            prompt_text, followups = self._gen_large_doc(uid, seq_id, target_in)
        elif wtype == "multi_turn":
            prompt_text, followups = self._gen_multi_turn(uid, seq_id, target_in)
        elif wtype == "reasoning_intensive":
            prompt_text, followups = self._gen_reasoning_intensive(uid, seq_id, target_in)
        else:
            prompt_text, followups = self._gen_aiperf_synthetic(uid, target_in, target_out)

        messages = [{"role": "user", "content": prompt_text}]
        turn = Turn(role="user", raw_messages=messages, max_tokens=target_out)
        est_in = self.count_tokens(prompt_text)

        return WorkloadSample(
            workload_type=wtype,
            messages=messages,
            turns=[turn],
            target_input_tokens=target_in,
            target_output_tokens=target_out,
            estimated_input_tokens=est_in,
            multi_turn_followups=followups,
        )

    def _gen_aiperf_synthetic(
        self, uid: str, target_in: int, target_out: int
    ) -> tuple[str, list[str]]:
        prefix = f"[request:{uid}] Summarize key motifs from the following passage in <= {target_out} tokens:\n"
        prefix_tok = self.count_tokens(prefix)
        body_target = max(32, target_in - prefix_tok)
        with _AIPERF_RNG_LOCK:
            synthetic = self._prompt_gen.generate_prompt(body_target)
        return prefix + synthetic, []

    def _gen_unique_long_context(
        self, uid: str, seq_id: int, target_in: int
    ) -> tuple[str, list[str]]:
        services = ("auth-gw", "kv-router", "prefill-worker", "decode-pool", "billing-ledger")
        anomaly_idx = self._rng.randint(3, 18)
        anomaly_code = f"ERR-{seq_id % 97 + 500}"
        header = (
            f"Incident Telemetry Dump {uid} (cluster=prod-ap-east-{seq_id % 7}). "
            "Each line below is an independent service span. Identify the anomalous span ID, "
            "its root-cause error code, and the downstream latency impact in a concise structured summary.\n"
        )

        def _row(idx: int) -> str:
            svc = services[(idx + seq_id) % len(services)]
            lat = 14 + ((idx * 17 + seq_id) % 85)
            status = 200
            err = "OK"
            if idx == anomaly_idx:
                lat = 4820 + (seq_id % 900)
                status = 504
                err = anomaly_code
            span_id = hashlib.sha1(f"{uid}:{idx}".encode()).hexdigest()[:12]
            return (
                f"ts=2026-12-17T10:{idx % 60:02d}:{(seq_id + idx) % 60:02d}Z "
                f"span={span_id} svc={svc} shard={idx % 16} status={status} "
                f"ttft_ms={lat} tokens_in={128 + (idx * 13) % 512} note={err}"
            )

        footer = (
            f"\nTask [{uid}]: Report the exact span ID with status != 200, "
            "compute total anomalous latency overhead, and recommend one mitigation."
        )
        return self._pad_to_tokens(header, _row, footer, target_in), []

    def _gen_complex_math(
        self, uid: str, seq_id: int, target_in: int
    ) -> tuple[str, list[str]]:
        # Parameterized solvable CRT + recurrence + 2x2 matrix power (always bounded & solvable)
        m1, m2, m3 = 7, 11, 13
        r1 = (seq_id * 3 + 2) % m1
        r2 = (seq_id * 5 + 4) % m2
        r3 = (seq_id * 7 + 1) % m3
        a11 = 1 + (seq_id % 4)
        a12 = 2 + (seq_id % 3)
        a21 = 1 + ((seq_id + 1) % 3)
        a22 = 2 + ((seq_id + 2) % 4)
        power = 4 + (seq_id % 5)
        c1, c2 = 2 + (seq_id % 3), 1 + (seq_id % 4)

        core = (
            f"Mathematical Evaluation Set [{uid}]:\n"
            f"1. Solve the system of linear congruences for the smallest positive integer x:\n"
            f"   x ≡ {r1} (mod {m1}), x ≡ {r2} (mod {m2}), x ≡ {r3} (mod {m3}).\n"
            f"2. Let M = [[{a11}, {a12}], [{a21}, {a22}]]. Compute M^{power} mod 1009 and its trace.\n"
            f"3. Given sequence a_0 = 1, a_1 = 3, a_n = {c1}*a_{{n-1}} + {c2}*a_{{n-2}} mod 10007, "
            f"compute a_12 explicitly.\n"
            "Show intermediate steps cleanly and verify each result."
        )
        if target_in <= self.count_tokens(core) + 64:
            return core, []

        def _extra_lemma(idx: int) -> str:
            p = 17 + (idx % 10) * 2
            k = (seq_id + idx * 7) % 100 + 5
            return (
                f"Auxiliary Check {idx + 1} [{uid}]: Verify Fermat witness residue "
                f"{k}^{p - 1} mod {p} and record modular inverse of {k % (p - 1) + 1} mod {p}."
            )

        footer = f"\nProvide final boxed answers for parts 1-3 of set [{uid}] concisely."
        return self._pad_to_tokens(core, _extra_lemma, footer, target_in), []

    def _gen_coding(
        self, uid: str, seq_id: int, target_in: int
    ) -> tuple[str, list[str]]:
        mod_name = coding_content._MODULES[seq_id % len(coding_content._MODULES)]
        cls_name = coding_content._CLASSES[seq_id % len(coding_content._CLASSES)]
        tasks = (
            f"Implement a thread-safe bounded async token bucket in Python for module `{mod_name}.{cls_name}` "
            "supporting dynamic RPM/TPM refills, cancellation safety, and zero busy-waiting.",
            f"Refactor `{mod_name}.{cls_name}` to parse incremental Server-Sent Events (SSE) chunks "
            "without quadratic string concatenation when multi-byte UTF-8 spans chunk boundaries.",
            f"Write an async circuit breaker and jittered backoff wrapper for `{mod_name}.{cls_name}` "
            "that honors HTTP Retry-After headers and never amplifies 429 rate-limit bursts.",
        )
        header = (
            f"Software Engineering Task [{uid}]:\n"
            f"{tasks[seq_id % len(tasks)]}\n\n"
            "Reference implementation context to audit and extend:\n```python\n"
        )

        def _code_block(idx: int) -> str:
            m = coding_content._MODULES[(seq_id + idx) % len(coding_content._MODULES)]
            c = coding_content._CLASSES[(seq_id + idx) % len(coding_content._CLASSES)]
            return (
                f"class {c}_{idx}:\n"
                f"    \"\"\"Component {m} stage {idx} ({uid}).\"\"\"\n"
                f"    def __init__(self, limit: int = {16 + (idx % 64)}) -> None:\n"
                f"        self.limit = limit\n"
                f"        self.inflight = 0\n"
                f"    async def acquire(self, weight: int = {1 + idx % 5}) -> bool:\n"
                f"        if self.inflight + weight > self.limit:\n"
                f"            return False\n"
                f"        self.inflight += weight\n"
                f"        return True\n"
            )

        footer = (
            "```\nDeliver: (1) bug/race analysis in the reference snippet, "
            "(2) complete fixed Python code, and (3) edge-case unit tests."
        )
        return self._pad_to_tokens(header, _code_block, footer, target_in), []

    def _gen_large_doc(
        self, uid: str, seq_id: int, target_in: int
    ) -> tuple[str, list[str]]:
        base_quota = 4000 + (seq_id % 9) * 500
        mismatch_sec = 2 + (seq_id % 4)
        header = (
            f"Architecture & SLA Specification RFC-{seq_id:04d} [{uid}]\n"
            f"Executive Policy: Default per-tenant burst limit MUST equal {base_quota} req/min.\n"
        )

        def _section(idx: int) -> str:
            q = base_quota if idx != mismatch_sec else base_quota + 1750
            p99_ms = 900 + ((idx * 31 + seq_id) % 400)
            return (
                f"## Section {idx + 1}: Subsystem Partition P{idx + 1} ({uid})\n"
                f"Gateway ingress shard {idx + 1} enforces a sliding-window quota of {q} req/min "
                f"with target P99 TTFT <= {p99_ms} ms and strict TLS 1.3 connection pooling. "
                f"Retry budgets are capped at {1 + (idx % 2)} attempts for 503 responses only; "
                f"429 responses propagate Retry-After headers unchanged.\n"
            )

        footer = (
            f"\nAudit Prompt [{uid}]: List every section whose burst quota contradicts the "
            f"Executive Policy ({base_quota} req/min), compute the exact delta, and write a brief remediation summary."
        )
        return self._pad_to_tokens(header, _section, footer, target_in), []

    def _gen_multi_turn(
        self, uid: str, seq_id: int, target_in: int
    ) -> tuple[str, list[str]]:
        # Initial turn fits ~half target_in so 3-4 turns accumulate cleanly toward target_in
        first_target = max(128, target_in // 2)
        topic_id = seq_id % 5
        topics = (
            "distributed KV-cache routing",
            "HTTP/1.1 connection pool saturation under SSE",
            "adaptive AIMD concurrency control",
            "token-bucket TPM/RPM fairness",
            "graceful shutdown with in-flight request draining",
        )
        header = (
            f"Multi-turn Architecture Session [{uid}] on {topics[topic_id]}.\n"
            "Analyze the following system parameters and propose an initial design:\n"
        )

        def _spec_line(idx: int) -> str:
            return (
                f"- Parameter {idx + 1} [{uid}]: shard_group={idx % 8}, "
                f"queue_depth={32 + (idx + seq_id) % 128}, window_ms={250 + idx * 10}."
            )

        footer = "\nTurn 1: Summarize the top 3 bottlenecks and trade-offs concisely."
        first_prompt = self._pad_to_tokens(header, _spec_line, footer, first_target)

        followups = [
            f"[{uid}] Turn 2: Given your analysis above, how does tail latency (P99 TTFT) change if concurrency doubles while upstream TPM remains fixed?",
            f"[{uid}] Turn 3: Write a compact pseudocode state machine implementing the backoff transition you described.",
            f"[{uid}] Turn 4: Identify one failure mode in your state machine under transient 503 bursts and conclude in 4 bullet points.",
        ]
        return first_prompt, followups

    def _gen_reasoning_intensive(
        self, uid: str, seq_id: int, target_in: int
    ) -> tuple[str, list[str]]:
        slots = 5
        offset = seq_id % slots
        workers = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon"]
        rotated = workers[offset:] + workers[:offset]
        core = (
            f"Constraint Satisfaction & Scheduling Puzzle [{uid}]:\n"
            f"Five inference workers ({', '.join(rotated)}) must be scheduled into 5 sequential "
            "time slots (Slot 1..Slot 5), one worker per slot, satisfying ALL constraints:\n"
            f"1. {rotated[0]} must run strictly earlier than {rotated[2]}, with at least one slot between them.\n"
            f"2. {rotated[1]} cannot run in Slot 1 or Slot 5, and must be adjacent to {rotated[3]}.\n"
            f"3. {rotated[4]} runs either immediately after {rotated[2]} or in Slot 1.\n"
            f"4. {rotated[3]} must run in an even-numbered slot.\n\n"
            "Enumerate all valid schedules, verify every constraint explicitly for each candidate, "
            "and state the unique or full solution set."
        )
        if target_in <= self.count_tokens(core) + 64:
            return core, []

        def _context_constraint(idx: int) -> str:
            return (
                f"Audit Log Trace {idx + 1} [{uid}]: previous run rejected permutation "
                f"#{idx + 100} due to slot conflict between {rotated[idx % 5]} and {rotated[(idx + 2) % 5]}."
            )

        footer = f"\nConfirm final valid slot assignment(s) for puzzle [{uid}]."
        return self._pad_to_tokens(core, _context_constraint, footer, target_in), []
