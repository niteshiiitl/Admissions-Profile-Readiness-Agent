"""Step-level observability for AdmissionsAgent-Eval.

TraceTracker records:
  - per-step latency (ms): retrieval_ms, agent_reasoning_ms, structured_parsing_ms
  - prompt/completion token counts from Groq response metadata
  - estimated USD cost per invocation
  - structured error and model-fallback events

Every trace is appended as one JSON line to logs/traces.jsonl.
`get_recent_traces(limit)` powers the /traces endpoint.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from dotenv import load_dotenv

from core.schemas import StepTiming, StepTrace, TokenUsage

load_dotenv()

TRACES_LOG_PATH = Path(
    os.getenv("TRACES_LOG_PATH", str(Path(__file__).resolve().parent.parent / "logs" / "traces.jsonl"))
)
TRACES_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

# Default USD per 1M tokens (update via env for current Groq pricing).
COST_PER_1M_INPUT = float(os.getenv("COST_PER_1M_INPUT_TOKENS", "0.05"))
COST_PER_1M_OUTPUT = float(os.getenv("COST_PER_1M_OUTPUT_TOKENS", "0.10"))

# Well-known step names (documented in README telemetry architecture).
STEP_RETRIEVAL = "retrieval_ms"
STEP_AGENT_REASONING = "agent_reasoning_ms"
STEP_STRUCTURED_PARSING = "structured_parsing_ms"


def new_request_id() -> str:
    return uuid.uuid4().hex[:12]


def estimate_cost(prompt_tokens: int, completion_tokens: int) -> float:
    """Estimated USD cost from token counts (per-1M pricing)."""
    return (
        prompt_tokens / 1_000_000 * COST_PER_1M_INPUT
        + completion_tokens / 1_000_000 * COST_PER_1M_OUTPUT
    )


class TraceTracker:
    """Context-managed helper that records per-request step telemetry.

    Usage:
        tracker = TraceTracker(student_name="Nitesh")
        with tracker.step("retrieval_ms"):
            results = search_programs(...)
        tracker.add_llm_usage(model, prompt_tokens, completion_tokens)
        tracker.log_fallback("openai/gpt-oss-20b -> openai/gpt-oss-120b (rate limit)")
        record = tracker.finish()
    """

    def __init__(self, request_id: Optional[str] = None, student_name: Optional[str] = None):
        self.trace = StepTrace(
            request_id=request_id or new_request_id(),
            student_name=student_name,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        self._step_stack: List[float] = []

    # -- step timing ---------------------------------------------------------

    @contextmanager
    def step(self, name: str) -> Iterator[StepTiming]:
        """Time a named pipeline step; exceptions are captured, not raised."""
        started = time.perf_counter()
        started_at = datetime.now(timezone.utc).isoformat()
        timing = StepTiming(
            step=name,
            started_at=started_at,
            finished_at=started_at,
            duration_ms=0.0,
            status="ok",
        )
        try:
            yield timing
            timing.status = "ok"
        except Exception as exc:  # noqa: BLE001 - capture and record, re-raise outer
            timing.status = "error"
            timing.error = f"{type(exc).__name__}: {exc}"
            self.trace.errors.append(f"step {name}: {type(exc).__name__}: {exc}")
            raise
        finally:
            timing.duration_ms = round((time.perf_counter() - started) * 1000, 3)
            timing.finished_at = datetime.now(timezone.utc).isoformat()
            self.trace.timings.append(timing)

    # -- LLM usage -----------------------------------------------------------

    def add_llm_usage(
        self,
        model: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> TokenUsage:
        usage = TokenUsage(
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            estimated_cost_usd=estimate_cost(prompt_tokens, completion_tokens),
        )
        self.trace.token_usage.append(usage)
        if model not in self.trace.models_used:
            self.trace.models_used.append(model)
        return usage

    @staticmethod
    def usage_from_groq_response(model: str, response: Any) -> TokenUsage:
        """Extract token counts from a Groq/OpenAI-compatible response object.

        Handles AIMessage.usage_metadata (LangChain) and raw response.usage.
        """
        prompt_tokens = 0
        completion_tokens = 0

        usage_meta = getattr(response, "usage_metadata", None)
        if usage_meta:
            prompt_tokens = int(usage_meta.get("input_tokens", 0) or 0)
            completion_tokens = int(usage_meta.get("output_tokens", 0) or 0)
        else:
            usage = getattr(response, "usage", None) or getattr(
                getattr(response, "response_metadata", None), "token_usage", None
            ) or {}
            prompt_tokens = int(
                getattr(usage, "prompt_tokens", 0)
                or (usage.get("prompt_tokens", 0) if isinstance(usage, dict) else 0)
                or 0
            )
            completion_tokens = int(
                getattr(usage, "completion_tokens", 0)
                or (usage.get("completion_tokens", 0) if isinstance(usage, dict) else 0)
                or 0
            )

        cost = estimate_cost(prompt_tokens, completion_tokens)
        return TokenUsage(
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            estimated_cost_usd=cost,
        )

    def record_groq_response(self, model: str, response: Any) -> TokenUsage:
        usage = self.usage_from_groq_response(model, response)
        self.trace.token_usage.append(usage)
        if model not in self.trace.models_used:
            self.trace.models_used.append(model)
        return usage

    # -- fallback / errors ---------------------------------------------------

    def log_fallback(self, reason: str) -> None:
        self.trace.fallback_events.append(reason)

    def log_error(self, message: str) -> None:
        self.trace.errors.append(message)

    # -- persistence ---------------------------------------------------------

    def finish(self, persist: bool = True) -> StepTrace:
        self.trace.recompute_totals()
        if persist:
            try:
                with TRACES_LOG_PATH.open("a", encoding="utf-8") as f:
                    f.write(self.trace.model_dump_json() + "\n")
            except OSError as exc:
                # Never let telemetry break the request; log to stderr only.
                import sys

                print(f"[telemetry] failed to persist trace: {exc}", file=sys.stderr)
        return self.trace

    def mark_step_fallback(self, name: str, reason: str) -> None:
        for timing in reversed(self.trace.timings):
            if timing.step == name:
                timing.status = "fallback"
                timing.error = reason
                break


# ----------------------------------------------------------------------------
# Trace reading (for /traces endpoint)
# ----------------------------------------------------------------------------

def _read_traces(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    path = path or TRACES_LOG_PATH
    if not path.exists():
        return []
    traces: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                traces.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return traces


def get_recent_traces(limit: int = 20) -> List[Dict[str, Any]]:
    """Return the most recent `limit` traces, newest first."""
    return list(reversed(_read_traces()))[:limit]


def get_trace_stats() -> Dict[str, Any]:
    """Aggregate latency / token / cost / failure stats across all traces."""
    traces = _read_traces()
    if not traces:
        return {
            "total_traces": 0,
            "p50_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "mean_latency_ms": 0.0,
            "total_tokens": 0,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_estimated_cost_usd": 0.0,
            "error_count": 0,
            "fallback_count": 0,
        }

    latencies = sorted(float(t.get("total_latency_ms", 0) or 0) for t in traces)
    total = len(latencies)

    def pct(p: float) -> float:
        idx = min(total - 1, max(0, int(round(p / 100 * (total - 1)))))
        return round(latencies[idx], 3)

    return {
        "total_traces": total,
        "p50_latency_ms": pct(50),
        "p95_latency_ms": pct(95),
        "mean_latency_ms": round(sum(latencies) / total, 3),
        "total_tokens": sum(int(t.get("total_tokens", 0) or 0) for t in traces),
        "total_prompt_tokens": sum(
            int(t.get("total_prompt_tokens", 0) or 0) for t in traces
        ),
        "total_completion_tokens": sum(
            int(t.get("total_completion_tokens", 0) or 0) for t in traces
        ),
        "total_estimated_cost_usd": round(
            sum(float(t.get("estimated_cost_usd", 0) or 0) for t in traces), 6
        ),
        "error_count": sum(
            1 for t in traces if t.get("status") in ("error", "partial")
        ),
        "fallback_count": sum(
            len(t.get("fallback_events", []) or []) for t in traces
        ),
    }
