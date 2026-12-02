"""Automated LLM-as-judge evaluation suite for AdmissionsAgent-Eval.

Runs 5 diverse test student profiles through the full agent pipeline, then
uses a SEPARATE Groq judge LLM (different model from the generator) with
Pydantic structured output (JudgeScore) to score each report on:

  - Groundedness        (1-5): Are claims traceable to the retrieved programs?
  - Eligibility Accuracy (1-5): Do tiers/warnings match deterministic eligibility?
  - Actionability        (1-5): Are next steps concrete and time-bound?

The judge receives the exact retrieved programs.json context as ground truth
and flags any hallucinated program IDs / universities / numbers.

Output: clean summary table with average scores, p95 latency, total cost,
and flagged hallucinations.

Usage (from project root, venv active):
    python -m evals.llm_judge
"""

from __future__ import annotations

import asyncio
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List

# Allow running as `python evals/llm_judge.py` OR `python -m evals.llm_judge`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")

from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from core.agent import run_pipeline
from core.retrieval import ensure_ingested, ingest_programs, load_programs
from core.schemas import ReadinessReport, StudentProfile
from core.telemetry import TraceTracker

# ---------------------------------------------------------------------------
# Test profiles (diverse GPAs, budgets, backgrounds, countries)
# ---------------------------------------------------------------------------

TEST_PROFILES: List[Dict[str, Any]] = [
    {
        "name": "Ananya Sharma",
        "degree_background": "B.Tech Computer Science, NIT Trichy",
        "gpa_10_scale": 9.1,
        "ielts_score": 8.0,
        "gre_score": 325,
        "budget_usd_per_year": 45000,
        "target_countries": ["USA", "Singapore"],
        "research_and_projects": (
            "Published one workshop paper on transformer distillation; built a "
            "recommendation system used by 10k users; GSoC contributor; strong "
            "PyTorch and distributed-training experience."
        ),
    },
    {
        "name": "Rahul Verma",
        "degree_background": "B.Sc. Statistics, University of Delhi",
        "gpa_10_scale": 7.2,
        "ielts_score": 6.5,
        "gre_score": None,
        "budget_usd_per_year": 8000,
        "target_countries": ["Germany", "UK"],
        "research_and_projects": (
            "Undergraduate thesis on Bayesian optimisation; two Kaggle top-10 "
            "finishes; comfortable with R and Python but limited deep-learning "
            "coursework; no publications."
        ),
    },
    {
        "name": "Sneha Iyer",
        "degree_background": "B.E. Electronics and Communication, Anna University",
        "gpa_10_scale": 8.4,
        "ielts_score": 7.0,
        "gre_score": 310,
        "budget_usd_per_year": 30000,
        "target_countries": ["Canada", "USA"],
        "research_and_projects": (
            "Embedded ML intern at Bosch; built an edge-deployment pipeline for "
            "YOLO models on Jetson hardware; decent C++ and Python; one college-"
            "level project report, no formal research output."
        ),
    },
    {
        "name": "Arjun Nair",
        "degree_background": "B.Tech Information Technology, VIT Vellore",
        "gpa_10_scale": 6.9,
        "ielts_score": 6.0,
        "gre_score": None,
        "budget_usd_per_year": 5000,
        "target_countries": ["Germany"],
        "research_and_projects": (
            "Final-year capstone on chatbot development; freelance web developer "
            "for 2 years; weak math background; no research; wants an affordable "
            "program with applied AI focus."
        ),
    },
    {
        "name": "Priya Menon",
        "degree_background": "B.Tech Computer Science, IIIT Hyderabad",
        "gpa_10_scale": 8.8,
        "ielts_score": 7.5,
        "gre_score": 332,
        "budget_usd_per_year": 60000,
        "target_countries": ["USA", "UK", "Switzerland"],
        "research_and_projects": (
            "First-author ACL short paper on low-resource NLP; research intern at "
            "Microsoft Research India; built Indic language models used in "
            "production; strong theoretical ML and linear algebra."
        ),
    },
]


# ---------------------------------------------------------------------------
# Judge schema + prompt
# ---------------------------------------------------------------------------

class JudgeScore(BaseModel):
    """Structured rubric scores from the LLM-as-judge."""

    groundedness_score: int = Field(
        ..., ge=1, le=5,
        description="1-5: Are all claims (programs, numbers, deadlines) traceable "
        "to the provided program context with no invented facts?",
    )
    eligibility_accuracy_score: int = Field(
        ..., ge=1, le=5,
        description="1-5: Do readiness tiers and eligibility warnings correctly "
        "reflect the deterministic GPA/IELTS/budget/deadline checks?",
    )
    actionability_score: int = Field(
        ..., ge=1, le=5,
        description="1-5: Are next steps concrete, specific, and time-bound?",
    )
    hallucinations: List[str] = Field(
        default_factory=list,
        description="Any program IDs, universities, numbers, or deadlines in the "
        "report that do NOT exist in the provided program context.",
    )
    critique: str = Field(
        ..., description="2-4 sentence critique of the report's strengths and weaknesses."
    )


JUDGE_SYSTEM_PROMPT = """You are a strict, fair evaluator of AI-generated admissions reports.

You receive:
1. GROUND TRUTH: the exact program records (from programs.json) that were retrieved
   for this student, including deterministic eligibility verdicts.
2. THE AGENT'S REPORT: top matches, tiers, warnings, gaps, next steps, strategy.

Score on a 1-5 scale using these rubrics:

GROUNDEDNESS (1-5):
  5 = Every program, university, country, tuition, and deadline is verbatim
      from the ground truth. No invented programs or universities.
  3 = Mostly grounded, minor unverifiable phrasing.
  1 = Invented programs, universities, or numbers (list them in `hallucinations`).
  NOTE: `match_score` is a synthesized fit score by design — it is NOT ground
  truth and must NOT be flagged as a hallucination. Similarly, profile_gaps
  and next_steps are generated advice: judge them for actionability, not for
  being absent from the ground truth. Only flag entities (programs,
  universities, IDs, fees, deadlines, test-score claims) that contradict or
  are absent from the ground truth.

ELIGIBILITY ACCURACY (1-5):
  5 = Tiers exactly honor deterministic eligibility: hard_eligible=false -> Reach;
      comfortable margins -> Safe; thin margins -> Target. Warnings match the
      computed GPA/IELTS/budget/deadline violations.
  3 = Mostly correct tiers with one inconsistent assignment.
  1 = Tiers contradict the deterministic eligibility or hide hard violations.

ACTIONABILITY (1-5):
  5 = Every next step is concrete (specific test, document, professor, funding,
      date) and tied to actual gaps/deadlines.
  3 = Generic but relevant advice.
  1 = Vague filler ("work hard", "prepare well").

Be conservative: only 5s for genuinely excellent output. List every
hallucination you detect explicitly."""


# ---------------------------------------------------------------------------
# Evaluation harness
# ---------------------------------------------------------------------------

async def _judge_report(
    judge_llm: ChatGroq,
    profile: Dict[str, Any],
    report: ReadinessReport,
    ground_truth_programs: List[Dict[str, Any]],
    eligibility_results: List[Dict[str, Any]],
) -> JudgeScore:
    gt_lines: List[str] = []
    for entry in eligibility_results:
        prog, elig = entry["program"], entry["eligibility"]
        gt_lines.append(
            f"- {prog['program_id']} | {prog['university']} | {prog['country']} | "
            f"min_gpa={prog['min_gpa_10_scale']} ielts_min={prog['ielts_min']} "
            f"tuition=${prog['tuition_usd_per_year']} deadline={prog['deadline']}\n"
            f"  deterministic: hard_eligible={elig['hard_eligible']} "
            f"gpa_margin={elig['gpa_margin']} ielts_margin={elig['ielts_margin']} "
            f"budget_margin_usd={elig['budget_margin_usd']}"
        )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", JUDGE_SYSTEM_PROMPT),
            (
                "human",
                "STUDENT PROFILE:\n{profile_json}\n\n"
                "GROUND TRUTH RETRIEVED PROGRAMS + DETERMINISTIC ELIGIBILITY:\n{gt_block}\n\n"
                "AGENT REPORT (to evaluate):\n{report_json}\n\n"
                "Score this report now.",
            ),
        ]
    )

    # Default function_calling method — verified working on gpt-oss (see
    # core/agent.py structured_call note).
    structured_judge = judge_llm.with_structured_output(JudgeScore)
    return await structured_judge.ainvoke(
        prompt.invoke(
            {
                "profile_json": json.dumps(profile, indent=2),
                "gt_block": "\n".join(gt_lines),
                "report_json": report.model_dump_json(indent=2),
            }
        ).to_messages()
    )


async def run_evals() -> Dict[str, Any]:
    # --- Setup: ingest + build judge -----------------------------------------
    if not ensure_ingested():
        print("Ingesting programs into ChromaDB ...")
        ingest_programs()

    judge_model = os.getenv("JUDGE_MODEL", "openai/gpt-oss-120b")
    # Judge uses the fallback model (different from generator's primary) for
    # independent evaluation; falls back to the same family if unavailable.
    try:
        judge_llm = ChatGroq(
            model=judge_model,
            temperature=0.0,
            max_tokens=2048,
            timeout=60,
        )
    except Exception as exc:
        print(f"Judge model init failed ({exc}); using primary as judge.")
        judge_llm = ChatGroq(
            model=os.getenv("GROQ_PRIMARY_MODEL", "openai/gpt-oss-20b"),
            temperature=0.0,
        )

    from core.agent import _deterministic_eligibility  # reuse eligibility engine

    results: List[Dict[str, Any]] = []

    for i, profile_data in enumerate(TEST_PROFILES, 1):
        profile = StudentProfile(**profile_data)
        print(f"\n[{i}/{len(TEST_PROFILES)}] Evaluating profile: {profile.name} ...")

        report, tracker = await run_pipeline(profile)

        # Use the EXACT retrieved context the agent saw (stashed on the
        # tracker during the pipeline). Re-retrieving here previously
        # produced a DIFFERENT top-6 set (the eval query omitted the
        # research summary), causing the judge to flag real programs as
        # hallucinations. Fall back to re-retrieval only if unavailable.
        retrieved = getattr(tracker, "retrieved_programs", None)
        eligibility_results = getattr(tracker, "eligibility_results", None)
        if not retrieved or not eligibility_results:
            from core.retrieval import search_programs

            query = (
                f"{profile.degree_background} student interested in AI, data "
                f"science and computer science master's programs. "
                f"Background: {profile.research_and_projects[:400]}"
            )
            country = (
                profile.target_countries[0]
                if len(profile.target_countries) == 1
                else None
            )
            retrieved = search_programs(query=query, country=country, top_k=6)
            eligibility_results = _deterministic_eligibility(profile, retrieved)

        try:
            judge_score = await _judge_report(
                judge_llm, profile_data, report, retrieved, eligibility_results
            )
        except Exception as exc:  # noqa: BLE001
            print(f"  judge failed: {exc} — recording zero scores with critique")
            judge_score = JudgeScore(
                groundedness_score=1,
                eligibility_accuracy_score=1,
                actionability_score=1,
                hallucinations=["judge-failure: scores defaulted to 1"],
                critique=f"Judge LLM call failed: {exc}",
            )

        trace = tracker.trace
        results.append(
            {
                "student": profile.name,
                "report": report,
                "judge": judge_score,
                "latency_ms": trace.total_latency_ms,
                "cost_usd": trace.estimated_cost_usd,
                "tokens": trace.total_tokens,
                "fallback_events": trace.fallback_events,
                "retrieved_program_ids": [p["program_id"] for p in retrieved],
            }
        )
        print(
            f"  latency={trace.total_latency_ms:.0f}ms  tokens={trace.total_tokens}  "
            f"cost=${trace.estimated_cost_usd:.5f}  "
            f"scores(g/e/a)={judge_score.groundedness_score}/"
            f"{judge_score.eligibility_accuracy_score}/{judge_score.actionability_score}"
        )

    return summarize(results)


def summarize(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    latencies = [r["latency_ms"] for r in results if r["latency_ms"]]
    costs = [r["cost_usd"] for r in results]
    tokens = [r["tokens"] for r in results]

    def avg(key: str) -> float:
        vals = [getattr(r["judge"], key) for r in results]
        return round(statistics.mean(vals), 2) if vals else 0.0

    hallucinations: List[Dict[str, str]] = []
    for r in results:
        for h in r["judge"].hallucinations:
            hallucinations.append({"student": r["student"], "flag": h})

    lat_sorted = sorted(latencies)
    p95 = (
        lat_sorted[min(len(lat_sorted) - 1, max(0, round(0.95 * (len(lat_sorted) - 1))))]
        if lat_sorted
        else 0.0
    )

    return {
        "n_profiles": len(results),
        "avg_groundedness": avg("groundedness_score"),
        "avg_eligibility_accuracy": avg("eligibility_accuracy_score"),
        "avg_actionability": avg("actionability_score"),
        "overall_avg": round(
            (
                avg("groundedness_score")
                + avg("eligibility_accuracy_score")
                + avg("actionability_score")
            )
            / 3,
            2,
        ),
        "p95_latency_ms": round(p95, 1),
        "mean_latency_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
        "total_cost_usd": round(sum(costs), 6),
        "total_tokens": sum(tokens),
        "fallback_events": sum(len(r["fallback_events"]) for r in results),
        "hallucinations": hallucinations,
        "results": results,
    }


def print_summary(summary: Dict[str, Any]) -> None:
    line = "=" * 78
    print(f"\n{line}")
    print("LLM-AS-JUDGE EVALUATION SUMMARY — AdmissionsAgent-Eval")
    print(line)
    print(f"Profiles evaluated : {summary['n_profiles']}")
    print(f"Avg Groundedness          : {summary['avg_groundedness']} / 5")
    print(f"Avg Eligibility Accuracy  : {summary['avg_eligibility_accuracy']} / 5")
    print(f"Avg Actionability         : {summary['avg_actionability']} / 5")
    print(f"Overall Average           : {summary['overall_avg']} / 5")
    print(f"p95 Latency               : {summary['p95_latency_ms']} ms")
    print(f"Mean Latency              : {summary['mean_latency_ms']} ms")
    print(f"Total Tokens              : {summary['total_tokens']}")
    print(f"Total Estimated Cost      : ${summary['total_cost_usd']:.6f}")
    print(f"Fallback Events           : {summary['fallback_events']}")
    print(line)

    print("\nPER-PROFILE BREAKDOWN")
    print(f"{'Student':<16}{'G':>3}{'E':>4}{'A':>4}{'Latency(ms)':>14}{'Cost($)':>10}  Tier Mix")
    for r in summary["results"]:
        j = r["judge"]
        tiers = "/".join(
            sorted({m.readiness_tier[0] for m in r["report"].top_matches})
        )
        print(
            f"{r['student']:<16}{j.groundedness_score:>3}{j.eligibility_accuracy_score:>4}"
            f"{j.actionability_score:>4}{r['latency_ms']:>14.0f}{r['cost_usd']:>10.5f}  {tiers}"
        )

    if summary["hallucinations"]:
        print("\nFLAGGED HALLUCINATIONS")
        for h in summary["hallucinations"]:
            print(f"  [{h['student']}] {h['flag']}")
    else:
        print("\nNo hallucinations flagged. ✅")

    print(line)

    # Persist full eval results for offline analysis.
    out = PROJECT_ROOT / "evals" / "eval_results.json"
    serializable = {k: v for k, v in summary.items()}
    serializable["results"] = [
        {
            "student": r["student"],
            "judge": r["judge"].model_dump(),
            "latency_ms": r["latency_ms"],
            "cost_usd": r["cost_usd"],
            "tokens": r["tokens"],
            "retrieved_program_ids": r["retrieved_program_ids"],
            "report": r["report"].model_dump(),
        }
        for r in summary["results"]
    ]
    out.write_text(json.dumps(serializable, indent=2, default=str), encoding="utf-8")
    print(f"Full results written to {out}")


async def main() -> None:
    summary = await run_evals()
    print_summary(summary)


if __name__ == "__main__":
    asyncio.run(main())
