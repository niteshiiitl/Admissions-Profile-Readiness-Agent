"""Tool-calling admissions agent with retry + model fallback and full tracing.

Pipeline (every step timed in TraceTracker):
  1. retrieval_ms           — semantic program search (ChromaDB)
  2. agent_reasoning_ms     — LangChain tool-calling agent loop on Groq
  3. structured_parsing_ms  — final .with_structured_output(ReadinessReport) call

Hard eligibility (GPA, IELTS, budget, deadlines) is computed DETERMINISTICALLY
in Python via the check_hard_eligibility @tool so the LLM never hallucinates
eligibility math. The LLM handles narrative synthesis: summaries, gaps,
next steps, strategy, tiers.
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from pydantic import ValidationError

from core.retrieval import ensure_ingested, ingest_programs, search_programs
from core.schemas import ProgramMatch, ReadinessReport, StudentProfile
from core.telemetry import (
    STEP_AGENT_REASONING,
    STEP_RETRIEVAL,
    STEP_STRUCTURED_PARSING,
    TraceTracker,
    new_request_id,
)

load_dotenv()

PRIMARY_MODEL = os.getenv("GROQ_PRIMARY_MODEL", "openai/gpt-oss-20b")
FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-120b")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "4096"))
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT_SECONDS", "60"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))

# ---------------------------------------------------------------------------
# LLM construction with model fallback
# ---------------------------------------------------------------------------

def _make_llm(model: str) -> ChatGroq:
    return ChatGroq(
        model=model,
        temperature=LLM_TEMPERATURE,
        max_tokens=LLM_MAX_TOKENS,
        timeout=LLM_TIMEOUT,
        max_retries=LLM_MAX_RETRIES,
    )


def _llm_with_fallback(tracker: TraceTracker, tag: str):
    """Yield (llm, model_name) trying primary then fallback model.

    On any failure of the primary (rate limit, timeout, 5xx), the fallback
    model is used and a structured fallback event is recorded.
    """
    last_error: Optional[Exception] = None
    for model in (PRIMARY_MODEL, FALLBACK_MODEL):
        try:
            yield _make_llm(model), model
        except Exception as exc:  # construction failure — try next model
            last_error = exc
            tracker.log_fallback(f"{tag}: model construction failed for {model}: {exc}")
    if last_error:
        raise last_error


async def _invoke_with_fallback(tracker: TraceTracker, make_call, tag: str):
    """Run an LLM call against primary; on failure retry, then fall back.

    make_call(llm, model_name) must return the LLM response object.
    Token usage is recorded for whichever call succeeds.
    """
    last_error: Optional[Exception] = None
    for model in (PRIMARY_MODEL, FALLBACK_MODEL):
        llm = _make_llm(model)
        for attempt in range(1, LLM_MAX_RETRIES + 1):
            try:
                response = await make_call(llm, model)
                tracker.record_groq_response(model, response)
                return response, model
            except Exception as exc:  # noqa: BLE001 — any LLM failure triggers retry/fallback
                last_error = exc
                err_name = type(exc).__name__
                tracker.log_fallback(
                    f"{tag}: {model} attempt {attempt}/{LLM_MAX_RETRIES} failed "
                    f"({err_name}: {str(exc)[:200]})"
                )
        if model == PRIMARY_MODEL:
            tracker.log_fallback(
                f"{tag}: primary model {PRIMARY_MODEL} exhausted retries; "
                f"switching to fallback {FALLBACK_MODEL}"
            )
    raise last_error  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Deterministic tools (Python-verified so the LLM never invents eligibility)
# ---------------------------------------------------------------------------

@tool
def search_university_programs(
    query: str,
    max_budget: Optional[int] = None,
    country: Optional[str] = None,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Search the graduate-programs knowledge base semantically.

    Args:
        query: Natural-language description of what the student wants
               (e.g. 'affordable AI program in Europe with robotics focus').
        max_budget: Student's maximum annual budget in USD (tuition only).
        country: Optional country filter (USA, UK, Germany, Canada,
                 Singapore, Switzerland).
        top_k: Maximum number of programs to return (default 5).

    Returns a list of program records with tuition, deadlines, GPA/IELTS
    minimums and focus areas.
    """
    return search_programs(
        query=query, max_budget=max_budget, country=country, top_k=top_k
    )


@tool
def check_hard_eligibility(
    student_gpa: float,
    student_ielts: Optional[float],
    student_budget_usd: float,
    program_gpa_min: float,
    program_ielts_min: float,
    program_tuition_usd: float,
    program_deadline: str,
) -> Dict[str, Any]:
    """Deterministically verify hard eligibility constraints for one program.

    Compares the student's GPA, IELTS band, and annual budget against a
    program's published minimums and tuition. Also flags whether the
    application deadline is still in the future. All comparisons are exact
    Python arithmetic — never estimated by the model.

    Returns: {gpa_ok, gpa_margin, ielts_ok, ielts_margin, budget_ok,
              budget_margin_usd, deadline_days_left, deadline_ok,
              hard_eligible, warnings: [...]}
    """
    warnings: List[str] = []

    gpa_ok = student_gpa >= program_gpa_min
    gpa_margin = round(student_gpa - program_gpa_min, 2)
    if not gpa_ok:
        warnings.append(
            f"GPA {student_gpa}/10 is below the program minimum "
            f"{program_gpa_min}/10 (short by {abs(gpa_margin)})."
        )

    ielts_ok = True
    ielts_margin = None
    if student_ielts is None:
        ielts_ok = False
        ielts_margin = None
        warnings.append("No IELTS score reported — an English test is required.")
    else:
        ielts_margin = round(student_ielts - program_ielts_min, 2)
        ielts_ok = student_ielts >= program_ielts_min
        if not ielts_ok:
            warnings.append(
                f"IELTS {student_ielts} is below the required band "
                f"{program_ielts_min} (short by {abs(ielts_margin)})."
            )

    budget_ok = student_budget_usd >= program_tuition_usd
    budget_margin = round(student_budget_usd - program_tuition_usd, 2)
    if not budget_ok:
        warnings.append(
            f"Annual budget ${student_budget_usd:,.0f} does not cover tuition "
            f"${program_tuition_usd:,.0f} (short by ${abs(budget_margin):,.0f})."
        )

    try:
        deadline_dt = datetime.fromisoformat(program_deadline).replace(
            tzinfo=timezone.utc
        )
        days_left = (deadline_dt - datetime.now(timezone.utc)).days
    except (ValueError, TypeError):
        days_left = None
    deadline_ok = days_left is None or days_left > 0
    if days_left is not None and days_left <= 0:
        warnings.append(
            f"Application deadline {program_deadline} has already passed "
            f"({abs(days_left)} days ago)."
        )
    elif days_left is not None and days_left < 60:
        warnings.append(
            f"Deadline {program_deadline} is only {days_left} days away — apply urgently."
        )

    hard_eligible = gpa_ok and ielts_ok and budget_ok and deadline_ok

    return {
        "gpa_ok": gpa_ok,
        "gpa_margin": gpa_margin,
        "ielts_ok": ielts_ok,
        "ielts_margin": ielts_margin,
        "budget_ok": budget_ok,
        "budget_margin_usd": budget_margin,
        "deadline_days_left": days_left,
        "deadline_ok": deadline_ok,
        "hard_eligible": hard_eligible,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Eligibility engine over retrieved programs
# ---------------------------------------------------------------------------

def _deterministic_eligibility(
    profile: StudentProfile, programs: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Run check_hard_eligibility's logic for each retrieved program."""
    results: List[Dict[str, Any]] = []
    for prog in programs:
        verdict = check_hard_eligibility.invoke(
            {
                "student_gpa": profile.gpa_10_scale,
                "student_ielts": profile.ielts_score,
                "student_budget_usd": profile.budget_usd_per_year,
                "program_gpa_min": float(prog["min_gpa_10_scale"]),
                "program_ielts_min": float(prog["ielts_min"]),
                "program_tuition_usd": float(prog["tuition_usd_per_year"]),
                "program_deadline": prog["deadline"],
            }
        )
        results.append({"program": prog, "eligibility": verdict})
    return results


def _suggest_tier(verdict: Dict[str, Any], profile: StudentProfile) -> str:
    """Heuristic tier suggestion passed to the LLM as a grounded prior.

    Safe  : comfortably above every hard minimum.
    Target: eligible, but at least one margin is thin (< 0.5 GPA / < 0.5 IELTS).
    Reach : fails at least one hard constraint, or margin is negative.
    """
    elig = verdict["eligibility"]
    if not elig["hard_eligible"]:
        return "Reach"
    gpa_margin = elig.get("gpa_margin") or 0.0
    ielts_margin = elig.get("ielts_margin")
    if gpa_margin >= 0.5 and (ielts_margin is None or ielts_margin >= 0.5):
        return "Safe"
    return "Target"


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

AGENT_SYSTEM_PROMPT = """You are an expert global graduate-admissions consultant AI.

You receive:
1. A STUDENT PROFILE (background, GPA on a 10-point scale, IELTS, GRE, budget, target countries, projects).
2. RETRIEVED PROGRAMS with DETERMINISTIC ELIGIBILITY verdicts computed in Python
   (hard_eligible, margins, warnings) and a suggested tier.

Your job: produce a readiness report. STRICT RULES:
- Use ONLY the retrieved programs for top_matches. Never invent program IDs,
  universities, deadlines, or tuition numbers. Every program_id you emit MUST
  appear verbatim in the retrieved context.
- Each ProgramMatch's readiness_tier MUST be one of "Safe", "Target", "Reach".
  Honor the deterministic eligibility: if hard_eligible is false, the tier MUST
  be "Reach". If all margins are >= 0.5, prefer "Safe".
- match_score (1-100): how well focus areas, budget fit, country preference,
  and background align. Higher for stronger, safer fits.
- eligibility_warnings: copy relevant deterministic warnings; do not soften
  or invent numbers.
- profile_gaps: what the admitted cohort typically has that this student lacks
  (research output, GRE, specific coursework, etc.).
- actionable_next_steps: concrete, time-bound steps (tests to book, documents
  to prepare, professors to contact, funding to apply for).
- Order top_matches best-first. Aim for a mix of Safe/Target/Reach unless the
  profile genuinely cannot support it.
- overall_strategy: 2-4 sentences with an application portfolio strategy
  (how many safe/target/reach to apply to) and timeline notes vs. deadlines.

Be specific and quantitative. A vague report is a failed report."""


def _build_context_block(
    profile: StudentProfile, eligibility_results: List[Dict[str, Any]]
) -> str:
    lines: List[str] = []
    for entry in eligibility_results:
        prog = entry["program"]
        elig = entry["eligibility"]
        lines.append(
            f"- program_id: {prog['program_id']}\n"
            f"  university: {prog['university']} | program: {prog['program_name']} | country: {prog['country']}\n"
            f"  min_gpa_10: {prog['min_gpa_10_scale']} | ielts_min: {prog['ielts_min']} | "
            f"gre_required: {prog.get('gre_required', False)}\n"
            f"  tuition_usd_per_year: {prog['tuition_usd_per_year']} | deadline: {prog['deadline']}\n"
            f"  focus_areas: {', '.join(prog.get('focus_areas', []))}\n"
            f"  overview: {prog.get('document', '')[:400]}\n"
            f"  DETERMINISTIC ELIGIBILITY: hard_eligible={elig['hard_eligible']}, "
            f"gpa_margin={elig['gpa_margin']}, ielts_margin={elig['ielts_margin']}, "
            f"budget_margin_usd={elig['budget_margin_usd']}, "
            f"deadline_days_left={elig['deadline_days_left']}, "
            f"suggested_tier={_suggest_tier(entry, profile)}\n"
            f"  warnings: {elig['warnings']}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main traced pipeline
# ---------------------------------------------------------------------------

async def evaluate_profile(
    profile: StudentProfile,
    tracker: Optional[TraceTracker] = None,
) -> ReadinessReport:
    """Run the full traced agent pipeline and return a ReadinessReport."""
    if tracker is None:
        tracker = TraceTracker(student_name=profile.name)

    # -- Step 1: retrieval ----------------------------------------------------
    with tracker.step(STEP_RETRIEVAL):
        if not ensure_ingested():
            ingest_programs()
        query = (
            f"{profile.degree_background} student interested in AI, data science and "
            f"computer science master's programs"
            + (f" in {', '.join(profile.target_countries)}" if profile.target_countries else "")
            + f". Background: {profile.research_and_projects[:400]}"
        )
        country = profile.target_countries[0] if len(profile.target_countries) == 1 else None
        programs = search_programs(
            query=query,
            max_budget=None,  # retrieve broadly; budget is enforced deterministically
            country=country,
            top_k=6,
        )
        if not programs:
            programs = search_programs(query=query, top_k=6)

    eligibility_results = _deterministic_eligibility(profile, programs)
    # Expose the EXACT retrieved context on the tracker so downstream
    # consumers (evals/llm_judge) judge against what the agent actually
    # saw — never a re-retrieved approximation.
    tracker.retrieved_programs = programs
    tracker.eligibility_results = eligibility_results
    context_block = _build_context_block(profile, eligibility_results)

    profile_block = (
        f"name: {profile.name}\n"
        f"degree_background: {profile.degree_background}\n"
        f"gpa_10_scale: {profile.gpa_10_scale}\n"
        f"ielts_score: {profile.ielts_score}\n"
        f"gre_score: {profile.gre_score}\n"
        f"budget_usd_per_year: {profile.budget_usd_per_year}\n"
        f"target_countries: {', '.join(profile.target_countries) or 'any'}\n"
        f"research_and_projects: {profile.research_and_projects}"
    )

    # -- Step 2: agent reasoning (tool-calling loop) ---------------------------
    with tracker.step(STEP_AGENT_REASONING):
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", AGENT_SYSTEM_PROMPT),
                (
                    "human",
                    "STUDENT PROFILE:\n{profile_block}\n\n"
                    "RETRIEVED PROGRAMS WITH DETERMINISTIC ELIGIBILITY:\n{context_block}\n\n"
                    "Produce the ReadinessReport now.",
                ),
            ]
        )

        tools = [search_university_programs, check_hard_eligibility]
        tools_block = (
            "Available tools (already invoked; results are embedded above — "
            "you may re-invoke if you need more programs):\n"
            "- search_university_programs(query, max_budget, country, top_k)\n"
            "- check_hard_eligibility(student_gpa, student_ielts, student_budget_usd, "
            "program_gpa_min, program_ielts_min, program_tuition_usd, program_deadline)\n"
        )

        async def reasoning_call(llm, model):
            llm_with_tools = llm.bind_tools(tools)
            messages = prompt.invoke(
                {"profile_block": profile_block + "\n\n" + tools_block, "context_block": context_block}
            ).to_messages()
            return await llm_with_tools.ainvoke(messages)

        reasoning_response, reasoning_model = await _invoke_with_fallback(
            tracker, reasoning_call, "agent_reasoning"
        )

    # -- Step 3: structured parsing -------------------------------------------
    with tracker.step(STEP_STRUCTURED_PARSING):
        structured_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", AGENT_SYSTEM_PROMPT),
                MessagesPlaceholder("agent_scratchpad"),
                (
                    "human",
                    "STUDENT PROFILE:\n{profile_block}\n\n"
                    "RETRIEVED PROGRAMS WITH DETERMINISTIC ELIGIBILITY:\n{context_block}\n\n"
                    "AGENT ANALYSIS:\n{agent_analysis}\n\n"
                    "Emit the final ReadinessReport as structured JSON matching the schema. "
                    "Use request_id: {request_id}. Set total_latency_ms and estimated_cost_usd to 0 "
                    "(they are filled by the runtime).",
                ),
            ]
        )

        async def structured_call(llm, model):
            # Default method = function_calling. Verified against Groq
            # 2026-12: json_schema is unsupported by langchain-groq 0.2.5 and
            # json_mode makes the model invent its own JSON shape. gpt-oss-20b
            # intermittently skips the tool call (400 "model did not call a
            # tool") — the retry + 120b fallback below absorbs exactly that.
            structured_llm = llm.with_structured_output(ReadinessReport)
            msgs = structured_prompt.invoke(
                {
                    "profile_block": profile_block,
                    "context_block": context_block,
                    "agent_analysis": str(getattr(reasoning_response, "content", reasoning_response))[:6000],
                    "agent_scratchpad": [("ai", str(getattr(reasoning_response, "content", ""))[:2000])],
                    "request_id": tracker.trace.request_id,
                }
            ).to_messages()
            return await structured_llm.ainvoke(msgs)

        try:
            report = await _invoke_with_fallback(tracker, structured_call, "structured_parsing")
            report = report[0] if isinstance(report, tuple) else report
        except (ValidationError, Exception) as exc:  # noqa: BLE001
            # Deterministic degraded mode: build the report in Python so the
            # pipeline never returns nothing. Flagged in the trace.
            tracker.log_error(f"structured_output failed, using deterministic fallback report: {exc}")
            report = _deterministic_report(tracker, profile, eligibility_results, reasoning_response)

        # -- Post-generation anti-hallucination guard ------------------------
        # Deterministically drop any match whose program_id was NOT in the
        # retrieved context (e.g. the model inventing "RWTH Aachen" when no
        # program qualifies). Invented programs can never reach the client.
        valid_ids = {p["program_id"] for p in programs}
        kept = [m for m in report.top_matches if m.program_id in valid_ids]
        dropped = [m.program_id for m in report.top_matches if m.program_id not in valid_ids]
        if dropped:
            tracker.log_error(
                f"dropped hallucinated program_ids from LLM output: {dropped}"
            )
        if not kept:
            tracker.log_error("LLM produced zero valid programs; using deterministic report")
            report = _deterministic_report(tracker, profile, eligibility_results, reasoning_response)
        else:
            report.top_matches = kept

        # Runtime fills observability fields (LLM was told to zero them).
        trace = tracker.trace
        report.total_latency_ms = trace.total_latency_ms
        report.estimated_cost_usd = trace.estimated_cost_usd

    return report


def _deterministic_report(
    tracker: TraceTracker,
    profile: StudentProfile,
    eligibility_results: List[Dict[str, Any]],
    reasoning_response: Any = None,
) -> ReadinessReport:
    """Degraded-mode report built purely in Python when structured output fails."""
    matches: List[ProgramMatch] = []
    for entry in eligibility_results:
        prog = entry["program"]
        elig = entry["eligibility"]
        sim = float(prog.get("similarity_score", 0.5))
        tier = _suggest_tier(entry, profile)
        base = 60.0 if tier == "Safe" else 50.0 if tier == "Target" else 35.0
        matches.append(
            ProgramMatch(
                program_id=prog["program_id"],
                university=prog["university"],
                program_name=prog["program_name"],
                country=prog["country"],
                readiness_tier=tier,
                match_score=max(1, min(100, int(base + sim * 30))),
                eligibility_warnings=elig["warnings"],
                profile_gaps=[
                    "Confirm GRE requirement status with the department"
                    if prog.get("gre_required") and not profile.gre_score
                    else "Strengthen research/project portfolio for this program"
                ],
                actionable_next_steps=[
                    f"Prepare application before deadline {prog['deadline']}",
                    "Contact the graduate admissions office to confirm document checklist",
                ],
            )
        )
    matches.sort(key=lambda m: m.match_score, reverse=True)

    analysis = str(getattr(reasoning_response, "content", ""))[:1500]
    summary = (
        f"{profile.name}, {profile.degree_background} with GPA {profile.gpa_10_scale}/10, "
        f"IELTS {profile.ielts_score or 'not taken'}, budget "
        f"${profile.budget_usd_per_year:,.0f}/yr. {analysis or 'Deterministic report mode (LLM structured output unavailable).'}"
    )
    safe = sum(1 for m in matches if m.readiness_tier == "Safe")
    target = sum(1 for m in matches if m.readiness_tier == "Target")
    reach = sum(1 for m in matches if m.readiness_tier == "Reach")
    return ReadinessReport(
        request_id=tracker.trace.request_id,
        student_summary=summary,
        top_matches=matches or [
            ProgramMatch(
                program_id="NONE",
                university="No programs retrieved",
                program_name="Ingest programs and retry",
                country="-",
                readiness_tier="Target",
                match_score=1,
                eligibility_warnings=["No candidates available"],
                profile_gaps=[],
                actionable_next_steps=["POST /ingest-programs then retry"],
            )
        ],
        overall_strategy=(
            f"Portfolio: {safe} safe, {target} target, {reach} reach programs. "
            "Prioritise early deadlines and complete missing test scores. "
            "(Deterministic fallback report — LLM structured output failed; see trace.)"
        ),
        total_latency_ms=0.0,
        estimated_cost_usd=0.0,
    )


async def run_pipeline(profile: StudentProfile) -> tuple[ReadinessReport, TraceTracker]:
    """Convenience wrapper: create tracker, run pipeline, finish trace."""
    tracker = TraceTracker(student_name=profile.name)
    t0 = time.perf_counter()
    try:
        report = await evaluate_profile(profile, tracker)
    except Exception as exc:  # noqa: BLE001 — always produce a trace
        tracker.log_error(f"pipeline failure: {type(exc).__name__}: {exc}")
        report = _deterministic_report(tracker, profile, [])
    elapsed = (time.perf_counter() - t0) * 1000
    trace = tracker.finish()
    report.total_latency_ms = round(max(trace.total_latency_ms, elapsed), 3)
    report.estimated_cost_usd = trace.estimated_cost_usd
    return report, tracker
