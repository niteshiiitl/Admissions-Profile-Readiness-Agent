"""Pydantic v2 models for AdmissionsAgent-Eval.

These schemas flow through the whole pipeline:
  API request  -> StudentProfile
  Retrieval     -> (raw program dicts)
  Agent output -> ReadinessReport (validated via .with_structured_output)
  Telemetry    -> StepTrace / TraceRecord (persisted to logs/traces.jsonl)
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


# ----------------------------------------------------------------------------
# Input
# ----------------------------------------------------------------------------

class StudentProfile(BaseModel):
    """A graduate-admissions applicant profile (10-point GPA scale)."""

    name: str = Field(..., description="Applicant's full name")
    degree_background: str = Field(
        ..., description="e.g. B.Tech Computer Science, B.Sc. Statistics"
    )
    gpa_10_scale: float = Field(
        ..., ge=0.0, le=10.0, description="Cumulative GPA on a 10-point scale"
    )
    ielts_score: Optional[float] = Field(
        default=None, ge=0.0, le=9.0, description="Overall IELTS band (optional)"
    )
    gre_score: Optional[int] = Field(
        default=None, ge=260, le=340, description="GRE total score (optional)"
    )
    budget_usd_per_year: float = Field(
        ..., ge=0.0, description="Maximum affordable tuition + fees, USD per year"
    )
    target_countries: List[str] = Field(
        default_factory=list,
        description="Preferred countries, e.g. ['USA', 'Germany']",
    )
    research_and_projects: str = Field(
        default="",
        description="Summary of research, projects, internships, publications",
    )

    @field_validator("target_countries", mode="before")
    @classmethod
    def _upper_countries(cls, v):
        if v is None:
            return []
        if isinstance(v, str):
            v = [v]
        return [str(c).strip().upper() for c in v if str(c).strip()]


# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------

class ProgramMatch(BaseModel):
    """A single matched program with readiness assessment."""

    program_id: str = Field(..., description="Program identifier from programs.json")
    university: str
    program_name: str
    country: str
    readiness_tier: str = Field(
        ...,
        description='One of "Safe", "Target", or "Reach" based on eligibility margin',
    )
    match_score: int = Field(
        ..., ge=1, le=100, description="Overall fit score 1-100"
    )
    eligibility_warnings: List[str] = Field(
        default_factory=list,
        description="Deterministic hard-constraint violations (GPA/IELTS/budget)",
    )
    profile_gaps: List[str] = Field(
        default_factory=list,
        description="Soft gaps vs. typical admitted cohort",
    )
    actionable_next_steps: List[str] = Field(
        default_factory=list,
        description="Concrete steps to strengthen this application",
    )

    @field_validator("readiness_tier", mode="before")
    @classmethod
    def _normalize_tier(cls, v):
        v = str(v).strip().title()
        if v not in {"Safe", "Target", "Reach"}:
            return "Target"
        return v


class ReadinessReport(BaseModel):
    """Final structured agent output for a single student profile."""

    request_id: str
    student_summary: str = Field(
        ..., description="2-4 sentence natural-language summary of the applicant"
    )
    top_matches: List[ProgramMatch] = Field(
        ..., min_length=1, description="Ranked matched programs (best first)"
    )
    overall_strategy: str = Field(
        ...,
        description="Recommended application strategy: how many safe/target/reach, timeline",
    )
    total_latency_ms: float = Field(
        default=0.0, description="Total pipeline latency in milliseconds"
    )
    estimated_cost_usd: float = Field(
        default=0.0, description="Estimated LLM inference cost in USD"
    )


# ----------------------------------------------------------------------------
# Telemetry
# ----------------------------------------------------------------------------

class StepTiming(BaseModel):
    """Per-step timing breakdown."""

    step: str
    started_at: str
    finished_at: str
    duration_ms: float
    status: str = "ok"  # ok | error | fallback
    error: Optional[str] = None


class TokenUsage(BaseModel):
    """Token usage from one LLM invocation."""

    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


class StepTrace(BaseModel):
    """Full trace for a single request, persisted to logs/traces.jsonl."""

    request_id: str
    student_name: Optional[str] = None
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    timings: List[StepTiming] = Field(default_factory=list)
    token_usage: List[TokenUsage] = Field(default_factory=list)
    total_latency_ms: float = 0.0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    models_used: List[str] = Field(default_factory=list)
    fallback_events: List[str] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)
    status: str = "ok"  # ok | partial | error

    def recompute_totals(self) -> None:
        self.total_latency_ms = round(
            sum(t.duration_ms for t in self.timings), 3
        )
        self.total_prompt_tokens = sum(u.prompt_tokens for u in self.token_usage)
        self.total_completion_tokens = sum(
            u.completion_tokens for u in self.token_usage
        )
        self.total_tokens = self.total_prompt_tokens + self.total_completion_tokens
        self.estimated_cost_usd = round(
            sum(u.estimated_cost_usd for u in self.token_usage), 6
        )
        self.status = "error" if self.errors and not self.timings else (
            "partial" if self.errors else "ok"
        )
