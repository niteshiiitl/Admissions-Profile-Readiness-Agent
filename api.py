"""AdmissionsAgent-Eval — FastAPI application.

Endpoints:
  GET  /health            — liveness probe
  POST /ingest-programs   — load data/programs.json into ChromaDB
  POST /evaluate-profile  — run the full traced agent pipeline
  GET  /traces            — recent latency / token / cost / error stats
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from core.agent import run_pipeline
from core.retrieval import ensure_ingested, ingest_programs
from core.schemas import ReadinessReport, StudentProfile
from core.telemetry import get_recent_traces, get_trace_stats

app = FastAPI(
    title="AdmissionsAgent-Eval",
    description=(
        "Production-ready AI global admissions and profile-readiness agent "
        "with step-level observability (latency, token/cost tracking, failure tracing) "
        "and automated LLM-as-judge evaluations."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
async def dashboard() -> FileResponse:
    """Serve the one-page evaluation dashboard."""
    return FileResponse(_STATIC_DIR / "index.html")


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: str
    version: str
    chroma_ready: bool
    primary_model: str
    fallback_model: str


class IngestResponse(BaseModel):
    status: str
    message: str
    ingested_count: int
    collection: str
    vector_store_path: str
    program_ids: List[str]
    duration_ms: float


class TracesResponse(BaseModel):
    stats: Dict[str, Any]
    recent_traces: List[Dict[str, Any]]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, summary="Liveness probe")
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        version="1.0.0",
        chroma_ready=ensure_ingested(),
        primary_model=os.getenv("GROQ_PRIMARY_MODEL", "openai/gpt-oss-20b"),
        fallback_model=os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-120b"),
    )


@app.post(
    "/ingest-programs",
    response_model=IngestResponse,
    status_code=status.HTTP_200_OK,
    summary="Ingest / re-ingest data/programs.json into ChromaDB",
)
async def ingest_programs_endpoint() -> IngestResponse:
    """Load programs.json into the persistent ChromaDB vector store.

    Safe to call multiple times — rebuilds the collection from scratch each time.
    """
    t0 = time.perf_counter()
    try:
        result = ingest_programs()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ingest failed: {type(exc).__name__}: {exc}",
        ) from exc
    duration = round((time.perf_counter() - t0) * 1000, 3)
    return IngestResponse(
        status="ok",
        message=f"Successfully ingested {result['ingested_count']} programs.",
        ingested_count=result["ingested_count"],
        collection=result["collection"],
        vector_store_path=result["vector_store_path"],
        program_ids=result["program_ids"],
        duration_ms=duration,
    )


@app.post(
    "/evaluate-profile",
    response_model=ReadinessReport,
    status_code=status.HTTP_200_OK,
    summary="Evaluate a student profile and return a ReadinessReport",
)
async def evaluate_profile(profile: StudentProfile) -> ReadinessReport:
    """Run the full three-step traced pipeline:

    1. Semantic retrieval (ChromaDB)
    2. Tool-calling agent reasoning (Groq LLM with primary→fallback)
    3. Structured output parsing (Pydantic ReadinessReport)

    Every request is recorded as a JSON line in logs/traces.jsonl.
    """
    if not ensure_ingested():
        # Auto-ingest on first call rather than forcing the client to call /ingest first.
        try:
            ingest_programs()
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    f"ChromaDB is not ready and auto-ingest failed: {exc}. "
                    "POST /ingest-programs first."
                ),
            ) from exc

    try:
        report, _tracker = await run_pipeline(profile)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Pipeline error: {type(exc).__name__}: {str(exc)[:600]}",
        ) from exc

    return report


@app.get(
    "/traces",
    response_model=TracesResponse,
    summary="Recent request traces with latency, token usage, and errors",
)
async def traces(
    limit: int = Query(default=20, ge=1, le=200, description="Max traces to return"),
) -> TracesResponse:
    """Return aggregate stats and the most recent request traces from logs/traces.jsonl.

    Stats include p50/p95 latency, total token usage, estimated cost,
    error count, and fallback event count across all historical traces.
    """
    return TracesResponse(
        stats=get_trace_stats(),
        recent_traces=get_recent_traces(limit=limit),
    )
