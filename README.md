<div align="center">

# AdmissionsAgent-Eval

### AI-Powered Global Admissions & Profile Readiness Platform

**Know exactly where you stand — before you apply.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-admissionsagent.onrender.com-5b8cff?style=for-the-badge&logo=render)](https://admissions-readiness-agent.onrender.com)
[![API Docs](https://img.shields.io/badge/API%20Docs-Swagger%20UI-85ea2d?style=for-the-badge&logo=swagger)](https://admissions-readiness-agent.onrender.com/docs)
[![Python](https://img.shields.io/badge/Python-3.10+-3776ab?style=for-the-badge&logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com)
</div>

---

## What It Does

AdmissionsAgent-Eval analyzes a graduate applicant's academic profile against a curated database of 12 top-tier M.Sc./M.S. programs across the **US, UK, Germany, Canada, Singapore, and Switzerland** — and returns a ranked readiness report in under 60 seconds.

Every recommendation is backed by **deterministic eligibility verification** (Python arithmetic, never LLM guesswork) and **semantic program matching** (ChromaDB + MiniLM embeddings). The system tells you not just where you can apply, but exactly what's holding you back and what to do about it — with concrete, deadline-aware next steps.

---

## Core Capabilities

| Capability | Detail |
|---|---|
| **Profile Readiness Scoring** | Ranked program matches scored 1–100 with Safe / Target / Reach tiers |
| **Deterministic Eligibility** | GPA, IELTS, budget, and deadline checks in pure Python — zero math hallucinations |
| **Semantic Program Retrieval** | ChromaDB vector search over 12 programs across 6 countries |
| **LLM Synthesis** | Groq `gpt-oss-20b` generates narrative gaps, next steps, and application strategy |
| **Model Fallback** | Automatic `gpt-oss-20b → gpt-oss-120b` failover on rate-limit or timeout |
| **Hallucination Guard** | Post-generation program ID validator — invented universities never reach the client |
| **Step-Level Observability** | Per-request latency (ms), token counts, estimated cost, and failure events in JSONL |
| **LLM-as-Judge Evals** | Automated 5-profile evaluation suite scoring Groundedness, Eligibility Accuracy, Actionability (1–5) |

---

## Live Eval Results

> Scored by an independent Groq `gpt-oss-120b` judge against ground-truth retrieved context.

| Dimension | Score |
|---|---|
| Groundedness | **4.8 / 5** |
| Eligibility Accuracy | **4.6 / 5** |
| Actionability | **4.0 / 5** |
| **Overall** | **4.47 / 5** |

| Metric | Value |
|---|---|
| p95 Latency | ~232 s (cold MiniLM load) / ~78–104 s warm |
| Mean Latency | ~110 s |
| Total Tokens (5 profiles) | 24,327 |
| Total Cost (5 profiles) | $0.0018 |
| Fallback Events | 24 (all absorbed by retry + model fallback) |

---

## Programs Database

| University | Program | Country | Min GPA | Tuition / yr |
|---|---|---|---|---|
| Carnegie Mellon University | M.S. in AI and Innovation | USA | 8.5 | $58,000 |
| ETH Zurich | M.Sc. CS (Data Science track) | Switzerland | 8.5 | $1,500 |
| Imperial College London | MSc Artificial Intelligence | UK | 8.5 | $42,000 |
| University of Edinburgh | MSc Artificial Intelligence | UK | 8.0 | $38,000 |
| Georgia Institute of Technology | M.S. in Computer Science | USA | 8.0 | $28,000 |
| University of Toronto | M.Sc. in Data Science | Canada | 8.0 | $24,000 |
| National University of Singapore | Master of Computing | Singapore | 7.5 | $26,000 |
| University of British Columbia | Master of Data Science | Canada | 7.5 | $30,000 |
| Nanyang Technological University | MSc in Artificial Intelligence | Singapore | 7.5 | $25,000 |
| UMass Amherst | M.S. CS (Data Science) | USA | 7.5 | $33,000 |
| Technical University of Munich | M.Sc. AI and Data Science | Germany | 7.5 | $350 |
| TU Darmstadt | M.Sc. AI & Data Science | Germany | 7.0 | $350 |

---

## API

```
GET  /           → Dashboard UI
GET  /health     → Service status + active models
POST /ingest-programs   → Load programs into ChromaDB
POST /evaluate-profile  → Run full traced pipeline → ReadinessReport
GET  /traces     → Live latency / token / cost / error stats
```

**Example request:**

```bash
curl -X POST https://admissions-readiness-agent.onrender.com/evaluate-profile \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Priya Menon",
    "degree_background": "B.Tech CS, IIIT Hyderabad",
    "gpa_10_scale": 8.8,
    "ielts_score": 7.5,
    "gre_score": 332,
    "budget_usd_per_year": 60000,
    "target_countries": ["USA", "UK", "Switzerland"],
    "research_and_projects": "First-author ACL paper on low-resource NLP; MSR India intern."
  }'
```

**Response shape:**

```json
{
  "request_id": "b79d3d51ec34",
  "student_summary": "...",
  "top_matches": [
    {
      "program_id": "CMU-MS-AI",
      "university": "Carnegie Mellon University",
      "readiness_tier": "Target",
      "match_score": 92,
      "eligibility_warnings": [],
      "profile_gaps": ["Typical cohort has 2+ conference papers"],
      "actionable_next_steps": ["Submit by 2026-12-01 — only 29 days away"]
    }
  ],
  "overall_strategy": "...",
  "total_latency_ms": 70841,
  "estimated_cost_usd": 0.000372
}
```

---

## Observability Architecture

Every `/evaluate-profile` request produces one structured trace line in `logs/traces.jsonl`:

```
retrieval_ms  →  agent_reasoning_ms  →  structured_parsing_ms
   ~300 ms          ~9,000 ms              ~47,000 ms
```

Each trace records:
- Per-step duration (ms) and status (`ok` / `error` / `fallback`)
- Prompt + completion token counts from Groq response metadata
- Estimated USD cost (configurable per-1M pricing)
- Model fallback events and structured error messages
- Request ID, student name, UTC timestamp

The `/traces` endpoint exposes live aggregate stats (p50/p95 latency, total tokens, total cost, error and fallback counts) alongside the 20 most recent traces — visible in the dashboard telemetry panel in real time.

---

## Anti-Hallucination Design

The LLM never computes eligibility. `check_hard_eligibility` is a Python `@tool` that performs exact arithmetic:

- GPA vs. program minimum → margin + warning if below
- IELTS band vs. required minimum → margin + warning
- Annual budget vs. tuition → margin + warning
- Deadline → days remaining, overdue flag

The computed verdicts are injected into the LLM's context and the system prompt forces tier compliance: `hard_eligible = false` → tier must be `Reach`. After generation, a post-processing guard drops any `program_id` not present in the retrieved context — invented universities cannot reach the response.

---

## Tech Stack

```
FastAPI 0.115        — async REST API
LangChain 0.3        — LLM orchestration, tool-calling, structured output
Groq                 — gpt-oss-20b (primary) → gpt-oss-120b (fallback)
ChromaDB 1.x         — persistent vector store (Rust bindings, no C++ compiler needed)
HuggingFace MiniLM   — sentence-transformers/all-MiniLM-L6-v2 (local, free)
Pydantic v2          — end-to-end schema validation
Render               — native Python deployment (no Docker)
```

---

## Self-Hosting

```bash
git clone https://github.com/niteshiiitl/admissions-readiness-agent
cd admissions-readiness-agent
python -m venv .venv && source .venv/Scripts/activate   # Windows Git Bash
pip install -r requirements.txt
cp .env.example .env   # add GROQ_API_KEY
uvicorn api:app --reload --port 8000
```

Open `http://localhost:8000` — the dashboard loads, MiniLM downloads once (~90 MB), programs auto-ingest on first evaluation.

```bash
# Run the LLM-as-judge evaluation suite
python -m evals.llm_judge
```

---

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | — | Required. Get one at console.groq.com/keys |
| `GROQ_PRIMARY_MODEL` | `openai/gpt-oss-20b` | Primary inference model |
| `GROQ_FALLBACK_MODEL` | `openai/gpt-oss-120b` | Automatic failover target |
| `JUDGE_MODEL` | `openai/gpt-oss-120b` | Independent judge for evals |
| `LLM_TIMEOUT_SECONDS` | `60` | Per-attempt timeout |
| `LLM_MAX_RETRIES` | `2` | Retries before fallback |
| `COST_PER_1M_INPUT_TOKENS` | `0.05` | Cost estimation (update to Groq current pricing) |

---

<div align="center">

Built with FastAPI · LangChain · Groq · ChromaDB · HuggingFace

</div>
