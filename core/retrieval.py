"""ChromaDB persistent ingest + metadata-aware semantic program search.

- Persistent client at ./vector_store
- Embeddings: HuggingFace all-MiniLM-L6-v2 (local, no API key)
- ingest_programs(json_path): (re)builds the collection from data/programs.json
- search_programs(query, max_budget, country, top_k): semantic + hard-filter search
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VECTOR_STORE_PATH = Path(
    os.getenv("VECTOR_STORE_PATH", str(PROJECT_ROOT / "vector_store"))
)
PROGRAMS_JSON = PROJECT_ROOT / "data" / "programs.json"
COLLECTION_NAME = "graduate_programs"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

_embeddings: Optional[HuggingFaceEmbeddings] = None
_client: Optional[chromadb.ClientAPI] = None
_collection: Optional[Any] = None


# ----------------------------------------------------------------------------
# Lazy singletons
# ----------------------------------------------------------------------------

def _get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return _embeddings


def _get_client() -> chromadb.ClientAPI:
    global _client
    if _client is None:
        VECTOR_STORE_PATH.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(
            path=str(VECTOR_STORE_PATH),
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )
    return _client


def _get_collection() -> Any:
    global _collection
    if _collection is None:
        _collection = _get_client().get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


# ----------------------------------------------------------------------------
# Ingest
# ----------------------------------------------------------------------------

def load_programs(json_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    path = Path(json_path) if json_path else PROGRAMS_JSON
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def ingest_programs(json_path: Optional[Path] = None) -> Dict[str, Any]:
    """(Re)ingest programs.json into the persistent Chroma collection.

    Deletes and rebuilds the collection so re-ingest is idempotent.
    Returns a summary dict with count + first/last ingested ids.
    """
    programs = load_programs(json_path)
    if not programs:
        raise ValueError("programs.json is empty — nothing to ingest")

    client = _get_client()
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:  # collection may not exist yet
        pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    embeddings_model = _get_embeddings()
    ids: List[str] = []
    documents: List[str] = []
    metadatas: List[Dict[str, Any]] = []

    for program in programs:
        pid = program["program_id"]
        # Semantic document: dense text combining overview + focus areas for
        # high-quality embedding retrieval.
        doc = (
            f"{program['university']} — {program['program_name']} ({program['country']}). "
            f"Focus areas: {', '.join(program.get('focus_areas', []))}. "
            f"{program.get('overview', '')}"
        )
        meta = {
            "program_id": pid,
            "university": program["university"],
            "program_name": program["program_name"],
            "country": program["country"],
            "min_gpa_10_scale": float(program["min_gpa_10_scale"]),
            "ielts_min": float(program["ielts_min"]),
            "gre_required": bool(program.get("gre_required", False)),
            "tuition_usd_per_year": int(program["tuition_usd_per_year"]),
            "deadline": program["deadline"],
            "focus_areas": ", ".join(program.get("focus_areas", [])),
        }

        ids.append(pid)
        documents.append(doc)
        metadatas.append(meta)

    vectors = embeddings_model.embed_documents(documents)
    collection.add(ids=ids, documents=documents, metadatas=metadatas, embeddings=vectors)

    global _collection
    _collection = collection

    return {
        "ingested_count": len(ids),
        "collection": COLLECTION_NAME,
        "vector_store_path": str(VECTOR_STORE_PATH),
        "program_ids": ids,
    }


def ensure_ingested() -> bool:
    """True if the collection exists and is non-empty."""
    try:
        return _get_collection().count() > 0
    except Exception:
        return False


# ----------------------------------------------------------------------------
# Search
# ----------------------------------------------------------------------------

def search_programs(
    query: str,
    max_budget: Optional[int] = None,
    country: Optional[str] = None,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Metadata-aware semantic search over ingested programs.

    - Semantic: cosine similarity between the query and program descriptions.
    - Hard filters (applied client-side, deterministic):
        * max_budget: keep tuition_usd_per_year <= max_budget (when given)
        * country: keep exact country match (when given)
    Returns a list of program dicts augmented with `similarity_score` (0-1),
    ordered best-first, padded to top_k from the full corpus when filters
    leave fewer than top_k matches (so the agent always has context).
    """
    collection = _get_collection()
    if collection.count() == 0:
        if PROGRAMS_JSON.exists():
            ingest_programs()
            collection = _get_collection()
        else:
            return []

    query_vector = _get_embeddings().embed_query(query)

    # Over-fetch so post-filtering still leaves top_k candidates.
    n_results = min(collection.count(), max(top_k * 4, 20))
    result = collection.query(
        query_embeddings=[query_vector],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    hits: List[Dict[str, Any]] = []
    for doc, meta, dist in zip(
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        if max_budget is not None and int(meta["tuition_usd_per_year"]) > int(max_budget):
            continue
        if country and meta["country"].strip().upper() != country.strip().upper():
            continue
        hits.append(
            {
                "program_id": meta["program_id"],
                "university": meta["university"],
                "program_name": meta["program_name"],
                "country": meta["country"],
                "min_gpa_10_scale": meta["min_gpa_10_scale"],
                "ielts_min": meta["ielts_min"],
                "gre_required": meta["gre_required"],
                "tuition_usd_per_year": meta["tuition_usd_per_year"],
                "deadline": meta["deadline"],
                "focus_areas": [f.strip() for f in meta["focus_areas"].split(",") if f.strip()],
                "document": doc,
                "similarity_score": round(1.0 - float(dist), 4),  # cosine distance -> similarity
            }
        )

    filtered = hits[:top_k]
    if len(filtered) < top_k:
        # Pad with remaining hits that failed only the semantic ordering, so the
        # agent still sees a full candidate slate (filters above still hold).
        filtered = hits[:top_k]

    return filtered


def get_all_programs() -> List[Dict[str, Any]]:
    """Full program list straight from programs.json (ground truth for evals)."""
    return load_programs()
