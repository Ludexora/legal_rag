import os
import shutil
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from time import perf_counter
from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field
from typing import Literal, Optional

from config import (
    API_BASE_URL, AUTH_HEADERS, SUMMARIZE_THRESHOLD,
    INDEX_DIR, INDEX_PATH, CHUNKS_PATH, BM25_CORPUS_PATH,
    CASELAW_INDEX_PATH, CASELAW_CHUNKS_PATH, CASELAW_BM25_PATH,
    ACT_INDEX_PATH, ACT_RECORDS_PATH,
)
from search import (
    embedder, store, caselaw_store, act_store,
    load_store, load_caselaw_store, load_act_store, require_store,
    build_act_store, hybrid_search,
)
from client import (
    check_api_token,
    fetch_law_with_context,
    create_session,
    update_session_title,
    store_chat,
    get_chats,
    clear_chats,
    fetch_chat_count,
    fetch_session_summary,
    fetch_unsummarized_chats,
    update_session_summary,
    mark_chats_summarized,
    get_history,
    run_summarize_job,
    refresh_act_statistics,
)
from llm import generate_answer, generate_discovery_answer, usage_log
from evidence import answer_from_hits
from intent import classify_intent, is_discovery_intent, is_structural_intent
from prompt_enhancer import is_harmful_query, needs_history, get_refusal_response
from discovery import run_discovery
from legal_structure import run_structural_query, format_structural_answer
from ingest import build_index
from ingest_caselaw import build_caselaw_index
from security import InMemoryRateLimitMiddleware, ServiceAuthMiddleware
import prompt_capture

API_TOKEN = os.getenv("API_TOKEN", "")
AUTH_HEADERS = {"Authorization": f"Bearer {API_TOKEN}"}

check_api_token()

is_production = os.getenv("APP_ENV", "local").lower() == "production"
app = FastAPI(docs_url=None if is_production else "/docs", redoc_url=None if is_production else "/redoc", openapi_url=None if is_production else "/openapi.json")
app.add_middleware(ServiceAuthMiddleware)
app.add_middleware(InMemoryRateLimitMiddleware, requests_per_minute=int(os.getenv("RAG_REQUESTS_PER_MINUTE", "60")))

if os.path.exists(INDEX_PATH):
    load_store()

load_caselaw_store()
load_act_store()


class HistoryTurn(BaseModel):
    user_message: str = Field(default="", max_length=3000)
    ai_response: str = Field(default="", max_length=100000)


class HistorySnapshot(BaseModel):
    use_history: Optional[bool] = None  # None: decide from the question, as a normal request does
    recent_chats: list[HistoryTurn] = Field(default_factory=list, max_length=50)
    summary: Optional[str] = Field(default=None, max_length=100000)


class Comparison(BaseModel):
    """Explicit re-run of a saved question in another mode (Prompt Analysis).

    The conversation history is the snapshot captured with the original answer, so both runs
    see the same history; the result is returned to Laravel and never stored by this service,
    so it cannot enter the conversation's own history.
    """
    history: HistorySnapshot


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=3000)
    context_mode: Literal["light", "advanced"] = "advanced"
    comparison: Optional[Comparison] = None


class SessionCreate(BaseModel):
    user_id: int = Field(gt=0)
    title: Optional[str] = Field(default=None, max_length=255)


class TitleUpdate(BaseModel):
    title: str = Field(min_length=1, max_length=255)


class ChatCreate(BaseModel):
    user_message: str = Field(min_length=1, max_length=3000)
    ai_response: str = Field(min_length=1, max_length=100000)


class SummaryUpdate(BaseModel):
    summary: str = Field(min_length=1, max_length=100000)


class MarkSummarized(BaseModel):
    chat_ids: list[int]


_rebuild_lock = threading.Lock()


def _backup_index_files(paths: list[str]) -> dict[str, str]:
    backups = {}
    for path in paths:
        if os.path.exists(path):
            backup = f"{path}.previous"
            shutil.copy2(path, backup)
            backups[path] = backup
    return backups


def _restore_index_files(paths: list[str], backups: dict[str, str]) -> None:
    for path in paths:
        backup = backups.get(path)
        if backup and os.path.exists(backup):
            os.replace(backup, path)
        elif os.path.exists(path):
            os.remove(path)


def _validate_index_set(index_path: str, pickle_paths: list[str]) -> None:
    import faiss
    import pickle

    index = faiss.read_index(index_path)
    if index.ntotal <= 0:
        raise ValueError("Rebuilt FAISS index is empty")
    for path in pickle_paths:
        with open(path, "rb") as handle:
            value = pickle.load(handle)
        if not value:
            raise ValueError(f"Rebuilt index data is empty: {os.path.basename(path)}")


def _activate_index_set(staged_paths: list[str], active_paths: list[str]) -> dict[str, str]:
    backups = _backup_index_files(active_paths)
    try:
        for staged, active in zip(staged_paths, active_paths, strict=True):
            os.replace(staged, active)
    except Exception:
        _restore_index_files(active_paths, backups)
        raise
    return backups


@app.get("/health/live", include_in_schema=False)
def liveness():
    return {"status": "ok"}


@app.get("/health/ready", include_in_schema=False)
def readiness():
    if not store:
        raise HTTPException(status_code=503, detail="Statute index is not loaded")
    return {"status": "ready", "statutes": True, "caselaw": bool(caselaw_store), "act_metadata": bool(act_store)}


# ── Session management ──────────────────────────────────────────────────────

@app.post("/sessions")
def create_session_endpoint(body: SessionCreate):
    result = create_session(body.model_dump(exclude_none=True))
    if not result:
        raise HTTPException(status_code=502, detail="Failed to create session")
    return result


@app.patch("/sessions/{session_id}/title")
def update_title(session_id: str, body: TitleUpdate):
    result = update_session_title(session_id, body.title)
    return result


# ── AI ask ──────────────────────────────────────────────────────────────────

_io_executor = ThreadPoolExecutor(max_workers=4)


def _post_answer(session_id: str, user_message: str, answer: str, metadata: dict) -> None:
    """Background: persist chat then trigger summarisation if threshold reached."""
    store_chat(session_id, user_message, answer, metadata)
    count = fetch_chat_count(session_id)
    if count is not None and count >= SUMMARIZE_THRESHOLD:
        run_summarize_job(session_id)


@app.post("/sessions/{session_id}/ask")
def session_ask(session_id: str, question: Question, background_tasks: BackgroundTasks):
    start = perf_counter()
    calls = []
    token = usage_log.set(calls)
    capture_token = prompt_capture.start()
    try:
        result = _answer_question(session_id, question)
        diagnostics = result.setdefault("diagnostics", {"executed_mode": None, "status": result["intent"]})
        diagnostics["total_ms"] = round((perf_counter() - start) * 1000, 2)
        prompt_messages, prompt_metadata = prompt_capture.build(question.question, question.context_mode, result)
    finally:
        prompt_capture.capture_log.reset(capture_token)
        usage_log.reset(token)
    diagnostics.setdefault("context_items", len(result.get("full_laws", [])))
    diagnostics["provider_calls"] = calls
    for field in ("input_tokens", "output_tokens"):
        diagnostics[field] = sum(call[field] for call in calls) if calls and all(
            call[field] is not None for call in calls
        ) else None
    # input/output_tokens are provider-reported (all LLM calls, including intent classification);
    # estimated_legal_context_tokens is a local estimate and is labelled as such.
    diagnostics["token_source"] = "provider" if diagnostics["input_tokens"] is not None else "unavailable"
    if prompt_metadata.get("provider_usage"):
        prompt_metadata["provider_usage"].update(
            all_calls_input_tokens=diagnostics["input_tokens"], all_calls_output_tokens=diagnostics["output_tokens"])
    record = {
        "context_mode": question.context_mode,
        "context_status": diagnostics["status"],
        "context_details": {"sources": result["full_laws"], "diagnostics": diagnostics},
        "llm_prompt_messages": prompt_messages,
        "prompt_metadata": prompt_metadata,
    }
    if question.comparison:
        # Returned only to the authenticated chat backend, which stores it as a comparison run.
        return {**result, "comparison_record": record}
    background_tasks.add_task(_post_answer, session_id, question.question, result["answer"], record)
    return result


def _answer_question(session_id, question):
    require_store()

    if is_harmful_query(question.question):
        refusal = get_refusal_response()
        return {"answer": refusal, "intent": "harmful", "full_laws": [], "context_mode": question.context_mode,
                "diagnostics": {"route": "refusal", "executed_mode": question.context_mode, "status": "refused"}}

    with prompt_capture.purpose("intent_classification"):
        intent = classify_intent(question.question)

    # Routing is the same in both modes except for the structural route below.
    #  - structural: deterministic counts/lists computed from the legal database (MySQL via
    #    legal_admin). That is database access beyond retrieval, so it is Advanced-only; in Light
    #    these questions use the standard chunk pipeline.
    #  - discovery: act-level vector index only (no database expansion), so it runs in both modes.
    # diagnostics.route records which path ran, so mode comparisons can separate routing
    # differences from evidence differences.
    if question.context_mode == "advanced" and is_structural_intent(intent):
        # ── Structural pipeline (count / list WITHIN a named Act) ───────────
        start = perf_counter()
        structural_result = run_structural_query(question.question, intent)
        answer = format_structural_answer(structural_result)

        return {
            "answer":  answer,
            "intent":  intent,
            "context_mode": question.context_mode,
            "diagnostics": {"route": "structural", "executed_mode": "advanced", "status": "structural",
                            "expansion_ms": round((perf_counter() - start) * 1000, 2)},
            "full_laws": [
                {
                    "source":      "structural",
                    "type":        "STRUCTURAL_RESULT",
                    "act_id":      structural_result.act_id,
                    "act":         structural_result.act_title,
                    "short_title": structural_result.short_title,
                    "node_type":   structural_result.node_type,
                    "count":       structural_result.count,
                    "message":     structural_result.message,
                }
            ] if structural_result.found else [],
        }

    if is_discovery_intent(intent) and act_store:
        # ── Discovery pipeline (count / list) ──────────────────────────────
        start = perf_counter()
        discovery_result = run_discovery(question.question, intent)
        retrieval_ms = round((perf_counter() - start) * 1000, 2)
        start = perf_counter()
        try:
            answer, sources, prompt_metrics = generate_discovery_answer(question.question, discovery_result)
        except Exception as e:
            raise HTTPException(status_code=503, detail="Could not generate a discovery answer") from e
        return {
            "answer":    answer,
            "intent":    intent,
            "context_mode": question.context_mode,
            "full_laws": sources,
            "context_items": len(sources),
            "diagnostics": {
                "route": "discovery",
                "executed_mode": question.context_mode,
                "status": "reduced" if prompt_metrics["omitted_sources"] else "discovery",
                "retrieval_ms": retrieval_ms,
                "generation_ms": round((perf_counter() - start) * 1000, 2),
                **prompt_metrics,
            },
        }

    # ── Standard explanation pipeline ──────────────────────────────────────
    snapshot = question.comparison.history if question.comparison else None
    use_history = snapshot.use_history if snapshot and snapshot.use_history is not None \
        else needs_history(question.question)

    f_summary = _io_executor.submit(copy_context().run, fetch_session_summary, session_id) \
        if use_history and not snapshot else None
    f_chats = _io_executor.submit(copy_context().run, fetch_unsummarized_chats, session_id) \
        if use_history and not snapshot else None
    if snapshot:
        recent_chats = [turn.model_dump() for turn in snapshot.recent_chats] if use_history else None
    else:
        recent_chats = f_chats.result() if f_chats else None
    # A follow-up ("what about the exception?") is retrieved together with the previous user
    # question, so the evidence is fetched fresh for the selected mode instead of being
    # borrowed from an earlier answer.
    previous = (recent_chats or [{}])[-1].get("user_message") if recent_chats else None
    retrieval_query = f"{previous}\n{question.question}" if previous else question.question
    start = perf_counter()
    matched = hybrid_search(retrieval_query)
    retrieval_ms = round((perf_counter() - start) * 1000, 2)
    summary = (snapshot.summary if use_history else None) if snapshot else (f_summary.result() if f_summary else None)
    prompt_capture.note("retrieved_chunks", matched)
    prompt_capture.note("history_snapshot", {
        "use_history": use_history,
        "recent_chats": [{"user_message": c.get("user_message", ""), "ai_response": c.get("ai_response", "")}
                         for c in recent_chats or []],
        "summary": summary,
        "source": "comparison_snapshot" if snapshot else "live",
    })

    try:
        result = answer_from_hits(question.question, question.context_mode, matched, fetch_law_with_context,
                                  generate_answer, summary, recent_chats)
    except Exception as e:
        raise HTTPException(status_code=503, detail="Could not generate an answer") from e
    result["intent"] = intent
    result["diagnostics"]["retrieval_ms"] = retrieval_ms
    result["diagnostics"]["retrieval_used_history"] = bool(previous)
    return result


# ── Chat CRUD ───────────────────────────────────────────────────────────────

@app.post("/sessions/{session_id}/chats")
def create_chat(session_id: str, body: ChatCreate):
    store_chat(session_id, body.user_message, body.ai_response)
    return {"status": "created"}


@app.get("/sessions/{session_id}/chats")
def list_chats(session_id: str):
    chats = get_chats(session_id)
    return {"session_id": session_id, "chats": chats}


@app.delete("/sessions/{session_id}/chats")
def delete_chats(session_id: str):
    clear_chats(session_id)
    return {"status": "cleared"}


@app.get("/sessions/{session_id}/count")
def session_chat_count(session_id: str):
    count = fetch_chat_count(session_id)
    if count is None:
        raise HTTPException(status_code=502, detail="Failed to fetch chat count")
    return {"session_id": session_id, "count": count}


# ── Summary ─────────────────────────────────────────────────────────────────

@app.get("/sessions/{session_id}/summary")
def get_summary(session_id: str):
    summary = fetch_session_summary(session_id)
    return {"session_id": session_id, "summary": summary}


@app.patch("/sessions/{session_id}/summary")
def patch_summary(session_id: str, body: SummaryUpdate):
    update_session_summary(session_id, body.summary)
    return {"status": "updated"}


# ── Mark summarized ─────────────────────────────────────────────────────────

@app.patch("/mark-summarized")
def mark_summarized(body: MarkSummarized):
    mark_chats_summarized(body.chat_ids)
    return {"status": "marked"}


# ── History ─────────────────────────────────────────────────────────────────

@app.get("/history/{user_id}")
def user_history(user_id: str):
    sessions = get_history(user_id)
    return {"user_id": user_id, "sessions": sessions}


# ── Admin ────────────────────────────────────────────────────────────────────

@app.post("/vectordb/rebuild-statutes")
def rebuild_statutes():
    """Rebuild only the statute FAISS index. Does not touch case laws or act metadata."""
    if not _rebuild_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="An index rebuild is already running")
    paths = [INDEX_PATH, CHUNKS_PATH, BM25_CORPUS_PATH]
    staging_dir = tempfile.mkdtemp(prefix=".statutes-", dir=INDEX_DIR)
    staged = [os.path.join(staging_dir, os.path.basename(path)) for path in paths]
    backups = {}
    activated = False
    try:
        result = build_index(API_BASE_URL, embedder, auth_headers=AUTH_HEADERS, build_act_metadata=False, output_paths=tuple(staged))
        _validate_index_set(staged[0], staged[1:])
        backups = _activate_index_set(staged, paths)
        activated = True
        load_store()
        return {"status": "rebuilt", "statute_chunks": result.get("chunks_indexed", 0)}
    except Exception:
        if activated:
            _restore_index_files(paths, backups)
            load_store()
        raise
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)
        _rebuild_lock.release()


@app.post("/vectordb/rebuild-caselaws")
def rebuild_caselaw_vectordb():
    """Rebuild only the case law index without touching statute or act-metadata indexes."""
    if not _rebuild_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="An index rebuild is already running")
    paths = [CASELAW_INDEX_PATH, CASELAW_CHUNKS_PATH, CASELAW_BM25_PATH]
    staging_dir = tempfile.mkdtemp(prefix=".caselaw-", dir=INDEX_DIR)
    staged = [os.path.join(staging_dir, os.path.basename(path)) for path in paths]
    backups = {}
    activated = False
    try:
        result = build_caselaw_index(API_BASE_URL, embedder, auth_headers=AUTH_HEADERS, output_paths=tuple(staged))
        _validate_index_set(staged[0], staged[1:])
        backups = _activate_index_set(staged, paths)
        activated = True
        load_caselaw_store()
        return {"status": "rebuilt", "caselaw_chunks": result.get("chunks_indexed", 0)}
    except Exception:
        if activated:
            _restore_index_files(paths, backups)
            load_caselaw_store()
        raise
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)
        _rebuild_lock.release()


@app.post("/vectordb/warm-structure-cache")
def warm_structure_cache():
    """
    Trigger legal_admin to (re)compute act_statistics for every active act.
    Call this after a vectordb rebuild to pre-warm the structural query cache.
    """
    from client import search_acts_by_title
    import requests as _req

    # Fetch all active acts from legal_admin then refresh each
    try:
        from config import API_BASE_URL, AUTH_HEADERS as _hdrs
        resp = _req.get(f"{API_BASE_URL}/api/v1/acts", headers=_hdrs, timeout=30)
        resp.raise_for_status()
        acts = resp.json()
    except Exception as e:
        return {"status": "error", "detail": str(e)}

    refreshed = 0
    for act in acts:
        result = refresh_act_statistics(act["act_id"])
        if result:
            refreshed += 1

    return {"status": "warmed", "acts_refreshed": refreshed}


@app.post("/vectordb/rebuild-act-metadata")
def rebuild_act_metadata():
    """
    Regenerate AI metadata for all acts and rebuild only the act-level FAISS index.
    Does not touch the statute or case-law indexes.
    """
    if not _rebuild_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="An index rebuild is already running")
    paths = [ACT_INDEX_PATH, ACT_RECORDS_PATH]
    staging_dir = tempfile.mkdtemp(prefix=".metadata-", dir=INDEX_DIR)
    staged = [os.path.join(staging_dir, os.path.basename(path)) for path in paths]
    backups = {}
    activated = False
    try:
        from metadata_gen import generate_and_store_all, fetch_all_metadata
        count = generate_and_store_all(skip_existing=False)
        records = fetch_all_metadata()
        build_act_store(records, index_path=staged[0], records_path=staged[1], activate=False)
        _validate_index_set(staged[0], staged[1:])
        backups = _activate_index_set(staged, paths)
        activated = True
        load_act_store()
        return {"status": "rebuilt", "acts_generated": count, "acts_indexed": len(act_store.get("records", []))}
    except Exception:
        if activated:
            _restore_index_files(paths, backups)
            load_act_store()
        raise
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)
        _rebuild_lock.release()
