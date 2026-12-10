"""Capture of the exact LLM requests made while answering one question.

llm.llm_call records every provider request (the message list exactly as handed to the
provider client) into a per-request ContextVar. build() turns that into two JSON documents
that Laravel stores on the chat row:

  llm_prompt_messages – the exact messages of the answer call (plus auxiliary calls such as
                        intent classification), or a marker explaining why they are absent;
  prompt_metadata     – structured sections (system / history / evidence / question),
                        retrieved chunks, modes, model, token counts and timings.

RAG_PROMPT_LOGGING: full (default) | metadata (no prompt or evidence text) | off.
RAG_PROMPT_LOG_MAX_BYTES caps the stored size; oversize captures are reduced to metadata and
marked "omitted_size_limit" rather than truncated silently.
"""
import json
import os
import re
from contextvars import ContextVar

capture_log = ContextVar("prompt_capture", default=None)
_purpose = ContextVar("prompt_purpose", default="auxiliary")
SCHEMA_VERSION = 1
_SECRET_ENV = ("API_TOKEN", "RAG_INBOUND_TOKEN", "GROQ_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY")
_SECRET_PATTERNS = [
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"\bgsk_[A-Za-z0-9]{10,}"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),
]


def logging_level():
    level = os.getenv("RAG_PROMPT_LOGGING", "full").strip().lower()
    return level if level in {"full", "metadata", "off"} else "full"


def max_bytes():
    return int(os.getenv("RAG_PROMPT_LOG_MAX_BYTES", "262144"))


def start():
    """Begin a capture for the current request; returns the ContextVar token."""
    return capture_log.set({"calls": [], "notes": {}})


class purpose:
    """Label LLM calls made inside this block (e.g. "answer", "intent_classification")."""

    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.token = _purpose.set(self.name)

    def __exit__(self, *exc):
        _purpose.reset(self.token)


def current_purpose():
    return _purpose.get()


def note(key, value):
    state = capture_log.get()
    if state is not None:
        state["notes"][key] = value


def record_call(purpose, messages, *, provider, model, temperature, max_tokens, usage, sections=None):
    state = capture_log.get()
    if state is None:
        return
    state["calls"].append({
        "purpose": purpose,
        "provider": provider,
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        # Copy of the exact list passed to the provider client.
        "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
        "provider_format": "gemini: system message -> system_instruction, assistant -> model"
                           if provider == "gemini" else "openai_chat_messages",
        "usage": usage,
        "sections": sections,
    })


def _redact(value, counter):
    if isinstance(value, str):
        secrets = [os.getenv(name, "") for name in _SECRET_ENV]
        for secret in filter(lambda s: len(s) >= 8, secrets):
            if secret in value:
                counter[0] += value.count(secret)
                value = value.replace(secret, "[REDACTED]")
        for pattern in _SECRET_PATTERNS:
            value, hits = pattern.subn("[REDACTED]", value)
            counter[0] += hits
        return value
    if isinstance(value, list):
        return [_redact(item, counter) for item in value]
    if isinstance(value, dict):
        return {key: _redact(item, counter) for key, item in value.items()}
    return value


_TEXT_KEYS = {"text", "content", "system", "question", "history", "block", "user_message", "ai_response", "summary"}


def _strip_text(value):
    """Metadata-only copy: keep identifiers and numbers, drop prompt and evidence text."""
    if isinstance(value, list):
        return [_strip_text(item) for item in value]
    if isinstance(value, dict):
        return {key: (None if key in _TEXT_KEYS and isinstance(item, (str, list)) else _strip_text(item))
                for key, item in value.items()}
    return value


def _evidence_entry(item):
    keep = ("source_id", "evidence_kind", "source", "node_id", "act_id", "case_law_id", "node_type", "node_no",
            "related_to", "reference_type", "rerank_score", "version_no", "effective_date", "repealed_date",
            "status", "updated_at", "text")
    return {key: item[key] for key in keep if item.get(key) is not None}


def build(question, requested_mode, result):
    """Return (llm_prompt_messages, prompt_metadata) for storage. Never raises."""
    level = logging_level()
    if level == "off":
        return None, {"version": SCHEMA_VERSION, "capture": "disabled"}
    try:
        return _build(question, requested_mode, result, level)
    except Exception as error:  # capture must never break answering
        return None, {"version": SCHEMA_VERSION, "capture": "failed", "error_type": type(error).__name__}


def _build(question, requested_mode, result, level):
    state = capture_log.get() or {"calls": [], "notes": {}}
    diagnostics = result.get("diagnostics", {})
    answer_calls = [call for call in state["calls"] if call["purpose"] == "answer"]
    answer_call = answer_calls[-1] if answer_calls else None
    auxiliary = [call for call in state["calls"] if call["purpose"] != "answer"]
    sections = (answer_call or {}).get("sections") or {}
    metadata = {
        "version": SCHEMA_VERSION,
        "capture": "full" if answer_call else "no_llm_call",
        "requested_mode": requested_mode,
        "executed_mode": diagnostics.get("executed_mode"),
        "route": diagnostics.get("route"),
        "status": diagnostics.get("status"),
        "provider": (answer_call or {}).get("provider"),
        "model": (answer_call or {}).get("model"),
        "question": question,
        "sections": {
            "system": sections.get("system"),
            "history": sections.get("history", []),
            "evidence": [_evidence_entry(item) for item in result.get("full_laws", [])],
            "evidence_blocks": sections.get("evidence_blocks", []),
            "question": sections.get("question"),
        },
        "retrieved_chunks": [_evidence_entry(item) for item in state["notes"].get("retrieved_chunks", [])],
        "history_snapshot": state["notes"].get("history_snapshot"),
        "omitted_sources": diagnostics.get("omitted_sources", []),
        "issues": diagnostics.get("issues", []),
        "citations": diagnostics.get("citations", []),
        "unsupported_citation_labels": diagnostics.get("unsupported_citation_labels", []),
        "estimates": {
            "method": diagnostics.get("token_estimate_method"),
            "legal_context_tokens": diagnostics.get("estimated_legal_context_tokens"),
            "prompt_tokens": sections.get("estimated_prompt_tokens"),
        },
        "provider_usage": {
            "answer_input_tokens": ((answer_call or {}).get("usage") or {}).get("input_tokens"),
            "answer_output_tokens": ((answer_call or {}).get("usage") or {}).get("output_tokens"),
            "all_calls_input_tokens": diagnostics.get("input_tokens"),
            "all_calls_output_tokens": diagnostics.get("output_tokens"),
        },
        "timing_ms": {key: diagnostics.get(key) for key in (
            "retrieval_ms", "expansion_ms", "generation_ms", "total_ms")},
        "auxiliary_calls": [{"purpose": call["purpose"], "model": call["model"], "usage": call["usage"]}
                            for call in auxiliary],
    }
    messages = {
        "version": SCHEMA_VERSION,
        "answer": {key: answer_call[key] for key in (
            "provider", "model", "temperature", "max_tokens", "provider_format", "messages")} if answer_call else None,
        "auxiliary": [{key: call[key] for key in ("purpose", "provider", "model", "provider_format", "messages")}
                      for call in auxiliary],
    }
    counter = [0]
    messages, metadata = _redact(messages, counter), _redact(metadata, counter)
    metadata["redactions"] = counter[0]
    if counter[0] and answer_call:
        metadata["capture"] = "redacted"
    if level == "metadata":
        metadata = _strip_text(metadata)
        metadata["capture"] = "metadata_only" if answer_call else "no_llm_call"
        return None, metadata
    size = len(json.dumps(messages, ensure_ascii=False).encode()) + len(json.dumps(metadata, ensure_ascii=False).encode())
    metadata["stored_bytes"] = size
    if size > max_bytes():
        metadata = _strip_text(metadata)
        metadata.update(capture="omitted_size_limit", stored_bytes=None, original_bytes=size)
        return None, metadata
    return messages, metadata
