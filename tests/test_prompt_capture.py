import json
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

import llm
import prompt_capture
from evidence import answer_from_hits


def _run(monkeypatch, mode, hits, lookup=None, **kwargs):
    sent = []

    def model(messages, temperature, max_tokens):
        sent.append(messages)
        llm.record_usage(321, 12)
        return "Answer [S1]."

    monkeypatch.setattr(llm, "llm_call", model)
    usage = llm.usage_log.set([])
    token = prompt_capture.start()
    try:
        prompt_capture.note("retrieved_chunks", hits)
        result = answer_from_hits("Q?", mode, hits, lookup or Mock(), llm.generate_answer, **kwargs)
        stored = prompt_capture.build("Q?", mode, result)
    finally:
        prompt_capture.capture_log.reset(token)
        llm.usage_log.reset(usage)
    return result, stored, sent


ADVANCED_RECORD = {"node_id": 1, "law_text": "Current s13(1): refund in 14 days.", "status": "active",
                   "subsections": [{"node_id": 2, "law_text": "s13(3): perishables are excluded."}]}


def test_light_capture_matches_final_provider_input(monkeypatch):
    hits = [{"node_id": 1, "text": "Indexed s13(1): refund in 14 days.", "rerank_score": 0.99}]
    result, (messages, metadata), sent = _run(monkeypatch, "light", hits)
    assert messages["answer"]["messages"] == sent[0]
    assert metadata["capture"] == "full"
    assert metadata["requested_mode"] == "light" and metadata["executed_mode"] == "light"
    assert [item["evidence_kind"] for item in metadata["sections"]["evidence"]] == ["chunk"]
    assert metadata["retrieved_chunks"][0]["rerank_score"] == 0.99
    assert metadata["provider_usage"]["answer_input_tokens"] == 321
    user = sent[0][1]["content"]
    for block in metadata["sections"]["evidence_blocks"]:
        assert block["block"] in user
    assert metadata["sections"]["question"] in user
    assert metadata["sections"]["system"] == sent[0][0]["content"]


def test_advanced_capture_contains_expanded_evidence(monkeypatch):
    hits = [{"node_id": 1, "text": "Indexed s13(1): refund in 14 days."}]
    _, (messages, metadata), sent = _run(monkeypatch, "advanced", hits, Mock(return_value=ADVANCED_RECORD))
    user = messages["answer"]["messages"][1]["content"]
    assert "perishables are excluded" in user and "Indexed s13(1)" not in user
    kinds = [(item["source_id"], item["evidence_kind"]) for item in metadata["sections"]["evidence"]]
    assert kinds == [("S1", "provision"), ("S2", "subsection")]
    assert metadata["retrieved_chunks"][0]["text"] == "Indexed s13(1): refund in 14 days."
    assert messages["answer"]["messages"] == sent[0]


def test_truncation_and_history_are_reflected(monkeypatch):
    lookup = Mock(return_value={"node_id": 1, "law_text": "Primary.", "subsections": [
        {"node_id": 2, "law_text": "z" * 20000}]})
    history = [{"user_message": "Earlier?", "ai_response": "Earlier answer [S1]."}]
    _, (messages, metadata), sent = _run(monkeypatch, "advanced", [{"node_id": 1, "text": "c"}], lookup,
                                         recent_chats=history)
    assert metadata["omitted_sources"] == [{"node_id": "2", "case_law_id": None, "act_id": None,
                                            "reason": "prompt_budget"}]
    assert "z" * 100 not in json.dumps(messages)
    assert [block["source_id"] for block in metadata["sections"]["evidence_blocks"]] == ["S1"]
    assert metadata["sections"]["history"] == ["User: Earlier?\nAssistant: Earlier answer [earlier source]."]
    assert all("Earlier answer" not in block["block"] for block in metadata["sections"]["evidence_blocks"])
    assert metadata["status"] == "reduced"


def test_secrets_are_redacted(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_fixtureSecretValue123")
    monkeypatch.setenv("API_TOKEN", "fixture-admin-token-abc")
    hits = [{"node_id": 1, "text": "Text gsk_fixtureSecretValue123 Bearer abcdefghijklmnop fixture-admin-token-abc"}]
    _, (messages, metadata), _ = _run(monkeypatch, "light", hits)
    stored = json.dumps([messages, metadata])
    for secret in ("gsk_fixtureSecretValue123", "abcdefghijklmnop", "fixture-admin-token-abc"):
        assert secret not in stored
    assert metadata["capture"] == "redacted" and metadata["redactions"] >= 3


@pytest.mark.parametrize("level,expected", [("metadata", "metadata_only"), ("off", "disabled")])
def test_logging_levels(monkeypatch, level, expected):
    monkeypatch.setenv("RAG_PROMPT_LOGGING", level)
    _, (messages, metadata), _ = _run(monkeypatch, "light", [{"node_id": 1, "text": "Secret-free chunk text"}])
    assert messages is None and metadata["capture"] == expected
    assert "Secret-free chunk text" not in json.dumps(metadata)


def test_size_limit_omits_instead_of_truncating(monkeypatch):
    monkeypatch.setenv("RAG_PROMPT_LOG_MAX_BYTES", "500")
    _, (messages, metadata), _ = _run(monkeypatch, "light", [{"node_id": 1, "text": "chunk " * 50}])
    assert messages is None
    assert metadata["capture"] == "omitted_size_limit" and metadata["original_bytes"] > 500
    assert metadata["sections"]["evidence"][0]["node_id"] == 1
    assert metadata["sections"]["evidence"][0]["text"] is None


def test_capture_failure_never_raises():
    messages, metadata = prompt_capture.build("Q?", "light", None)
    assert messages is None and metadata == {"version": 1, "capture": "failed", "error_type": "AttributeError"}


def test_no_evidence_records_no_llm_call(monkeypatch):
    _, (messages, metadata), sent = _run(monkeypatch, "light", [])
    assert sent == [] and messages["answer"] is None and metadata["capture"] == "no_llm_call"


def test_auxiliary_and_answer_calls_are_distinguished(monkeypatch):
    monkeypatch.setattr(llm, "_MODEL", "fixture-model")
    monkeypatch.setattr(llm, "_PROVIDER", "groq")
    provider = Mock(side_effect=["explain", "Answer [S1]."])
    monkeypatch.setattr(llm, "_provider_call", provider)
    token = prompt_capture.start()
    try:
        with prompt_capture.purpose("intent_classification"):
            llm.llm_call([{"role": "user", "content": "classify"}], 0, 10)
        result = answer_from_hits("Q?", "light", [{"node_id": 1, "text": "chunk"}], Mock(), llm.generate_answer)
        messages, metadata = prompt_capture.build("Q?", "light", result)
    finally:
        prompt_capture.capture_log.reset(token)
    assert [call["purpose"] for call in messages["auxiliary"]] == ["intent_classification"]
    assert messages["answer"]["messages"] == provider.call_args_list[1].args[0]
    assert messages["answer"]["model"] == "fixture-model" and metadata["model"] == "fixture-model"


def test_endpoint_stores_capture_and_comparison_is_not_persisted(monkeypatch):
    from test_session_ask_modes import _load_app
    import sys

    try:
        app, search = _load_app(monkeypatch, lambda query: [{"node_id": 1, "text": "Indexed: 30 days."}])
        monkeypatch.setattr(app, "fetch_law_with_context", Mock(return_value=ADVANCED_RECORD))
        monkeypatch.setattr(app, "classify_intent", lambda question: "explain")
        live_history = Mock(return_value=[{"user_message": "LIVE", "ai_response": "LIVE"}])
        monkeypatch.setattr(app, "fetch_unsummarized_chats", live_history)
        monkeypatch.setattr(app, "needs_history", lambda question: True)
        save = Mock()
        monkeypatch.setattr(app, "store_chat", save)
        sent = []
        monkeypatch.setattr(llm, "llm_call", lambda messages, temperature, max_tokens: sent.append(messages) or "A [S1].")
        with TestClient(app.app, headers={"Authorization": "Bearer fixture-token", "X-User-Id": "7"}) as http:
            normal = http.post("/sessions/s/ask", json={"question": "And then?", "context_mode": "light"})
            assert normal.status_code == 200 and "comparison_record" not in normal.json()
            record = save.call_args.args[3]
            assert record["llm_prompt_messages"]["answer"]["messages"] == sent[-1]
            assert record["prompt_metadata"]["history_snapshot"]["recent_chats"][0]["user_message"] == "LIVE"
            assert "fixture-token" not in json.dumps(record)

            snapshot = {"use_history": True, "summary": None,
                        "recent_chats": [{"user_message": "SNAPSHOT", "ai_response": "Old answer"}]}
            live_history.reset_mock()
            compared = http.post("/sessions/s/ask", json={
                "question": "And then?", "context_mode": "advanced", "comparison": {"history": snapshot}}).json()
            live_history.assert_not_called()
            assert save.call_count == 1  # comparison runs are never stored by the RAG service
            capture = compared["comparison_record"]
            assert capture["context_mode"] == "advanced"
            assert "SNAPSHOT" in capture["llm_prompt_messages"]["answer"]["messages"][1]["content"]
            assert "LIVE" not in json.dumps(capture)
            assert capture["prompt_metadata"]["history_snapshot"]["source"] == "comparison_snapshot"
            assert search.hybrid_search.call_args.args[0] == "SNAPSHOT\nAnd then?"
    finally:
        sys.modules.pop("app", None)
        sys.modules.pop("discovery", None)
