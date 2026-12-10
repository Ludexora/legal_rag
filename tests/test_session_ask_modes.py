import importlib
import sys
from types import ModuleType
from unittest.mock import Mock

from fastapi.testclient import TestClient

import llm
from security import current_user_id


def test_authenticated_ask_modes_and_follow_up(monkeypatch):
    import client

    monkeypatch.setenv("RAG_INBOUND_TOKEN", "fixture-token")
    monkeypatch.setattr(client, "check_api_token", Mock())
    search = ModuleType("search")
    for name in ("load_store", "load_caselaw_store", "load_act_store", "build_act_store", "require_store",
                 "act_discovery_search", "evidence_for_act"):
        setattr(search, name, Mock())
    search.store = search.caselaw_store = search.act_store = {}
    search.embedder = None
    search.hybrid_search = Mock(return_value=[{"node_id": 1, "text": "Indexed deadline: 30 days."}])
    monkeypatch.setitem(sys.modules, "search", search)
    for module_name, function_name in (("ingest", "build_index"), ("ingest_caselaw", "build_caselaw_index")):
        module = ModuleType(module_name)
        setattr(module, function_name, Mock())
        monkeypatch.setitem(sys.modules, module_name, module)
    monkeypatch.delitem(sys.modules, "app", raising=False)
    app = importlib.import_module("app")
    lookup = Mock(return_value={"version_no": 2, "law_text": "Current deadline: 45 days."})
    monkeypatch.setattr(app, "fetch_law_with_context", lookup)
    monkeypatch.setattr(app, "needs_history", lambda question: "previous" in question)
    monkeypatch.setattr(app, "fetch_unsummarized_chats", lambda _: [
        {"user_message": f"Prior message for user {current_user_id.get()}"}
    ])
    monkeypatch.setattr(app, "fetch_session_summary", lambda _: None)
    save = Mock()
    monkeypatch.setattr(app, "store_chat", save)
    monkeypatch.setattr(app, "fetch_chat_count", lambda _: 1)
    prompts = []

    def model(messages, temperature, max_tokens):
        llm.record_usage(50, 8)
        if max_tokens == 10:
            return "explain"
        prompts.append(messages[-1]["content"])
        return "Deadline [S1]."

    monkeypatch.setattr(llm, "llm_call", model)
    monkeypatch.setattr("intent.llm_call", model)
    try:
        with TestClient(app.app, headers={"Authorization": "Bearer fixture-token", "X-User-Id": "42"}) as http:
            path = "/sessions/fixture/ask"
            for invalid in (None, True, "", " light ", "unknown"):
                assert http.post(path, json={"question": "When?", "context_mode": invalid}).status_code == 422
            light = http.post(path, json={"question": "When?", "context_mode": "light"}).json()
            assert light["context_mode"] == "light"
            lookup.assert_not_called()
            advanced = http.post(path, json={"question": "What about the previous deadline?"}).json()
    finally:
        sys.modules.pop("app", None)
        sys.modules.pop("discovery", None)
    assert advanced["context_mode"] == "advanced"
    assert advanced["diagnostics"]["input_tokens"] == 100
    assert advanced["diagnostics"]["citations"] == ["S1"]
    assert "30 days" in prompts[0] and "45 days" not in prompts[0]
    assert "45 days" in prompts[1] and "30 days" not in prompts[1]
    assert "Prior message for user 42" in prompts[1]
    for call, mode in zip(save.call_args_list, ("light", "advanced"), strict=True):
        assert call.args[3]["context_mode"] == mode
        assert call.args[3]["context_details"]["sources"][0]["source_id"] == "S1"


def _load_app(monkeypatch, hits):
    import client

    monkeypatch.setenv("RAG_INBOUND_TOKEN", "fixture-token")
    monkeypatch.setattr(client, "check_api_token", Mock())
    search = ModuleType("search")
    for name in ("load_store", "load_caselaw_store", "load_act_store", "build_act_store", "require_store",
                 "act_discovery_search", "evidence_for_act"):
        setattr(search, name, Mock())
    search.store = search.caselaw_store = {}
    search.act_store = {"records": [1]}
    search.embedder = None
    search.hybrid_search = Mock(side_effect=lambda query: list(hits(query)))
    monkeypatch.setitem(sys.modules, "search", search)
    for module_name, function_name in (("ingest", "build_index"), ("ingest_caselaw", "build_caselaw_index")):
        module = ModuleType(module_name)
        setattr(module, function_name, Mock())
        monkeypatch.setitem(sys.modules, module_name, module)
    monkeypatch.delitem(sys.modules, "app", raising=False)
    app = importlib.import_module("app")
    monkeypatch.setattr(app, "fetch_session_summary", lambda _: None)
    monkeypatch.setattr(app, "fetch_chat_count", lambda _: 1)
    return app, search


def test_mode_switch_history_routing_no_evidence_and_errors(monkeypatch):
    stored = []
    try:
        app, search = _load_app(monkeypatch, lambda query: (
            [] if "France" in query else [{"node_id": 1, "text": "Indexed deadline: 30 days."}]))
        lookup = Mock(return_value={"node_id": 1, "law_text": "Current deadline: 45 days.", "status": "active",
                                    "subsections": [{"node_id": 2, "law_text": "Exception: perishables."}]})
        monkeypatch.setattr(app, "fetch_law_with_context", lookup)
        monkeypatch.setattr(app, "needs_history", lambda question: question.startswith("And"))
        monkeypatch.setattr(app, "fetch_unsummarized_chats", lambda _: [
            {"user_message": call.args[1], "ai_response": call.args[2]} for call in save.call_args_list])
        save = Mock(side_effect=lambda *args: stored.append(args))
        monkeypatch.setattr(app, "store_chat", save)
        intents = {"How many sections are in the Act?": "count", "List the labour acts": "list"}
        monkeypatch.setattr(app, "classify_intent", lambda question: intents.get(question, "explain"))
        monkeypatch.setattr(app, "is_structural_intent", lambda intent: intent == "count")
        monkeypatch.setattr(app, "is_discovery_intent", lambda intent: intent == "list")
        structural = Mock(return_value=Mock(found=False))
        monkeypatch.setattr(app, "run_structural_query", structural)
        monkeypatch.setattr(app, "format_structural_answer", lambda result: "Structural answer")
        monkeypatch.setattr(app, "run_discovery", Mock(return_value=Mock(acts=[])))
        prompts = []

        def model(messages, temperature, max_tokens):
            prompts.append(messages[-1]["content"])
            return "Answer [S1]."

        monkeypatch.setattr(llm, "llm_call", model)
        with TestClient(app.app, headers={"Authorization": "Bearer fixture-token", "X-User-Id": "7"}) as http:
            path = "/sessions/fixture/ask"
            advanced = http.post(path, json={"question": "What is the deadline?", "context_mode": "advanced"}).json()
            assert advanced["diagnostics"]["executed_mode"] == "advanced"
            assert advanced["diagnostics"]["subsections"] == 1
            assert "Exception: perishables." in prompts[-1]

            # Switch to Light inside the same conversation: the earlier Advanced answer is history
            # only, and the Light evidence is the indexed chunk retrieved again for this turn.
            calls_before = lookup.call_count
            light = http.post(path, json={"question": "And what is the deadline now?", "context_mode": "light"}).json()
            assert lookup.call_count == calls_before
            history_part, evidence_part = prompts[-1].split("[Relevant Legal Context]", 1)
            assert "[Conversation History" in history_part and "Answer [earlier source]." in history_part
            assert "30 days" in evidence_part and "45 days" not in evidence_part and "perishables" not in evidence_part
            assert search.hybrid_search.call_args.args[0] == "What is the deadline?\nAnd what is the deadline now?"
            assert light["diagnostics"]["retrieval_used_history"] is True
            assert [item["evidence_kind"] for item in light["full_laws"]] == ["chunk"]

            # Unrelated question: no LLM call, explicit no-evidence status, in both modes.
            for mode in ("light", "advanced"):
                calls = len(prompts)
                none = http.post(path, json={"question": "Capital of France?", "context_mode": mode}).json()
                assert len(prompts) == calls
                assert none["diagnostics"]["status"] == "no_evidence" and none["full_laws"] == []

            # Structural (database statistics) route is Advanced-only; discovery runs in both.
            count_light = http.post(path, json={"question": "How many sections are in the Act?",
                                                "context_mode": "light"}).json()
            structural.assert_not_called()
            assert count_light["diagnostics"]["route"] == "standard"
            count_advanced = http.post(path, json={"question": "How many sections are in the Act?",
                                                   "context_mode": "advanced"}).json()
            structural.assert_called_once()
            assert count_advanced["diagnostics"]["route"] == "structural"
            for mode in ("light", "advanced"):
                listed = http.post(path, json={"question": "List the labour acts", "context_mode": mode}).json()
                assert listed["diagnostics"]["route"] == "discovery"
                assert listed["diagnostics"]["executed_mode"] == mode

            # Provider failure: 503 with a generic message, and nothing is saved as an answer.
            saved = len(stored)
            monkeypatch.setattr(llm, "llm_call", Mock(side_effect=RuntimeError("secret provider detail")))
            failed = http.post(path, json={"question": "What is the deadline?", "context_mode": "light"})
            assert failed.status_code == 503
            assert "secret" not in failed.text
            assert len(stored) == saved
    finally:
        sys.modules.pop("app", None)
        sys.modules.pop("discovery", None)
    modes = [args[3]["context_mode"] for args in stored]
    assert modes[:2] == ["advanced", "light"]
    assert stored[0][3]["context_details"]["diagnostics"]["context_items"] == 2
