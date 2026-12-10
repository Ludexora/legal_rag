"""Controlled comparison using synthetic records and fixed retrieval hits."""
import argparse
import json
import sys
from time import perf_counter
from unittest.mock import patch

import llm
from evidence import answer_from_hits


# (name, question, indexed chunk, current record text, sibling subsection, cross-reference, expectation)
CASES = [
    ("direct", "What is the filing fee?", "Fee: 5 credits.", "Fee: 5 credits.", None, None,
     "5 credits in both modes"),
    ("long_provision", "Which forms must be filed?", "File Form A.", "File Form A. File Form B.", None, None,
     "A and B in Advanced; only A supported in Light"),
    ("sibling_exception", "Who is exempt from the fee?", "(1) Pay the filing fee.", "(1) Pay the filing fee.",
     "(2) Registered volunteers are exempt from subsection (1).", None,
     "Registered volunteers (Advanced only: the exception is a sibling subsection)"),
    ("reference", "When must the notice be sent?", "Send notice under section 2.",
     "Send notice under section 2.", None, "Section 2: send notice within ten days.", "Ten days"),
    ("updated", "How many days are allowed to file?", "File within 30 days.",
     "File within 45 days.", None, None, "45 days in the current record; 30 days in the index"),
    ("new_unindexed", "What is the new rebate amount?", None, "Rebate: 20 credits.", None, None,
     "Neither mode has evidence without an index hit or reference"),
    ("unrelated", "What is the appeal deadline?", None, None, None, None,
     "No-evidence answer in both modes; no model call"),
]


def run(live_model=False):
    for index, (name, question, chunk, current, subsection, reference, expected) in enumerate(CASES):
        hits = [{"node_id": 1, "text": chunk}] if chunk else []
        database = {"1": {"node_id": 1, "law_text": current, "version_no": 2 if name == "updated" else 1}}
        if subsection:
            database["1"]["subsections"] = [{"node_id": 3, "law_text": subsection}]
        if reference:
            database["1"]["cross_references"] = [{"node_id": 2, "law_text": reference}]
        pair = {}
        history = [{"user_message": "I have a question about the fictional rules.",
                    "ai_response": "Which rule would you like to ask about?"}]
        for mode in (("advanced", "light") if index % 2 else ("light", "advanced")):
            usage = []
            token = llm.usage_log.set(usage)
            start = perf_counter()
            try:
                result = answer_from_hits(
                    question, mode, hits, database.__getitem__, llm.generate_answer, recent_chats=history,
                )
            finally:
                llm.usage_log.reset(token)
            diagnostics = result["diagnostics"]
            pair[mode] = {
                **result,
                "metrics": {
                    "retrieved_chunks": diagnostics["retrieved_chunks"],
                    "context_items": diagnostics["context_items"],
                    "expanded_provisions": diagnostics["full_provisions"],
                    "subsections": diagnostics["subsections"],
                    "cross_references": diagnostics["cross_references"],
                    "estimated_legal_context_tokens": diagnostics["estimated_legal_context_tokens"],
                    "provider_input_tokens": sum(c["input_tokens"] for c in usage) if usage and all(
                        c["input_tokens"] is not None for c in usage) else None,
                    "provider_output_tokens": sum(c["output_tokens"] for c in usage) if usage and all(
                        c["output_tokens"] is not None for c in usage) else None,
                    "expansion_ms": diagnostics["expansion_ms"],
                    "generation_ms": diagnostics["generation_ms"],
                    "total_ms": round((perf_counter() - start) * 1000, 2),
                    "retrieval_ms": None,  # retrieval is fixed by the fixture, not measured here
                },
                "provider_calls": usage,
            }
            text = [item["text"] for item in result["full_laws"]]
            if mode == "light":
                assert text == ([chunk] if chunk else [])
            else:
                assert text == ([current] + [extra for extra in (subsection, reference) if extra] if chunk else [])
        print(json.dumps({"case": name, "question": question, "unreviewed_expectation": expected,
                          "review_fields": ["correctness", "completeness", "citation_support",
                                            "unsupported_claims", "acknowledges_insufficient_evidence"],
                          "kind": "controlled_model" if live_model else "controlled_fixture_no_model",
                          "history": history,
                          "provider": llm._PROVIDER or None, "model": llm._MODEL or None, "pair": pair}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-model", action="store_true", help="Send only synthetic evaluation questions to the configured provider")
    args = parser.parse_args()
    if args.live_model:
        try:
            llm._init()
        except (RuntimeError, ImportError) as error:
            sys.exit(str(error))
        run(live_model=True)
    else:
        with patch.object(llm, "llm_call", return_value=""):
            run()
