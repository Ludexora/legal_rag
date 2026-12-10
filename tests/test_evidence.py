import unittest
from unittest.mock import Mock, patch

import llm
from evidence import MAX_REFERENCES, MAX_SUBSECTIONS, NO_EVIDENCE_ANSWER, answer_from_hits, dedupe_chunks


def _prompt(call):
    return call.call_args.kwargs["messages"][1]["content"]


def _evidence_section(prompt):
    return prompt.split("[Relevant Legal Context]", 1)[1].split("[Question]", 1)[0]


class EvidenceTest(unittest.TestCase):
    def test_exact_prompt_evidence_and_citation_mapping(self):
        hits = [{"node_id": 4, "text": "Old deadline"}, {"node_id": 4, "text": "Second passage"}]
        lookup = Mock(return_value={"law_text": "Updated deadline", "version_no": 2, "cross_references": [
            {"node_id": 5, "law_text": "Exception"}, {"node_id": 5, "law_text": "Duplicate reference"}
        ]})
        with patch.object(llm, "llm_call", return_value="See [S1] and [S9].") as call:
            light = answer_from_hits("When?", "light", hits, lookup, llm.generate_answer)
            lookup.assert_not_called()
            self.assertIn("Old deadline", _prompt(call))
            self.assertIn("Second passage", _prompt(call))
            self.assertNotIn("Exception", _prompt(call))
            advanced = answer_from_hits("When?", "advanced", hits, lookup, llm.generate_answer,
                                        recent_chats=[{"user_message": "Prior question"}])
            lookup.assert_called_once_with("4")
        prompt = _prompt(call)
        self.assertIn("Prior question", prompt)
        self.assertNotIn("Old deadline", prompt)
        self.assertEqual([entry["text"] for entry in advanced["full_laws"]], ["Updated deadline", "Exception"])
        for entry in advanced["full_laws"]:
            self.assertIn(f"[{entry['source_id']}]", prompt)
            self.assertIn(entry["text"], _evidence_section(prompt))
        self.assertEqual(advanced["diagnostics"]["citations"], ["S1"])
        self.assertEqual(advanced["diagnostics"]["unsupported_citation_labels"], ["S9"])
        self.assertIn("[unverified source S9]", advanced["answer"])
        self.assertEqual(light["diagnostics"]["executed_mode"], "light")
        self.assertEqual(advanced["diagnostics"]["executed_mode"], "advanced")

    def test_errors_and_budget(self):
        hits = [{"node_id": 4, "text": "Deleted"}, {"node_id": 5, "text": "Fallback"},
                {"node_id": 6, "text": "Old version"}]
        results = {"4": {"error": "missing"}, "5": {"error": "unavailable"},
                   "6": {"law_text": "x" * 40000}}
        with patch.object(llm, "llm_call", return_value=""):
            result = answer_from_hits("When?", "advanced", hits, results.__getitem__, llm.generate_answer)
        self.assertEqual([item["text"] for item in result["full_laws"]], ["Fallback"])
        self.assertEqual(result["diagnostics"]["status"], "fallback")
        self.assertEqual(result["diagnostics"]["executed_mode"], "advanced_fallback")
        self.assertEqual(result["diagnostics"]["issues"][0]["reason"], "missing_record_omitted")
        self.assertEqual(result["diagnostics"]["omitted_sources"][0]["node_id"], "6")

    def test_partial_expansion_is_reported(self):
        hits = [{"node_id": 1, "text": "Indexed one"}, {"node_id": 2, "text": "Indexed two"}]
        results = {"1": {"node_id": 1, "law_text": "Current one"}, "2": {"error": "unavailable"}}
        with patch.object(llm, "llm_call", return_value=""):
            result = answer_from_hits("Q?", "advanced", hits, results.__getitem__, llm.generate_answer)
        self.assertEqual([item["text"] for item in result["full_laws"]], ["Current one", "Indexed two"])
        self.assertEqual(result["diagnostics"]["executed_mode"], "advanced_partial")
        self.assertEqual(result["diagnostics"]["status"], "partial")

    def test_sibling_exception_reaches_advanced_prompt_only(self):
        hits = [{"node_id": 10, "text": "s13(1) trader shall refund within 14 days"}]
        record = {
            "node_id": 10, "act_id": 3, "status": "active",
            "law_text": "Refund Act\n\nSECTION 13\nRefunds\n\nSUBSECTION (1)\nThe trader shall refund within 14 days.",
            "subsections": [
                {"node_id": 12, "act_id": 3, "status": "repealed", "repealed_date": "2020-01-01",
                 "law_text": "Refund Act\nSECTION 13 > SUBSECTION (2)\nOld rule."},
                {"node_id": 13, "act_id": 3, "status": "active",
                 "law_text": "Refund Act\nSECTION 13 > SUBSECTION (3)\nNothing in (1) applies to perishable goods."},
            ],
        }
        lookup = Mock(return_value=record)
        with patch.object(llm, "llm_call", return_value="Excluded [S3].") as call:
            light = answer_from_hits("Are perishables refundable?", "light", hits, lookup, llm.generate_answer)
            self.assertNotIn("perishable goods", _prompt(call))
            advanced = answer_from_hits("Are perishables refundable?", "advanced", hits, lookup, llm.generate_answer)
        section = _evidence_section(_prompt(call))
        self.assertIn("perishable goods", section)
        kinds = [(item["source_id"], item["node_id"], item["evidence_kind"]) for item in advanced["full_laws"]]
        self.assertEqual(kinds, [("S1", "10", "provision"), ("S2", "12", "subsection"), ("S3", "13", "subsection")])
        # Each expanded subsection carries its own label, node id and legal status.
        self.assertIn("[S2] kind=subsection node_id=12 act_id=3 repealed_date=2020-01-01 status=repealed", section)
        self.assertIn("[S3] kind=subsection node_id=13", section)
        self.assertEqual(advanced["full_laws"][2]["related_to"], "10")
        self.assertEqual(advanced["diagnostics"]["citations"], ["S3"])
        self.assertEqual(advanced["diagnostics"]["subsections"], 2)
        self.assertEqual(light["diagnostics"]["subsections"], 0)

    def test_expansion_limits_and_dedup_across_hits(self):
        subsections = [{"node_id": 100 + i, "law_text": f"Sub {i}"} for i in range(20)]
        references = [{"node_id": 200 + i, "law_text": f"Ref {i}"} for i in range(20)]
        lookup = Mock(side_effect=lambda node_id: {
            "node_id": node_id, "law_text": f"Provision {node_id}",
            "subsections": subsections + [{"node_id": 2, "law_text": "already retrieved"}],
            "cross_references": references, "references_limited": True,
        })
        hits = [{"node_id": 1, "text": "a"}, {"node_id": 2, "text": "b"}]
        with patch.object(llm, "llm_call", return_value=""), patch.object(llm, "MAX_EVIDENCE_TOKENS", 10 ** 6):
            result = answer_from_hits("Q?", "advanced", hits, lookup, llm.generate_answer)
        diagnostics = result["diagnostics"]
        self.assertEqual(diagnostics["full_provisions"], 2)
        self.assertEqual(diagnostics["subsections"], MAX_SUBSECTIONS)
        self.assertEqual(diagnostics["cross_references"], MAX_REFERENCES)
        node_ids = [item["node_id"] for item in result["full_laws"]]
        self.assertEqual(len(node_ids), len(set(node_ids)))
        reasons = {issue["reason"] for issue in diagnostics["issues"]}
        self.assertTrue({"subsection_budget", "cross_reference_budget", "references_limited"} <= reasons)
        self.assertEqual(diagnostics["executed_mode"], "advanced_partial")
        self.assertEqual(diagnostics["status"], "reduced")

    def test_prompt_budget_prioritises_direct_text(self):
        lookup = Mock(return_value={"node_id": 1, "law_text": "Primary provision text",
                                    "subsections": [{"node_id": 2, "law_text": "y" * 20000}],
                                    "cross_references": [{"node_id": 3, "law_text": "Short reference"}]})
        with patch.object(llm, "llm_call", return_value=""):
            result = answer_from_hits("Q?", "advanced", [{"node_id": 1, "text": "c"}], lookup, llm.generate_answer)
        self.assertEqual([item["node_id"] for item in result["full_laws"]], ["1", "3"])
        self.assertEqual(result["diagnostics"]["omitted_sources"][0]["node_id"], "2")
        self.assertEqual([item["source_id"] for item in result["full_laws"]], ["S1", "S2"])
        self.assertLessEqual(result["diagnostics"]["estimated_legal_context_tokens"], llm.MAX_EVIDENCE_TOKENS)

    def test_light_dedup_keeps_distinct_passages(self):
        hits = [
            {"node_id": 7, "text": "Passage A", "rerank_score": 0.9},
            {"node_id": 7, "text": "Passage  A ", "rerank_score": 0.8},
            {"node_id": 7, "text": "Passage B"},
            {"node_id": 8, "text": "Passage A"},
            {"source": "caselaw", "case_law_id": 1, "text": "Case"},
            {"source": "caselaw", "case_law_id": 1, "text": "Case"},
        ]
        unique = dedupe_chunks(hits)
        self.assertEqual([(item.get("node_id"), item["text"]) for item in unique],
                         [(7, "Passage A"), (7, "Passage B"), (8, "Passage A"), (None, "Case")])
        self.assertEqual(unique[0]["rerank_score"], 0.9)
        with patch.object(llm, "llm_call", return_value="") as call:
            result = answer_from_hits("Q?", "light", hits, Mock(), llm.generate_answer)
        self.assertEqual(result["context_items"], 4)
        self.assertEqual(result["diagnostics"]["retrieved_chunks"], 6)
        self.assertEqual(_evidence_section(_prompt(call)).count("Passage A"), 2)

    def test_no_evidence_skips_model_in_both_modes(self):
        for mode in ("light", "advanced"):
            with patch.object(llm, "llm_call") as call:
                result = answer_from_hits("Capital of France?", mode, [], Mock(), llm.generate_answer)
            call.assert_not_called()
            self.assertEqual(result["answer"], NO_EVIDENCE_ANSWER)
            self.assertEqual(result["diagnostics"]["status"], "no_evidence")
            self.assertEqual(result["diagnostics"]["executed_mode"], mode)
            self.assertFalse(result["diagnostics"]["llm_called"])

    def test_history_is_isolated_from_evidence(self):
        history = [{"user_message": "What is the refund deadline?",
                    "ai_response": "Advanced said 45 days [S1] per the current provision [unverified source S4]."}]
        with patch.object(llm, "llm_call", return_value="30 days [S1].") as call:
            result = answer_from_hits("And for the follow-up?", "light", [{"node_id": 1, "text": "Indexed: 30 days"}],
                                      Mock(), llm.generate_answer, summary="Earlier we cited [S2].",
                                      recent_chats=history)
        prompt = _prompt(call)
        history_part, evidence_part = prompt.split("[Relevant Legal Context]", 1)
        self.assertTrue(history_part.startswith("[Conversation History"))
        self.assertIn("NOT legal evidence", history_part)
        self.assertIn("45 days [earlier source]", history_part)
        self.assertIn("Earlier we cited [earlier source]", history_part)
        self.assertNotIn("45 days", evidence_part)
        self.assertNotIn("[S1] per", prompt)
        self.assertEqual([item["text"] for item in result["full_laws"]], ["Indexed: 30 days"])
        self.assertIn("Conversation History", call.call_args.kwargs["messages"][0]["content"])


if __name__ == "__main__":
    unittest.main()
