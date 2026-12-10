"""Evidence assembly for the two chat context modes.

light    – the retrieved RAG chunks only (exact duplicates removed). No database calls.
advanced – the same retrieved chunks, each statute hit replaced by its current database
           record, plus bounded expansion: other subsections of the containing provision
           (e.g. exceptions) and direct cross-references. Never recursive.

Both modes hand their candidates to the same answer generator, which applies the prompt
token budget. Candidates are ordered by priority (retrieved records first, then
subsections, then cross-references) so budget trimming drops the least direct text first.
"""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

# Bounded concurrency towards legal_admin (one HTTP call per distinct retrieved node).
_executor = ThreadPoolExecutor(max_workers=4)
MAX_REFERENCES = 8          # cross-references across the whole answer
MAX_SUBSECTIONS = 12        # sibling/child subsections across the whole answer
MAX_EXPANDED_RECORDS = 24   # every database-sourced block (provisions + subsections + references)

NO_EVIDENCE_ANSWER = (
    "I could not find legal provisions in the available sources that are sufficiently relevant "
    "to this question, so I cannot give a reliable answer. Try rephrasing it, or name the Act "
    "or section you are asking about."
)

_FALLBACK_REASONS = {"lookup_failed_used_index", "missing_node_id"}


def dedupe_chunks(matched):
    """Drop exact duplicate chunks, keeping the first (best-ranked) copy.

    Two chunks are duplicates only when they come from the same source record and have the
    same text; different passages of one provision are kept.
    """
    seen, unique = set(), []
    for item in matched:
        item = item if isinstance(item, dict) else {"text": item}
        key = (item.get("source"), str(item.get("node_id") or ""), str(item.get("case_law_id") or ""),
               " ".join(str(item.get("text", "")).split()))
        if key in seen:
            continue
        seen.add(key)
        unique.append({**item, "evidence_kind": "chunk"})
    return unique


def assemble_evidence(mode, matched, lookup):
    indexed = dedupe_chunks(matched)
    if mode == "light":
        return indexed, []

    ids = dict.fromkeys(str(item["node_id"]) for item in indexed if item.get("node_id"))
    pending = {node_id: _executor.submit(lookup, node_id) for node_id in ids}
    primary, subsections, references, issues = [], [], [], []
    seen = set()
    for item in indexed:
        node_id = str(item.get("node_id") or "")
        if not node_id:
            primary.append(item)
            if item.get("source") != "caselaw":
                issues.append({"reason": "missing_node_id"})
            continue
        if node_id in seen:
            continue
        seen.add(node_id)
        result = pending[node_id].result()
        if result.get("error") == "missing":
            issues.append({"node_id": node_id, "reason": "missing_record_omitted"})
            continue
        if not result.get("law_text") or str(result.get("node_id", node_id)) != node_id:
            issues.append({"node_id": node_id, "reason": "lookup_failed_used_index"})
            primary.extend(chunk for chunk in indexed if str(chunk.get("node_id")) == node_id)
            continue
        primary.append(_live_block(result, node_id, "provision", item))
        subsections.extend((node_id, sub) for sub in result.get("subsections", []))
        references.extend((node_id, ref) for ref in result.get("cross_references", []))
        for flag in ("subsections_limited", "references_limited"):
            if result.get(flag):
                issues.append({"node_id": node_id, "reason": flag})
        if result.get("missing_references"):
            issues.append({"node_id": node_id, "reason": "missing_references", "count": result["missing_references"]})

    expanded = sum(item["evidence_kind"] == "provision" for item in primary)
    for kind, records, limit in (("subsection", subsections, MAX_SUBSECTIONS),
                                 ("cross_reference", references, MAX_REFERENCES)):
        included = 0
        for related_to, record in records:
            node_id = str(record.get("node_id") or "")
            if not node_id or node_id in seen or not record.get("law_text"):
                continue
            if included >= limit or expanded >= MAX_EXPANDED_RECORDS:
                issues.append({"reason": f"{kind}_budget"})
                break
            seen.add(node_id)
            included += 1
            expanded += 1
            primary.append({**_live_block(record, node_id, kind), "related_to": related_to})
    return primary, issues


def _live_block(record, node_id, kind, retrieved=None):
    block = {
        "source": "statute",
        "node_id": node_id,
        "text": record["law_text"],
        "evidence_kind": kind,
        **{key: record[key] for key in (
            "act_id", "node_type", "node_no", "parent_node_id",
            "version_no", "effective_date", "repealed_date", "status", "updated_at", "reference_type",
        ) if record.get(key) is not None},
    }
    if retrieved and retrieved.get("rerank_score") is not None:
        block["rerank_score"] = retrieved["rerank_score"]
    return block


def execution_status(mode, evidence, issues, omitted):
    """Return (executed_mode, status) describing what really reached the model."""
    if not evidence:
        return mode, "no_evidence"
    if mode == "light":
        return "light", "reduced" if omitted else "complete"
    expanded = any(item["evidence_kind"] != "chunk" for item in evidence)
    failed = any(issue["reason"] in _FALLBACK_REASONS for issue in issues)
    if not expanded and failed:
        return "advanced_fallback", "fallback"
    if failed or issues or omitted:
        return "advanced_partial", "partial" if failed or any(
            issue["reason"] == "missing_record_omitted" for issue in issues) else "reduced"
    return "advanced", "complete"


def answer_from_hits(question, mode, hits, lookup, generate, summary=None, recent_chats=None):
    start = perf_counter()
    candidates, issues = assemble_evidence(mode, hits, lookup)
    expansion_ms = round((perf_counter() - start) * 1000, 2) if mode == "advanced" else 0
    start = perf_counter()
    if candidates:
        answer, evidence, prompt_metrics = generate(question, candidates, summary, recent_chats)
    else:
        # No relevant evidence: answer deterministically instead of letting the model improvise.
        answer, evidence, prompt_metrics = NO_EVIDENCE_ANSWER, [], {
            "estimated_legal_context_tokens": 0, "omitted_sources": [], "history_blocks_omitted": 0,
            "citations": [], "unsupported_citation_labels": [],
        }
    generation_ms = round((perf_counter() - start) * 1000, 2)
    counts = {kind: sum(item["evidence_kind"] == kind for item in evidence)
              for kind in ("chunk", "provision", "subsection", "cross_reference")}
    executed_mode, status = execution_status(mode, evidence, issues, prompt_metrics["omitted_sources"])
    return {
        "answer": answer,
        "context_mode": mode,
        "full_laws": evidence,
        "retrieved_items": len(hits),
        "context_items": len(evidence),
        "diagnostics": {
            "route": "standard",
            "executed_mode": executed_mode,
            "status": status,
            "retrieved_chunks": len(hits),
            "unique_chunks": len(dedupe_chunks(hits)),
            "context_items": len(evidence),
            "indexed_chunks": counts["chunk"],
            "full_provisions": counts["provision"],
            "subsections": counts["subsection"],
            "cross_references": counts["cross_reference"],
            "llm_called": bool(candidates),
            "expansion_ms": expansion_ms,
            "generation_ms": generation_ms,
            "issues": issues,
            **prompt_metrics,
        },
    }
