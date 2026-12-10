import os
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://admin").rstrip("/")
CLIENT_BASE_URL = os.getenv("CLIENT_BASE_URL", "http://chat").rstrip("/")
API_TOKEN = os.getenv("API_TOKEN", "")
AUTH_HEADERS = {"Authorization": f"Bearer {API_TOKEN}"}
# Chat's internal API uses the shared RAG service token, separate from Admin.
_chat_token = os.getenv("RAG_INBOUND_TOKEN", "")
CHAT_AUTH_HEADERS = {"Authorization": f"Bearer {_chat_token}"} if _chat_token else {}

CANDIDATE_K = 20
TOP_K = 3
CASELAW_CANDIDATE_K = 15
CASELAW_TOP_K = 3
# Minimum bge-reranker-base score (sigmoid, 0-1) for a statute or case-law chunk to be used
# as evidence in either chat mode. Measured on labelled fixtures (2026-12-10): off-topic
# questions scored <= 0.0006, genuinely relevant pairs >= 0.0125. 0.005 sits in that gap.
# It rejects off-topic questions; it does not remove same-topic noise. Re-validate on the
# production corpus and override with RERANK_MIN_SCORE if needed (0 disables the cutoff).
RERANK_MIN_SCORE = float(os.getenv("RERANK_MIN_SCORE", "0.005"))
SUMMARIZE_THRESHOLD = 5

# Discovery: act-level FAISS — how many acts to retrieve as candidates
ACT_CANDIDATE_K = 50
# Cosine similarity threshold: acts below this score are excluded (0–1 scale)
ACT_SCORE_THRESHOLD = float(os.getenv("ACT_SCORE_THRESHOLD", "0.25"))
# Per-act, how many statute chunks to surface as evidence
EVIDENCE_TOP_K = 2

INDEX_DIR = os.getenv("INDEX_DIR", "faiss_index")
os.makedirs(INDEX_DIR, mode=0o750, exist_ok=True)

# Statute index
INDEX_PATH = f"{INDEX_DIR}/legal.index"
CHUNKS_PATH = f"{INDEX_DIR}/chunks.pkl"
BM25_CORPUS_PATH = f"{INDEX_DIR}/bm25_corpus.pkl"

# Case law index (separate store, separate search)
CASELAW_INDEX_PATH = f"{INDEX_DIR}/caselaw.index"
CASELAW_CHUNKS_PATH = f"{INDEX_DIR}/caselaw_chunks.pkl"
CASELAW_BM25_PATH = f"{INDEX_DIR}/caselaw_bm25.pkl"

# Act-level metadata index (one vector per act, for discovery queries)
ACT_INDEX_PATH = f"{INDEX_DIR}/act_meta.index"
ACT_RECORDS_PATH = f"{INDEX_DIR}/act_meta_records.pkl"
