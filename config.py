import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
except ImportError:
    pass

BASE = Path(__file__).parent
DATA_DIR = BASE / "data"               # markdown knowledge base
CHROMA_DIR = BASE / "chroma_db"        # persisted vector store
CHUNKS_FILE = BASE / "chunks.jsonl"    # chunk dump, reused for BM25
TICKETS_FILE = BASE / "tickets.json"   # mock support ticket store
COLLECTION = "nova_support"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
# bge models work best when *queries* (not documents) get this prefix
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

MAX_CHARS = 900          # target upper bound per chunk
OVERLAP_MAX_CHARS = 300  # carry the last block into the next chunk if it is this short

# Retrieval & confidence defaults
DEFAULT_TOP_K = 4
RRF_K = 60
HYBRID_CANDIDATES = 12
MIN_VECTOR_SIMILARITY = 0.42   # minimum dense cosine similarity for "I don't know" gate
MIN_RERANK_PROB = 0.12         # minimum sigmoid(rerank_score) when reranker is enabled

# Bank contact constants (fictional Nova Bank)
HELPLINE_NUMBER = "1800-123-4567"
SUPPORT_EMAIL = "care@novabank.example"
CYBERCRIME_HELPLINE = "1930"

# LLM backend configuration
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto").lower()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
