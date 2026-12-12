"""
Every setting for the project lives in this one file.

Want to fetch more passages, use a different model, or switch off self-critique?
Change a value here. No other file needs to change.

Secrets (your API key) are NOT written here. They are read from a `.env` file,
which is never committed to git. See `.env.example`.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# The folder this file lives in. Every path below is built from it, so the app
# works no matter which folder you run `python main.py` from.
HERE = Path(__file__).parent

# Read KEY=value lines from .env into environment variables (if the file exists).
load_dotenv(HERE / ".env")


# ---------------------------------------------------------------- Files and folders
DOCS_DIR = HERE / "docs"                    # put your .pdf / .txt / .md files here
INDEX_DIR = HERE / "index"                  # created by ingest.py
HISTORY_FILE = HERE / "chat_history.json"   # created on your first question
MODEL_CACHE_DIR = HERE / ".fastembed_cache" # the embedding model is downloaded here once


# ---------------------------------------------------------------- Step 1: ingest
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"  # small, free, runs on your own computer
CHUNK_SIZE = 500      # characters per chunk (roughly 3-5 sentences)
CHUNK_OVERLAP = 50    # characters repeated between neighbouring chunks


# ---------------------------------------------------------------- Step 2: retrieve
TOP_K = 4             # how many of the closest chunks to look at
MIN_SCORE = 0.55      # ignore chunks less similar than this (0 = unrelated, 1 = identical)
                      # Measured with eval.py on the sample docs: every real question's best
                      # chunk scored 0.57 or more, every off-topic one 0.52 or less.
                      # The right value depends on CHUNK_SIZE too, so re-check after changing it.
                      # Tune it for YOUR docs: add questions to eval_questions.json, run eval.py


# ---------------------------------------------------------------- Step 3: generate
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
TEMPERATURE = None     # low = factual and consistent, high = creative
                      # Reasoning models (gpt-5..., o3, o4-mini) reject this setting:
                      # set it to None if you switch OPENAI_MODEL to one of those.

# OFFLINE_MODE=true in .env means "never call OpenAI" (free, and works without internet).
OFFLINE_MODE = os.getenv("OFFLINE_MODE", "false").strip().lower() == "true"

# We only use the AI if we have a key AND offline mode is off.
USE_AI = bool(OPENAI_API_KEY) and not OFFLINE_MODE


# ---------------------------------------------------------------- Step 4: self-critique
USE_SELF_CRITIQUE = True   # a second AI call that grades the answer and fixes weak ones
CRITIQUE_PASS_SCORE = 7    # scores from 1-10; anything below this gets replaced


# ---------------------------------------------------------------- Memory
HISTORY_WINDOW = 6         # recent messages the AI sees (6 = the last 3 questions + 3 answers)
MAX_SAVED_MESSAGES = 50    # older messages are deleted so the file can't grow forever


# ---------------------------------------------------------------- Safety
MIN_QUESTION_WORDS = 2
MAX_QUESTION_CHARS = 1000
MIN_ANSWER_CHARS = 2       # "78%" is a perfectly good answer, so only reject (nearly) empty ones


# ================================================================ Amazon Bedrock + ChromaDB
# Used only when LLM_PROVIDER=bedrock (in .env). The OpenAI settings above are then ignored.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").strip().lower()   # "openai" or "bedrock"

AWS_REGION = os.getenv("AWS_REGION", "us-east-1")       # where your Bedrock models live

# Embeddings: Amazon Titan Text Embeddings V2 (replaces the local FastEmbed model)
EMBED_MODEL_ID = os.getenv("BEDROCK_EMBED_MODEL", "amazon.titan-embed-text-v2:0")
EMBED_DIMENSIONS = 1024      # Titan V2 can return 256, 512 or 1024 numbers per text

# Chat model: an inference-profile ID (note the "us." prefix). Look yours up with:
#   aws bedrock list-inference-profiles --region us-east-1
CHAT_MODEL_ID = os.getenv("BEDROCK_CHAT_MODEL", "us.anthropic.claude-sonnet-4-6")
MAX_TOKENS = 800             # ALWAYS set: the default reserves the model's maximum

# ChromaDB: the vector database (replaces the FAISS index/ folder)
CHROMA_DIR = HERE / "chroma_db"
CHROMA_COLLECTION = "rag_docs"
CHROMA_MIN_SCORE = float(os.getenv("CHROMA_MIN_SCORE", "0.30"))   # a starting guess: tune it with eval_bedrock.py

# Which vector database Path A uses: "chroma" (chroma_db/ folder) or "pgvector" (Aurora PostgreSQL)
VECTOR_STORE = os.getenv("VECTOR_STORE", "chroma").strip().lower()

# Path C: Amazon Aurora PostgreSQL + pgvector, reached through the RDS Data API (section C).
# Same Titan vectors and same cosine distance as Chroma, so CHROMA_MIN_SCORE applies unchanged.
PG_CLUSTER_ARN = os.getenv("PG_CLUSTER_ARN", "")   # arn:aws:rds:<region>:<account>:cluster:rag-pg
PG_SECRET_ARN = os.getenv("PG_SECRET_ARN", "")     # the Secrets Manager secret of the rag_app user
PG_DATABASE = os.getenv("PG_DATABASE", "postgres")

# Optional: keep the documents in S3 and download them before ingesting
DOCS_BUCKET = os.getenv("DOCS_BUCKET", "")
DOCS_PREFIX = os.getenv("DOCS_PREFIX", "docs/")

# Optional: an Amazon Bedrock Guardrail (section 8). Leave the ID empty to skip it.
GUARDRAIL_ID = os.getenv("BEDROCK_GUARDRAIL_ID", "")
GUARDRAIL_VERSION = os.getenv("BEDROCK_GUARDRAIL_VERSION", "1")

if LLM_PROVIDER == "bedrock":
    # No API key on Bedrock: boto3 finds your AWS credentials (profile, or an IAM role on AWS).
    USE_AI = not OFFLINE_MODE
