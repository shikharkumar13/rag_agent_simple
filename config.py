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
                      # Measured on the sample docs: every real question's best chunk scored
                      # 0.57 or more, every off-topic one 0.52 or less (see each chunk's score
                      # with: python ingest.py --scores "your question").
                      # The right value depends on CHUNK_SIZE too, so re-check after changing it.
                      # Too high and eval.py's context recall drops; too low and its off-topic
                      # questions start finding passages. Tune it for YOUR docs with eval.py.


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


# ---------------------------------------------------------------- Evaluation (eval.py, RAGAS)
EVAL_MODEL = os.getenv("EVAL_MODEL", OPENAI_MODEL)   # the "judge" that scores the answers
EVAL_EMBEDDING_MODEL = "text-embedding-3-small"     # used by RAGAS's answer relevance score
