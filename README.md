# Simple RAG Agent (beginner version)

Chat with your own documents. A beginner-friendly version of `../RAG_AGENT_CODE`:
the same core ideas in plain Python you can read in one sitting. It uses two LangChain
building blocks, `RecursiveCharacterTextSplitter` and the `FAISS` vector store, but no
LangChain chains, no LangGraph and no web server.

**Open `explain.html` in your browser for the full, illustrated walkthrough.**

```
docs/*.pdf, *.txt
   │  python ingest.py      (once)
   ▼
load → split into chunks → embed (text → numbers) → FAISS index/
                                                      │
You: "What was the efficacy rate of T001?"            │
   │  python main.py        (every question)          ▼
safety check → retrieve closest chunks → OpenAI writes answer → self-critique → safety check → remember
                                                                                   │
Agent: "The efficacy rate of clinical trial T001 was 78%."   Sources: T001_clinical_trial_report.pdf, page 1
```

## Quick start

```bash
cd rag_agent_simple
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env          # then paste your key from https://platform.openai.com/api-keys
python main.py                # builds the index on first run, then starts the chat
python -m streamlit run app.py   # or chat in the browser (http://localhost:8501)
```

No API key? It still works: it runs in **offline mode** and answers with the matching passages.

## Files

| File | What it does |
|---|---|
| `config.py` | Every setting in one place (chunk size, top-k, model name…) |
| `prompts.py` | Every piece of text sent to the AI |
| `ingest.py` | Step 1: load docs → chunks (`RecursiveCharacterTextSplitter`) → embeddings → FAISS index in `index/` |
| `rag.py` | Step 2: retrieve → generate → self-critique |
| `safety.py` | Guardrails: block tricks, hide personal data |
| `memory.py` | Remembers the conversation in `chat_history.json` |
| `main.py` | The terminal chat loop that ties it all together |
| `test_basics.py` | 25 tests, no API key or internet needed: `pytest -q` |
| `eval.py` | Measures search quality on `eval_questions.json` (no key needed): `python eval.py` |
| `docs/` | Sample files: a trial report (PDF), a short biography, and a fictional company handbook |

## Amazon Bedrock + ChromaDB edition

The same chatbot can run on AWS: ChromaDB stores the vectors, Amazon Titan Text Embeddings V2
makes them, and Claude on Amazon Bedrock writes the answers. No API key is needed: it uses your
AWS credentials (or an IAM role on AWS). **Open `explain_bedrock.html` for the full step-by-step
guide**, from IAM setup to Knowledge Bases, Lambda, EC2 and cleanup.

```bash
pip install -r requirements-bedrock.txt
cat env-bedrock.example >> .env      # then edit: set LLM_PROVIDER=bedrock, your model ID, AWS_PROFILE
python ingest_chroma.py              # docs/ -> chunks -> Titan vectors -> chroma_db/
python eval_bedrock.py               # pick CHROMA_MIN_SCORE for Titan's scores
python main.py                       # or: python -m streamlit run app.py
uvicorn api:app --port 8000          # HTTP API: POST /ask
```

| File | What it does |
|---|---|
| `bedrock_client.py` | The only file that calls Bedrock: `embed_text()` (Titan V2) and `ask_ai()` (Converse API) |
| `ingest_chroma.py` | Load → split → embed with Bedrock → store in ChromaDB (`--from-s3`, `--scores "question"`) |
| `rag_bedrock.py` | `rag.py` with ChromaDB search and Bedrock answers; same pipeline and self-critique |
| `eval_bedrock.py` | Calibrates `CHROMA_MIN_SCORE` for Titan embeddings |
| `api.py` | FastAPI HTTP API in front of the pipeline (`POST /ask`, `GET /health`) |
| `lambda_function.py` | AWS Lambda handler that answers from a Bedrock Knowledge Base (RetrieveAndGenerate) |
| `ingest_pgvector.py` | Path C: the same ingestion, storing vectors in Aurora PostgreSQL + pgvector via the RDS Data API |
| `pgvector_setup.sql` | Path C: run once as the database admin (pgvector extension, `rag.chunks` table, HNSW index, `rag_app` user) |

`LLM_PROVIDER=bedrock` in `.env` switches `main.py` and `app.py` to these files; leave it unset
to keep the original OpenAI + FAISS version.

**Path C (optional):** set `VECTOR_STORE=pgvector` plus `PG_CLUSTER_ARN`, `PG_SECRET_ARN` and
`PG_DATABASE` to keep the vectors in Amazon Aurora PostgreSQL instead of `chroma_db/`. Run
`pgvector_setup.sql` once, then `python ingest_pgvector.py`. Section C of `explain_bedrock.html` walks through it.

## Useful commands

```bash
python ingest.py                                  # rebuild the index by hand (main.py also does it when docs/ change)
python ingest.py --scores "when was Reagan born"  # every chunk's similarity score for one question
pytest -q                                         # run the tests
python eval.py                                    # score search quality (re-run after changing settings or docs/)
```

While chatting: `/clear` forgets the conversation, `quit` exits.

## Good to know

- `index/index.pkl` is a Python pickle file, which is why `load_index()` passes
  `allow_dangerous_deserialization=True`. That's safe only because `ingest.py` wrote it:
  never load an index someone else gives you.
- `FAISS` and `FastEmbedEmbeddings` come from `langchain-community`, which LangChain
  stopped maintaining in 2026. It still works (the full `RAG_AGENT_CODE` uses the same
  imports), but recent versions print a `DeprecationWarning` when you run
  `python ingest.py` or `pytest`. That warning is expected.
