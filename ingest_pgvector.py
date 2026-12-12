"""
STEP 1 OF RAG, Path C: the same pipeline as ingest_chroma.py, but the vectors live in
Amazon Aurora PostgreSQL with the pgvector extension instead of a local chroma_db/ folder.

    load  ->  split into chunks  ->  embed with Bedrock (Titan V2)  ->  INSERT into rag.chunks

    python ingest_pgvector.py                      rebuild the table from docs/
    python ingest_pgvector.py --from-s3            download docs from S3 first (DOCS_BUCKET in .env)
    python ingest_pgvector.py --scores "question"  every chunk's similarity score for one question

How we talk to the database: the RDS DATA API. It runs SQL over HTTPS, signed with your normal
AWS credentials (profile on a laptop, IAM role on EC2 or Lambda). So there is no database driver,
no network/VPC setup, and no password in this code: the Data API reads the database password
from a Secrets Manager secret that only your IAM identity may open.

Run pgvector_setup.sql once (as the admin user) before the first build.
"""

import json
import sys
import time
from functools import lru_cache

import boto3
from botocore.config import Config

import config
from bedrock_client import embed_text, runtime
# Same loader, splitter and S3 download as Path A, so both paths get identical chunks.
from ingest_chroma import download_from_s3, load_documents, split_documents

TABLE = "rag.chunks"
BATCH = 20   # rows per INSERT request: each row carries ~20 KB of vector text, so keep requests small


# ---------------------------------------------------------------- Talking to Aurora (Data API)

@lru_cache(maxsize=1)
def data_api():
    """A client for the `rds-data` endpoint. Long read timeout: a paused cluster takes ~15-30 s to wake."""
    return boto3.client("rds-data", region_name=config.AWS_REGION,
                        config=Config(read_timeout=70, retries={"max_attempts": 5, "mode": "standard"}))


def param(name, value):
    """Data API parameters are typed: {"name": ..., "value": {"stringValue": ...}} and so on."""
    if isinstance(value, bool):
        return {"name": name, "value": {"booleanValue": value}}
    if isinstance(value, int):
        return {"name": name, "value": {"longValue": value}}
    if isinstance(value, float):
        return {"name": name, "value": {"doubleValue": value}}
    return {"name": name, "value": {"stringValue": str(value)}}


def as_vector(numbers):
    """pgvector reads a vector from text like '[0.1,-0.2,...]'. The SQL casts it: CAST(:v AS vector)."""
    return json.dumps(numbers)


def run_sql(sql, params=None, param_sets=None, transaction_id=None):
    """Run one SQL statement through the Data API. Returns the result rows as a list of dicts.

    sql          the statement, with :name placeholders (never paste values into the SQL text)
    params       for one statement: [param("k", 4), ...]
    param_sets   for a batch: one parameter list per row, all sent in a single request
    """
    request = {"resourceArn": config.PG_CLUSTER_ARN, "secretArn": config.PG_SECRET_ARN,
               "database": config.PG_DATABASE, "sql": sql}
    if transaction_id:
        request["transactionId"] = transaction_id
    for attempt in range(8):
        try:
            if param_sets is not None:
                data_api().batch_execute_statement(parameterSets=param_sets, **request)
                return []
            response = data_api().execute_statement(parameters=params or [], formatRecordsAs="JSON", **request)
            # formattedRecords is a JSON string such as '[{"id": "...", "distance": 0.41}]',
            # present only for statements that return rows (SELECT).
            return json.loads(response.get("formattedRecords") or "[]")
        except data_api().exceptions.DatabaseResumingException:
            # Aurora Serverless v2 with a 0-ACU minimum pauses when idle. The first request wakes it.
            print(f"[pgvector] Aurora is resuming from auto-pause (attempt {attempt + 1}), waiting 5 s...")
            time.sleep(5)
    raise RuntimeError("Aurora did not resume in time; try again in a minute")


# ---------------------------------------------------------------- A Chroma-shaped view of the table

class PgVectorCollection:
    """Answers the two questions rag_bedrock.py and eval_bedrock.py ask a Chroma collection,
    count() and query(), with the same result shape, so they work unchanged on Aurora."""

    def count(self):
        return run_sql(f"SELECT count(*) AS n FROM {TABLE}")[0]["n"]

    def query(self, query_embeddings, n_results, include=None):
        """Nearest chunks by cosine distance. `<=>` is pgvector's cosine-distance operator:
        0 = same direction, 1 = unrelated, 2 = opposite: exactly what Chroma's "cosine" space reports."""
        result = {"ids": [], "documents": [], "metadatas": [], "distances": []}
        order_by = "embedding <=> CAST(:q AS vector)"      # matches the HNSW index -> fast, approximate
        if n_results > 40:
            # The HNSW index hands back at most 40 rows (pgvector's hnsw.ef_search default).
            # "+ 0" makes an expression the index can't serve, so Postgres scores every row exactly.
            order_by = f"({order_by}) + 0"
        for vector in query_embeddings:
            rows = run_sql(
                f"""SELECT id, source, chunk, embedding <=> CAST(:q AS vector) AS distance
                    FROM {TABLE}
                    ORDER BY {order_by}
                    LIMIT :k""",
                [param("q", as_vector(vector)), param("k", int(n_results))],
            )
            result["ids"].append([r["id"] for r in rows])
            result["documents"].append([r["chunk"] for r in rows])
            result["metadatas"].append([{"source": r["source"]} for r in rows])
            result["distances"].append([float(r["distance"]) for r in rows])
        return result


@lru_cache(maxsize=1)
def get_collection():
    return PgVectorCollection()


# ---------------------------------------------------------------- Build

def build_index():
    documents = load_documents()
    if not documents:
        sys.exit(f"[ingest] No .pdf, .txt or .md files found in {config.DOCS_DIR}")
    chunks = split_documents(documents)
    print(f"[ingest] {len(documents)} document page(s) -> {len(chunks)} chunks")

    # Embed everything BEFORE touching the database, so the table is only locked for a moment.
    vectors = []
    for n, chunk in enumerate(chunks, start=1):
        vectors.append(embed_text(chunk["text"]))
        print(f"\r[ingest] Embedded {n}/{len(chunks)} chunks with {config.EMBED_MODEL_ID}", end="")
    print()

    # Replace the table's contents in ONE transaction: an app searching while we rebuild sees
    # either all the old rows or all the new ones, never a half-empty table.
    tx = data_api().begin_transaction(resourceArn=config.PG_CLUSTER_ARN, secretArn=config.PG_SECRET_ARN,
                                      database=config.PG_DATABASE)["transactionId"]
    try:
        run_sql("DELETE FROM rag.meta WHERE key = 'built_at'", transaction_id=tx)
        run_sql(f"DELETE FROM {TABLE}", transaction_id=tx)
        for start in range(0, len(chunks), BATCH):
            run_sql(
                f"INSERT INTO {TABLE} (id, source, chunk, embedding) VALUES (:id, :source, :chunk, CAST(:embedding AS vector))",
                param_sets=[[param("id", c["id"]), param("source", c["source"]), param("chunk", c["text"]),
                             param("embedding", as_vector(v))]
                            for c, v in zip(chunks[start:start + BATCH], vectors[start:start + BATCH])],
                transaction_id=tx,
            )
        run_sql("INSERT INTO rag.meta (key, value) VALUES ('built_at', :t) "
                "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
                [param("t", repr(time.time()))], transaction_id=tx)
        data_api().commit_transaction(resourceArn=config.PG_CLUSTER_ARN, secretArn=config.PG_SECRET_ARN,
                                      transactionId=tx)
    except Exception:
        data_api().rollback_transaction(resourceArn=config.PG_CLUSTER_ARN, secretArn=config.PG_SECRET_ARN,
                                        transactionId=tx)
        raise
    print(f"[ingest] Stored {get_collection().count()} chunks in Aurora table {TABLE}")


# ---------------------------------------------------------------- Same names as ingest.py / ingest_chroma.py

def built_at():
    rows = run_sql("SELECT value FROM rag.meta WHERE key = 'built_at'")
    return float(rows[0]["value"]) if rows else None


def index_exists():
    return built_at() is not None and get_collection().count() > 0


def docs_changed_since_index():
    built = built_at() or 0
    paths = [config.DOCS_DIR, *config.DOCS_DIR.glob("*")]
    return any(path.stat().st_mtime > built for path in paths)


def get_embeddings():
    """main.py / app.py call this to warm up. Here that just creates the Bedrock client."""
    return runtime()


# ---------------------------------------------------------------- Command line

if __name__ == "__main__":
    if not (config.PG_CLUSTER_ARN and config.PG_SECRET_ARN):
        sys.exit("[ingest] Set PG_CLUSTER_ARN and PG_SECRET_ARN in .env first (section C.6)")
    if len(sys.argv) >= 3 and sys.argv[1] == "--scores":
        question = " ".join(sys.argv[2:])
        collection = get_collection()
        result = collection.query(query_embeddings=[embed_text(question)], n_results=collection.count())
        for text, meta, distance in zip(result["documents"][0], result["metadatas"][0], result["distances"][0]):
            print(f"{1 - distance:.3f}  [{meta['source']}]  {text[:70].replace(chr(10), ' ')}...")
    else:
        if "--from-s3" in sys.argv:
            if not config.DOCS_BUCKET:
                sys.exit("[ingest] Set DOCS_BUCKET in .env first")
            download_from_s3()
        build_index()
