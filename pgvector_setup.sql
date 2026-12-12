-- Path C: prepare an Aurora PostgreSQL database for the RAG agent (run ONCE, as the admin user).
--
-- Where to run it: RDS console -> Query editor -> connect to the cluster with the ADMIN secret
-- (the one Aurora created for you), database "postgres". Paste one block at a time and press Run.
--
-- What it creates:
--   the pgvector extension   -> a new column type, vector(n), plus distance operators and indexes
--   schema rag               -> a folder for our tables, separate from anything else in the database
--   table rag.chunks         -> one row per chunk: id, source, text, and its 1024-number embedding
--   table rag.meta           -> small key/value facts, e.g. when the table was last built
--   role rag_app             -> the database user the app logs in as: it can read and write rows, nothing else


-- 1. Turn on pgvector (Aurora ships it; it just has to be enabled once per database)
CREATE EXTENSION IF NOT EXISTS vector;
SELECT extversion FROM pg_extension WHERE extname = 'vector';   -- shows the pgvector version


-- 2. Our schema and tables
CREATE SCHEMA IF NOT EXISTS rag;

CREATE TABLE IF NOT EXISTS rag.chunks (
    id        text PRIMARY KEY,         -- "pebblebrook_handbook.md#7": file + position, like Chroma's ids
    source    text NOT NULL,            -- the file name (and page, for PDFs)
    chunk     text NOT NULL,            -- the chunk's text
    embedding vector(1024) NOT NULL     -- Titan Text Embeddings V2, 1024 dimensions
);

CREATE TABLE IF NOT EXISTS rag.meta (
    key   text PRIMARY KEY,
    value text NOT NULL
);


-- 3. The vector index: HNSW, the same kind of index Chroma builds, measuring COSINE distance.
--    vector_cosine_ops makes the index serve queries that sort by  embedding <=> question.
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON rag.chunks USING hnsw (embedding vector_cosine_ops);


-- 4. A least-privilege user for the app. Choose your own long password, and put the SAME
--    password in the Secrets Manager secret "rag-pg-app" (section C.4).
--    The Data API only accepts SCRAM passwords, so we ask for that encryption explicitly.
DO $$
BEGIN
    SET LOCAL password_encryption = 'scram-sha-256';
    CREATE ROLE rag_app LOGIN PASSWORD 'choose-a-long-random-password';
END
$$;

GRANT USAGE ON SCHEMA rag TO rag_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON rag.chunks, rag.meta TO rag_app;
