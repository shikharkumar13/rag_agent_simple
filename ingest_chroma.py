"""
STEP 1 OF RAG, Bedrock + ChromaDB edition: build a searchable collection from your documents.

    load  ->  split into chunks  ->  embed with Bedrock (Titan V2)  ->  store in ChromaDB

    python ingest_chroma.py                      rebuild the collection from docs/
    python ingest_chroma.py --from-s3            download docs from S3 first (DOCS_BUCKET in .env)
    python ingest_chroma.py --scores "question"  every chunk's similarity score for one question

What ends up in chroma_db/: a small SQLite database (chroma.sqlite3) with every chunk's
text, metadata and vector, plus a folder per collection holding the vector index.
"""

import sys
import time
from pathlib import Path

import boto3
import chromadb
from chromadb.errors import NotFoundError
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

import config
from bedrock_client import embed_text, runtime

BUILT_MARKER = config.CHROMA_DIR / "built_at.txt"   # its file time = when we last built


# ---------------------------------------------------------------- 0. (Optional) get the docs from S3

def download_from_s3(bucket=config.DOCS_BUCKET, prefix=config.DOCS_PREFIX, folder=config.DOCS_DIR):
    """Copy every file under s3://bucket/prefix into docs/ (S3 = the shared source of truth)."""
    s3 = boto3.client("s3", region_name=config.AWS_REGION)
    folder.mkdir(exist_ok=True)
    count = 0
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            if obj["Key"].endswith("/"):        # a "folder" placeholder, not a file
                continue
            name = Path(obj["Key"]).name        # keep only the file name: never write outside docs/
            s3.download_file(bucket, obj["Key"], str(folder / name))
            count += 1
    print(f"[ingest] Downloaded {count} file(s) from s3://{bucket}/{prefix}")


# ---------------------------------------------------------------- 1. Load

def load_documents(folder=config.DOCS_DIR):
    """Read every .pdf / .txt / .md file. Returns [{"text": ..., "source": ...}, ...]."""
    documents = []
    for path in sorted(folder.glob("*")):
        if path.suffix.lower() == ".pdf":
            for page_number, page in enumerate(PdfReader(path).pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    documents.append({"text": text, "source": f"{path.name}, page {page_number}"})
        elif path.suffix.lower() in (".txt", ".md"):
            documents.append({"text": path.read_text(encoding="utf-8"), "source": path.name})
    return documents


# ---------------------------------------------------------------- 2. Split

def split_documents(documents, size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP):
    """The same splitter and settings as ingest.py, so the chunks are identical."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""], keep_separator="end",
    )
    chunks = []
    for doc in documents:
        for number, piece in enumerate(splitter.split_text(doc["text"])):
            chunks.append({
                "id": f"{doc['source']}#{number}",   # stable: same file + same position = same id
                "text": piece,
                "source": doc["source"],
            })
    return chunks


# ---------------------------------------------------------------- 3. The Chroma collection

def get_collection(reset=False):
    """Open (or create) our collection in chroma_db/.

    configuration={"hnsw": {"space": "cosine"}}  -> Chroma measures COSINE DISTANCE
        (0 = same direction, 1 = unrelated, 2 = opposite), so similarity = 1 - distance.
        The default is "l2" (squared straight-line distance), so say it explicitly.
    embedding_function=None  -> WE give Chroma the vectors (made by Bedrock). Without this,
        Chroma would quietly use its own small 384-number model whenever it gets plain text.
    """
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    if reset:
        try:
            client.delete_collection(config.CHROMA_COLLECTION)
        except NotFoundError:          # first run: nothing to delete yet
            pass
    return client.get_or_create_collection(
        name=config.CHROMA_COLLECTION,
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
        metadata={"embedding_model": config.EMBED_MODEL_ID, "dimensions": config.EMBED_DIMENSIONS},
    )


# ---------------------------------------------------------------- 4. Build

def build_index():
    documents = load_documents()
    if not documents:
        sys.exit(f"[ingest] No .pdf, .txt or .md files found in {config.DOCS_DIR}")
    chunks = split_documents(documents)
    print(f"[ingest] {len(documents)} document page(s) -> {len(chunks)} chunks")

    # Embed every chunk: one Bedrock call per chunk (Titan V2 takes one text per call).
    vectors = []
    for n, chunk in enumerate(chunks, start=1):
        vectors.append(embed_text(chunk["text"]))
        print(f"\r[ingest] Embedded {n}/{len(chunks)} chunks with {config.EMBED_MODEL_ID}", end="")
    print()

    # Start from an empty collection, so chunks of deleted or edited files don't linger.
    collection = get_collection(reset=True)
    batch = 100   # Chroma accepts thousands per call; small batches keep memory low
    for start in range(0, len(chunks), batch):
        part = chunks[start:start + batch]
        collection.upsert(
            ids=[c["id"] for c in part],
            documents=[c["text"] for c in part],
            embeddings=vectors[start:start + batch],
            metadatas=[{"source": c["source"]} for c in part],
        )
    BUILT_MARKER.write_text(time.ctime(), encoding="utf-8")
    print(f"[ingest] Stored {collection.count()} chunks in {config.CHROMA_DIR}/ "
          f"(collection '{config.CHROMA_COLLECTION}')")


# ---------------------------------------------------------------- Same names as ingest.py

def index_exists():
    return BUILT_MARKER.exists() and get_collection().count() > 0


def docs_changed_since_index():
    built_at = BUILT_MARKER.stat().st_mtime
    paths = [config.DOCS_DIR, *config.DOCS_DIR.glob("*")]
    return any(path.stat().st_mtime > built_at for path in paths)


def get_embeddings():
    """main.py / app.py call this to warm up. Here that just creates the Bedrock client."""
    return runtime()


# ---------------------------------------------------------------- Command line

if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--scores":
        question = " ".join(sys.argv[2:])
        collection = get_collection()
        result = collection.query(query_embeddings=[embed_text(question)],
                                  n_results=collection.count(),
                                  include=["documents", "metadatas", "distances"])
        for text, meta, distance in zip(result["documents"][0], result["metadatas"][0], result["distances"][0]):
            print(f"{1 - distance:.3f}  [{meta['source']}]  {text[:70].replace(chr(10), ' ')}...")
    else:
        if "--from-s3" in sys.argv:
            if not config.DOCS_BUCKET:
                sys.exit("[ingest] Set DOCS_BUCKET in .env first")
            download_from_s3()
        build_index()
