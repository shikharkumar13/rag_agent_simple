"""
STEP 1 OF RAG: build a searchable index from your documents.

    load  ->  split into chunks  ->  embed (text -> numbers)  ->  save a FAISS index

Run it once, and again whenever you add or change files in docs/
(main.py also does this for you when it notices docs/ changed):

    python ingest.py
    python ingest.py --scores "what was the efficacy rate?"   (every chunk's score for one question)

Two LangChain building blocks do the heavy lifting:
    RecursiveCharacterTextSplitter   cuts documents into chunks at natural break points
    FAISS                            stores the vectors and finds the closest ones fast

What ends up in index/:
    index.faiss   the vectors (384 numbers per chunk), in FAISS's own format
    index.pkl     the chunk texts and their sources (a Python "pickle" file)
    chunks.json   a readable copy of the chunks, only for you to open and look at
"""

import json
import sys
from functools import lru_cache

from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

import config

# How FAISS scores a chunk: the inner (dot) product of its vector and the question's.
# Our embedding model returns vectors of length 1, so this equals cosine similarity:
# 1.0 = same meaning, higher = closer. (FAISS's default is a DISTANCE, where lower = closer.)
DISTANCE = DistanceStrategy.MAX_INNER_PRODUCT


# ---------------------------------------------------------------- 1. Load

def load_documents(folder=config.DOCS_DIR):
    """Read every .pdf / .txt / .md file into LangChain Documents.

    A Document is just text (`page_content`) plus a `metadata` dict. We record
    where the text came from in metadata["source"]; the splitter copies it onto
    every chunk, so each answer can say where it came from.
    """
    documents = []
    for path in sorted(folder.glob("*")):   # glob, unlike iterdir, gives [] if docs/ is missing
        if path.suffix.lower() == ".pdf":
            # One Document per page, so answers can say which page they came from.
            for page_number, page in enumerate(PdfReader(path).pages, start=1):
                text = page.extract_text() or ""   # a scanned (image-only) page gives ""
                if text.strip():
                    documents.append(Document(page_content=text,
                                              metadata={"source": f"{path.name}, page {page_number}"}))
        elif path.suffix.lower() in (".txt", ".md"):
            documents.append(Document(page_content=path.read_text(encoding="utf-8"),
                                      metadata={"source": path.name}))
    return documents


# ---------------------------------------------------------------- 2. Split

def split_documents(documents, size, overlap):
    """Cut documents into chunks of at most `size` characters.

    "Recursive" means the splitter tries the separators below in order. It
    splits at blank lines (paragraphs) first; any piece that is still too long
    is split at line breaks, then at sentence ends, then at spaces, and only as
    a last resort in the middle of a word. So chunks follow the document's own
    structure wherever they can.

    `overlap` is a MAXIMUM: the splitter only repeats whole pieces (a heading,
    a sentence, a word) that fit inside it. On the sample docs that means only
    short section headings get repeated: sentences are longer than 50
    characters. That's fine, because the cuts already fall between paragraphs
    and sentences, so a fact is rarely cut in half in the first place.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator="end",   # keep each "." with its own sentence, not at the start of the next chunk
    )
    return splitter.split_documents(documents)


# ---------------------------------------------------------------- 3. Embed

@lru_cache(maxsize=1)   # load the model once, then reuse it (loading is slow)
def get_embeddings():
    """The local embedding model (FastEmbed), wrapped so LangChain and FAISS can use it."""
    print("[ingest] Loading the embedding model (downloads ~65 MB the very first time)...")
    return FastEmbedEmbeddings(model_name=config.EMBEDDING_MODEL, cache_dir=str(config.MODEL_CACHE_DIR))


def embed_query(text):
    """Turn one question into a vector: a list of 384 numbers that captures its meaning."""
    return get_embeddings().embed_query(text)


# ---------------------------------------------------------------- 4. Save / load the index

def build_index():
    documents = load_documents()
    if not documents:
        sys.exit(f"[ingest] No .pdf, .txt or .md files found in {config.DOCS_DIR}")

    chunks = split_documents(documents, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    print(f"[ingest] {len(documents)} document page(s) -> {len(chunks)} chunks")

    # One call embeds every chunk and puts the vectors into a FAISS index.
    store = FAISS.from_documents(chunks, get_embeddings(), distance_strategy=DISTANCE)
    store.save_local(str(config.INDEX_DIR))

    readable = [{"source": chunk.metadata["source"], "text": chunk.page_content} for chunk in chunks]
    (config.INDEX_DIR / "chunks.json").write_text(json.dumps(readable, indent=2), encoding="utf-8")
    print(f"[ingest] Saved the index to {config.INDEX_DIR}/")


def index_exists():
    return (config.INDEX_DIR / "index.faiss").exists() and (config.INDEX_DIR / "index.pkl").exists()


def docs_changed_since_index():
    """True if a file in docs/ was added, edited or removed after the index was built.

    Without this check you could drop a new file into docs/ and keep searching
    the old index, wondering why the bot never finds anything in it.
    """
    built_at = (config.INDEX_DIR / "index.faiss").stat().st_mtime
    # A file's time changes when it is edited; the folder's own time changes
    # when a file is added to it or removed from it.
    paths = [config.DOCS_DIR, *config.DOCS_DIR.glob("*")]
    return any(path.stat().st_mtime > built_at for path in paths)


def load_index():
    """Load the saved FAISS index from index/."""
    if not index_exists():
        raise FileNotFoundError("No index found. Build it first with:  python ingest.py")
    return FAISS.load_local(
        str(config.INDEX_DIR),
        get_embeddings(),
        # index.pkl is a "pickle" file, and loading a pickle can run code hidden
        # inside it. It's safe here only because WE wrote the file in build_index().
        # Never load an index.pkl that you downloaded or got from someone else.
        allow_dangerous_deserialization=True,
        # FAISS does NOT save this setting, so it must be given again. Forget it
        # and the score cut-off works backwards: only the WORST matches survive.
        # (test_basics.py has a test for exactly this.)
        distance_strategy=DISTANCE,
    )


# ---------------------------------------------------------------- Command line

if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--scores":
        # Tuning helper: show how similar every chunk is to a question, best first.
        question = " ".join(sys.argv[2:])
        store = load_index()
        for doc, score in store.similarity_search_with_score(question, k=store.index.ntotal):
            preview = doc.page_content[:70].replace("\n", " ")
            print(f"{score:.3f}  [{doc.metadata['source']}]  {preview}...")
    else:
        build_index()
