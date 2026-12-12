"""
STEP 2 OF RAG, Bedrock + ChromaDB edition: answer a question from the Chroma collection.

    retrieve (Chroma)  ->  (nothing found? stop)  ->  generate (Bedrock)  ->  self-critique (Bedrock)

The same pipeline as rag.py. Only three things changed:
    search()       asks ChromaDB instead of FAISS
    ask_ai()       comes from bedrock_client.py (Converse API) instead of OpenAI
    critique()     reads JSON out of the reply itself (Converse has no "JSON mode" switch)
"""

import json
import re
from functools import lru_cache

import config
import prompts
from bedrock_client import ask_ai, embed_text
if config.VECTOR_STORE == "pgvector":   # Path C: Aurora PostgreSQL + pgvector
    from ingest_pgvector import get_collection
else:
    from ingest_chroma import get_collection


# ---------------------------------------------------------------- Retrieve

def search(query_vector, collection, top_k, min_score):
    """Return the closest chunks, best first, as {"text", "source", "score"} dicts."""
    if collection.count() == 0:
        return []
    result = collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    # Chroma answers in lists of lists: one inner list per query vector. We sent one.
    passages = []
    for text, meta, distance in zip(result["documents"][0], result["metadatas"][0], result["distances"][0]):
        score = 1 - distance            # cosine distance -> cosine similarity
        if score >= min_score:
            passages.append({"text": text, "source": meta["source"], "score": score})
    return passages


@lru_cache(maxsize=1)
def get_index():
    """Open the Chroma collection once (same name as in rag.py, so main.py/app.py don't change)."""
    return get_collection()


FOLLOW_UP_WORDS = {"it", "its", "he", "him", "his", "she", "her", "they", "them", "their"}


def is_follow_up(question):
    return any(word in FOLLOW_UP_WORDS for word in re.findall(r"[a-z]+", question.lower()))


def retrieve(question, history):
    """Identical to rag.retrieve(): follow-ups also search with the previous question attached."""
    collection = get_index()
    searches = [question]
    previous = [m["text"] for m in history if m["role"] == "user"]
    if previous and is_follow_up(question):
        searches.append(previous[-1] + " " + question)

    best = {}
    for search_text in searches:
        for passage in search(embed_text(search_text), collection, config.TOP_K, config.CHROMA_MIN_SCORE):
            if passage["text"] not in best or passage["score"] > best[passage["text"]]["score"]:
                best[passage["text"]] = passage
    return sorted(best.values(), key=lambda p: p["score"], reverse=True)[:config.TOP_K]


def format_passages(passages):
    return "\n\n".join(f"[{n}] ({p['source']})\n{p['text']}" for n, p in enumerate(passages, start=1))


# ---------------------------------------------------------------- Generate + self-critique

def generate(question, passages, history):
    system_prompt = prompts.ANSWER_SYSTEM.format(context=format_passages(passages))
    return ask_ai(system_prompt, history + [{"role": "user", "text": question}])


def parse_json(reply):
    """Pull the {...} object out of a reply, even if the model wrapped it in ```json fences."""
    start, end = reply.find("{"), reply.rfind("}")
    if start == -1 or end < start:
        raise ValueError("no JSON object in the reply")
    return json.loads(reply[start:end + 1])


def critique(question, answer, passages):
    prompt = prompts.CRITIQUE_PROMPT.format(context=format_passages(passages), question=question, answer=answer)
    try:
        verdict = parse_json(ask_ai(prompts.CRITIQUE_SYSTEM, [{"role": "user", "text": prompt}]))
        score = int(verdict["score"])
        improved = verdict.get("improved_answer")
    except Exception as error:
        return answer, f"self-critique skipped ({type(error).__name__})"
    if score < config.CRITIQUE_PASS_SCORE and improved:
        return improved, f"self-critique: {score}/10, answer was rewritten"
    return answer, f"self-critique: {score}/10, answer kept"


def cited_sources(answer, passages):
    cited = {int(number) for number in re.findall(r"\[(\d+)\]", answer)}
    used = [p for n, p in enumerate(passages, start=1) if n in cited] or passages
    return list(dict.fromkeys(p["source"] for p in used))


def quote_passages(passages, intro):
    return intro + "\n\n" + "\n\n".join(f"• {p['text']}" for p in passages)


# ---------------------------------------------------------------- The whole pipeline

def answer_question(question, history):
    """Answer one question. Returns {"answer": str, "sources": [str], "notes": [str]}."""
    notes = []
    passages = retrieve(question, history)
    notes.append("retrieved: " + (", ".join(f"{p['score']:.2f}" for p in passages) or "nothing relevant"))
    if not passages:
        return {"answer": prompts.NOTHING_FOUND, "sources": [], "notes": notes}

    sources = list(dict.fromkeys(p["source"] for p in passages))
    if not config.USE_AI:
        return {"answer": quote_passages(passages, prompts.OFFLINE_INTRO), "sources": sources, "notes": notes}

    try:
        answer = generate(question, passages, history)
    except Exception as error:   # no credentials, model not enabled, throttled...
        notes.append(f"AI error: {type(error).__name__}: {str(error)[:160]}")
        return {"answer": quote_passages(passages, prompts.AI_FAILED_INTRO), "sources": sources, "notes": notes}

    if config.USE_SELF_CRITIQUE:
        answer, note = critique(question, answer, passages)
        notes.append(note)
    return {"answer": answer, "sources": cited_sources(answer, passages), "notes": notes}
