"""
STEP 2 OF RAG: answer a question using the index built by ingest.py.

    retrieve  ->  (nothing found? stop)  ->  generate  ->  self-critique  ->  answer + sources

The whole pipeline is the function `answer_question()` at the bottom of this file.
Read that first; every other function here is one of its steps.
"""

import json
import re
from functools import lru_cache

from openai import OpenAI

import config
import prompts
from ingest import embed_query, load_index


# ---------------------------------------------------------------- Retrieve

def search(query_vector, store, top_k, min_score):
    """Return the closest chunks, best first, as {"text", "source", "score"} dicts.

    FAISS compares the question's vector with every chunk's vector and returns
    the top_k highest scores. `score_threshold` then drops any below min_score,
    because the "closest" chunk can still be unrelated if the documents simply
    don't cover the question.

    We turn LangChain's Documents into plain dicts right here, so the rest of
    the project (prompts, safety, eval) doesn't need to know about LangChain.
    """
    results = store.similarity_search_with_score_by_vector(
        query_vector, k=top_k, score_threshold=min_score
    )
    return [
        {"text": doc.page_content, "source": doc.metadata["source"], "score": float(score)}
        for doc, score in results
    ]


@lru_cache(maxsize=1)   # load the FAISS index from disk once, not on every question
def get_index():
    return load_index()


# Words that point back to something said earlier: "how many took part in IT?"
FOLLOW_UP_WORDS = {"it", "its", "he", "him", "his", "she", "her", "they", "them", "their"}


def is_follow_up(question):
    return any(word in FOLLOW_UP_WORDS for word in re.findall(r"[a-z]+", question.lower()))


def retrieve(question, history):
    """Find the passages for a question, including follow-ups like "how many took part in IT?".

    A follow-up doesn't name its topic, so on its own it searches badly. For
    those (and only those) we also search with the previous question attached,
    and keep the best passages from both searches.

    Why only follow-ups? A new question must not drag the old topic along:
    "capital of France?" right after a T001 question would otherwise find
    T001 passages, and a switch from Reagan to the trial would find Reagan.
    """
    store = get_index()
    searches = [question]
    previous = [m["text"] for m in history if m["role"] == "user"]
    if previous and is_follow_up(question):
        searches.append(previous[-1] + " " + question)

    best = {}   # chunk text -> passage, keeping the higher score if found twice
    for search_text in searches:
        vector = embed_query(search_text)
        for passage in search(vector, store, config.TOP_K, config.MIN_SCORE):
            if passage["text"] not in best or passage["score"] > best[passage["text"]]["score"]:
                best[passage["text"]] = passage
    return sorted(best.values(), key=lambda p: p["score"], reverse=True)[:config.TOP_K]


def format_passages(passages):
    """Number each passage and say where it came from, e.g. "[1] (T001...pdf, page 1) ..."."""
    return "\n\n".join(
        f"[{n}] ({p['source']})\n{p['text']}" for n, p in enumerate(passages, start=1)
    )


# ---------------------------------------------------------------- Talk to OpenAI

@lru_cache(maxsize=1)   # create the client only when first needed (never in offline mode)
def get_client():
    # max_retries: busy-server errors (5xx), rate limits (429) and dropped connections
    # are often gone a moment later, so the SDK retries those itself, waiting a
    # little longer each time. Other errors (bad key, unknown model) are raised at once.
    return OpenAI(api_key=config.OPENAI_API_KEY, max_retries=3)


def ask_ai(system_prompt, messages, want_json=False):
    """Send messages to the OpenAI model and return its reply as text.

    `messages` is a list like [{"role": "user", "text": "..."}, {"role": "model", ...}].
    We store the assistant's side as "model"; OpenAI calls it "assistant", so it
    is renamed here, the only place that talks to OpenAI.
    """
    chat = [{"role": "system", "content": system_prompt}] + [
        {"role": "assistant" if m["role"] == "model" else "user", "content": m["text"]}
        for m in messages
    ]
    options = {}
    if config.TEMPERATURE is not None:   # reasoning models (gpt-5, o3...) only allow the default
        options["temperature"] = config.TEMPERATURE
    if want_json:
        # Ask for real JSON instead of hoping the model formats it correctly.
        # (OpenAI requires the word "JSON" somewhere in the messages for this mode.)
        options["response_format"] = {"type": "json_object"}

    response = get_client().chat.completions.create(model=config.OPENAI_MODEL, messages=chat, **options)
    return (response.choices[0].message.content or "").strip()


# ---------------------------------------------------------------- Generate

def generate(question, passages, history):
    """First AI call: write an answer from the passages (and the recent chat)."""
    system_prompt = prompts.ANSWER_SYSTEM.format(context=format_passages(passages))
    messages = history + [{"role": "user", "text": question}]
    return ask_ai(system_prompt, messages)


# ---------------------------------------------------------------- Self-critique

def critique(question, answer, passages):
    """Second AI call: grade the answer. Returns (final_answer, note).

    If anything goes wrong here we simply keep the original answer: the critic
    is a quality bonus, never a reason to fail the whole question.
    """
    prompt = prompts.CRITIQUE_PROMPT.format(
        context=format_passages(passages), question=question, answer=answer
    )
    try:
        reply = ask_ai(prompts.CRITIQUE_SYSTEM, [{"role": "user", "text": prompt}], want_json=True)
        verdict = json.loads(reply)
        score = int(verdict["score"])
        improved = verdict.get("improved_answer")
    except Exception as error:   # bad JSON, missing field, network problem...
        return answer, f"self-critique skipped ({type(error).__name__})"

    if score < config.CRITIQUE_PASS_SCORE and improved:
        return improved, f"self-critique: {score}/10, answer was rewritten"
    return answer, f"self-critique: {score}/10, answer kept"


# ---------------------------------------------------------------- Sources

def cited_sources(answer, passages):
    """Where the answer's facts came from: the passages it cites as [1], [2]...

    We give the AI up to 4 passages, but it may use only one of them. Listing
    all 4 as sources would point the reader at files the answer never used.
    If the answer cites nothing, we fall back to listing every passage.
    """
    cited = {int(number) for number in re.findall(r"\[(\d+)\]", answer)}
    used = [p for n, p in enumerate(passages, start=1) if n in cited] or passages
    return list(dict.fromkeys(p["source"] for p in used))   # unique, in order


# ---------------------------------------------------------------- Offline answer

def quote_passages(passages, intro):
    """The no-AI answer: show the matching passages themselves, honestly labelled."""
    quoted = "\n\n".join(f"• {p['text']}" for p in passages)
    return f"{intro}\n\n{quoted}"


# ---------------------------------------------------------------- The whole pipeline

def answer_question(question, history):
    """Answer one question. Returns {"answer": str, "sources": [str], "notes": [str]}.

    `history` is the recent conversation, so follow-up questions make sense.
    """
    notes = []

    # 1. RETRIEVE the passages that best match the question.
    passages = retrieve(question, history)
    notes.append("retrieved: " + (", ".join(f"{p['score']:.2f}" for p in passages) or "nothing relevant"))

    # 2. Nothing relevant? Say so. Don't ask the AI: with no passages it could only guess.
    if not passages:
        return {"answer": prompts.NOTHING_FOUND, "sources": [], "notes": notes}

    sources = list(dict.fromkeys(p["source"] for p in passages))   # all of them: unique, in order

    # 3. Offline: no AI, so hand back the passages themselves.
    if not config.USE_AI:
        return {"answer": quote_passages(passages, prompts.OFFLINE_INTRO), "sources": sources, "notes": notes}

    # 4. GENERATE an answer with the OpenAI model. If the call fails (no internet, quota
    #    used up, bad key) fall back to the passages instead of crashing.
    try:
        answer = generate(question, passages, history)
    except Exception as error:
        notes.append(f"AI error: {type(error).__name__}: {str(error)[:120]}")
        return {"answer": quote_passages(passages, prompts.AI_FAILED_INTRO), "sources": sources, "notes": notes}

    # 5. SELF-CRITIQUE: a second opinion that can fix a weak answer.
    if config.USE_SELF_CRITIQUE:
        answer, note = critique(question, answer, passages)
        notes.append(note)

    return {"answer": answer, "sources": cited_sources(answer, passages), "notes": notes}
