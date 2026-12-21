"""
Measure the whole RAG pipeline with RAGAS, instead of guessing.

    pip install -r requirements-eval.txt     (once: installs ragas)
    python eval.py        (needs OPENAI_API_KEY: every question costs about 10 small AI calls)

Every question in eval_questions.json goes through the real pipeline: retrieve()
finds the passages and answer_question() writes the answer. Then a second AI,
the "judge", gives four scores from 0 (bad) to 1 (perfect):

    context precision   are the passages we found useful, and the useful ones ranked first?   (search)
    context recall      do the passages hold everything the reference answer says?            (search)
    faithfulness        is every claim in the answer backed by the passages? low = made up    (writing)
    answer relevance    does the answer actually address the question?                        (writing)

The search scores need a "reference": the right answer, written by a person, for
that question. Off-topic questions ("reference": null) have no right passages to
score, so for those we only check that the bot found nothing and said so.

The tuning loop:
  1. run it and note the averages
  2. change ONE setting in config.py (MIN_SCORE, TOP_K, CHUNK_SIZE...)
     (after changing CHUNK_SIZE or CHUNK_OVERLAP, rebuild: python ingest.py)
  3. run it again and keep the change only if the numbers got better
"""

import asyncio
import importlib.util
import json
import os
import sys

from openai import AsyncOpenAI

import config
import rag

QUESTIONS_FILE = config.HERE / "eval_questions.json"
METRICS = ["context precision", "context recall", "faithfulness", "answer relevance"]
LOW_SCORE = 0.5   # rows with any score below this are marked, so you know where to look


def make_judges():
    """The four RAGAS metrics, each backed by the judge model."""
    # ragas is imported here, not at the top, so this file (and its test) also
    # works when only requirements.txt is installed, as on Render.
    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")   # stop ragas sending usage data
    from ragas.embeddings.base import embedding_factory
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

    client = AsyncOpenAI(api_key=config.OPENAI_API_KEY)
    llm = llm_factory(config.EVAL_MODEL, client=client)
    # Answer relevance asks the judge to guess the question from the answer, then
    # compares the guesses with the real question using embeddings.
    embeddings = embedding_factory("openai", model=config.EVAL_EMBEDDING_MODEL, client=client)
    return {
        "context precision": ContextPrecision(llm=llm),
        "context recall": ContextRecall(llm=llm),
        "faithfulness": Faithfulness(llm=llm),
        "answer relevance": AnswerRelevancy(llm=llm, embeddings=embeddings),
    }


async def score_answer(judges, question, reference, contexts, answer):
    """All four scores for one answer. Returns {metric name: score, or None if the judge failed}."""
    # The four metrics don't depend on each other, so gather() runs them at the same time.
    # return_exceptions=True: one failed metric becomes None instead of stopping the whole run.
    results = await asyncio.gather(
        judges["context precision"].ascore(user_input=question, reference=reference, retrieved_contexts=contexts),
        judges["context recall"].ascore(user_input=question, reference=reference, retrieved_contexts=contexts),
        judges["faithfulness"].ascore(user_input=question, response=answer, retrieved_contexts=contexts),
        judges["answer relevance"].ascore(user_input=question, response=answer),
        return_exceptions=True,
    )
    return {name: None if isinstance(r, Exception) else r.value for name, r in zip(METRICS, results)}


async def run_eval(cases):
    """Send every question through the pipeline and score it. Returns one result dict per case."""
    judges = make_judges()
    results = []
    for n, case in enumerate(cases, start=1):
        print(f"\r[eval] question {n}/{len(cases)}", end="", flush=True)
        passages = rag.retrieve(case["question"], history=[])          # what the AI will be shown
        answer = rag.answer_question(case["question"], history=[])["answer"]

        if case["reference"] is None:                                  # off-topic: "found nothing" is right
            results.append({**case, "passed": not passages})
        elif not passages:                                             # on-topic, but search found nothing
            results.append({**case, "scores": dict.fromkeys(METRICS, 0.0)})
        else:
            contexts = [p["text"] for p in passages]
            scores = await score_answer(judges, case["question"], case["reference"], contexts, answer)
            results.append({**case, "scores": scores})
    print()
    return results


def averages(results):
    """The mean of each metric over the on-topic questions, skipping any the judge failed on."""
    means = {}
    for name in METRICS:
        values = [r["scores"][name] for r in results if "scores" in r and r["scores"][name] is not None]
        means[name] = sum(values) / len(values) if values else None
    return means


def print_report(results):
    on_topic = [r for r in results if "scores" in r]
    off_topic = [r for r in results if "passed" in r]
    show = lambda v: " -- " if v is None else f"{v:.2f}"

    print(f"\n precision recall faithful relevance  question   "
          f"(TOP_K={config.TOP_K}, MIN_SCORE={config.MIN_SCORE}, CHUNK_SIZE={config.CHUNK_SIZE}, judge={config.EVAL_MODEL})")
    for r in on_topic:
        values = [r["scores"][name] for name in METRICS]
        # round() first, so a 0.4999 that prints as "0.50" isn't flagged as below 0.5
        flag = "   <- look at this one" if any(v is not None and round(v, 2) < LOW_SCORE for v in values) else ""
        print("    " + "     ".join(show(v) for v in values) + f"     {r['question']}{flag}")

    means = averages(results)
    print(f"\nAverages over {len(on_topic)} on-topic questions:")
    for name in METRICS:
        print(f"  {name:18} {show(means[name])}")

    rejected = sum(r["passed"] for r in off_topic)
    print(f"Off-topic: correctly found nothing for {rejected}/{len(off_topic)} questions")
    for r in off_topic:
        if not r["passed"]:
            print(f"  FAIL  {r['question']}   <- passages were found, so MIN_SCORE may be too low")


if __name__ == "__main__":
    if importlib.util.find_spec("ragas") is None:
        sys.exit("eval.py needs ragas. Install it once with:  pip install -r requirements-eval.txt")
    if not config.USE_AI:
        sys.exit("eval.py needs the AI: put OPENAI_API_KEY in .env and make sure OFFLINE_MODE is not true.")
    cases = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    print_report(asyncio.run(run_eval(cases)))   # one event loop for every judge call
