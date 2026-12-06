"""
Measure how well retrieval works, instead of guessing.

    python eval.py

Every question in eval_questions.json goes through the real retrieve() and is
graded:
  - an on-topic question ("expect": "25 days of paid annual leave") passes if a
    passage containing that text is among the results;
  - an off-topic question ("expect": null) passes if NOTHING is found.

Only retrieval is tested, so no API key is needed. That is also the part to
test first: if the right passage is never retrieved, even the best AI cannot
answer correctly.

The tuning loop:
  1. run it and note the scores
  2. change ONE setting in config.py (MIN_SCORE, TOP_K, CHUNK_SIZE...)
     (after changing CHUNK_SIZE or CHUNK_OVERLAP, rebuild: python ingest.py)
  3. run it again and keep the change only if the numbers got better
"""

import json

import config
import rag
from ingest import embed_query

QUESTIONS_FILE = config.HERE / "eval_questions.json"


def grade(case, passages):
    """Did retrieval do the right thing? Returns (passed, rank).

    rank = position (1 = first) of the passage containing the expected text,
    or None if there is no such passage.
    """
    if case["expect"] is None:   # off-topic: the right answer is "nothing found"
        return not passages, None
    expected = case["expect"].lower()
    for rank, passage in enumerate(passages, start=1):
        if expected in passage["text"].lower():
            return True, rank
    return False, None


def best_score(question):
    """The score of the single closest chunk, ignoring MIN_SCORE."""
    [(_, score)] = rag.get_index().similarity_search_with_score_by_vector(embed_query(question), k=1)
    return float(score)


def run_eval(cases):
    """Grade every case. Returns one result dict per case."""
    results = []
    for case in cases:
        passages = rag.retrieve(case["question"], history=[])
        passed, rank = grade(case, passages)
        results.append({**case, "passed": passed, "rank": rank, "best": best_score(case["question"])})
    return results


def print_report(results):
    on_topic = [r for r in results if r["expect"] is not None]
    off_topic = [r for r in results if r["expect"] is None]

    print(f"\n      best  rank  question   (TOP_K={config.TOP_K}, MIN_SCORE={config.MIN_SCORE}, "
          f"CHUNK_SIZE={config.CHUNK_SIZE})")
    for r in results:
        verdict = "PASS" if r["passed"] else "FAIL"
        rank = f"#{r['rank']}" if r["rank"] else "-"
        why = ""
        if not r["passed"]:
            why = f'   <- expected "{r["expect"]}"' if r["expect"] else "   <- off-topic, but passages were found"
        print(f"{verdict}  {r['best']:.2f}  {rank:>4}  {r['question']}{why}")

    found = sum(r["passed"] for r in on_topic)
    first = sum(r["rank"] == 1 for r in on_topic)
    rejected = sum(r["passed"] for r in off_topic)
    print(f"\nOn-topic:  right passage found for {found}/{len(on_topic)} questions "
          f"(ranked first for {first})")
    print(f"Off-topic: correctly found nothing for {rejected}/{len(off_topic)} questions")

    # Where should MIN_SCORE be? Between the weakest real question and the strongest off-topic one.
    lowest_on = min(r["best"] for r in on_topic)
    highest_off = max(r["best"] for r in off_topic)
    print(f"Scores:    on-topic questions' best chunk >= {lowest_on:.2f}, "
          f"off-topic questions' best chunk <= {highest_off:.2f}")
    if highest_off < lowest_on:
        print(f"           A MIN_SCORE between {highest_off:.2f} and {lowest_on:.2f} separates them "
              f"(it is {config.MIN_SCORE}).")
    else:
        print("           The ranges overlap, so no MIN_SCORE separates them perfectly: "
              "pick the trade-off you prefer.")


if __name__ == "__main__":
    cases = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    print_report(run_eval(cases))
