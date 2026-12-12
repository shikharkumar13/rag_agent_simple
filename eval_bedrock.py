"""
Calibrate CHROMA_MIN_SCORE for Titan embeddings (the 0.55 from eval.py was for a different model).

    python eval_bedrock.py

Prints each question's best score. Put CHROMA_MIN_SCORE between the lowest on-topic
score and the highest off-topic one.
"""

import json

import config
from bedrock_client import embed_text
if config.VECTOR_STORE == "pgvector":   # Path C: Aurora PostgreSQL + pgvector
    from ingest_pgvector import get_collection
else:
    from ingest_chroma import get_collection

cases = json.loads((config.HERE / "eval_questions.json").read_text(encoding="utf-8"))
collection = get_collection()
on_topic, off_topic = [], []

for case in cases:
    result = collection.query(query_embeddings=[embed_text(case["question"])], n_results=1,
                              include=["documents", "distances"])
    best = 1 - result["distances"][0][0]
    found = case["expect"] is not None and case["expect"].lower() in result["documents"][0][0].lower()
    (on_topic if case["expect"] else off_topic).append(best)
    label = ("ON " + ("hit " if found else "miss")) if case["expect"] else "OFF     "
    print(f"{label}  {best:.3f}  {case['question']}")

print(f"\nLowest on-topic best score:   {min(on_topic):.3f}")
print(f"Highest off-topic best score: {max(off_topic):.3f}")
if max(off_topic) < min(on_topic):
    print(f"-> set CHROMA_MIN_SCORE between {max(off_topic):.2f} and {min(on_topic):.2f} "
          f"(now {config.CHROMA_MIN_SCORE})")
else:
    print("-> the ranges overlap: pick the trade-off you prefer")
