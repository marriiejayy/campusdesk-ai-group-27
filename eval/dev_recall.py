"""Measure retrieval recall@3 on the DEVELOPMENT set (eval/dev_set.json).

Run from the repo root:   python eval/dev_recall.py
Compares retrieval with the intent hint against intent="any" (no boost), so you can see
whether the intent actually helps. This is for tuning only. It does not use the frozen prompts.
"""
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from retrieval.retriever import retrieve  # noqa: E402

K = 3


def recall(required, got):
    return sum(1 for r in required if r in got) / len(required)


def main():
    data = json.load(open(os.path.join(ROOT, "eval", "dev_set.json"), encoding="utf-8"))
    totals = {"with intent": 0.0, "intent=any": 0.0}
    for item in data["questions"]:
        print("\n%s (%s): %s" % (item["id"], item["language"], item["question"]))
        print("  required:", item["required_passages"])
        for label, intent in (("with intent", item["intent_hint"]), ("intent=any", "any")):
            got = [p["id"] for p in retrieve(item["question"], intent, K)]
            r = recall(item["required_passages"], got)
            totals[label] += r
            missing = [x for x in item["required_passages"] if x not in got]
            print("  %-12s recall@3 = %.2f  top3 = %s%s" % (label, r, got, "  MISSING: %s" % missing if missing else ""))
    n = len(data["questions"])
    print("\nAverage recall@%d over %d dev questions:" % (K, n))
    for label, t in totals.items():
        print("  %-12s %.3f" % (label, t / n))


if __name__ == "__main__":
    main()
