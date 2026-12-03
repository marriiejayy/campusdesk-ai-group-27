"""Check data/intents.csv: counts, family-level split integrity, language coverage.

Run from the repo root:
    python scripts/check_splits.py
    python scripts/check_splits.py --acceptance path/to/acceptance_tests.json   # also checks no prompt overlap
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict

INTENTS = ["deadlines", "eligibility", "required_documents", "fees"]
SPLITS = ["train", "val", "test"]
LANGS = ["en", "pcm"]


def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="data/intents.csv")
    ap.add_argument("--acceptance", default=None)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.file, encoding="utf-8")))
    problems = []

    print("Total rows:", len(rows))
    if len(rows) < 120:
        problems.append("fewer than 120 rows")

    by_intent = Counter(r["intent"] for r in rows)
    print("\nRows per intent:", dict(by_intent))
    for i in INTENTS:
        if by_intent[i] < 30:
            problems.append("intent %s has fewer than 30 rows" % i)

    print("\nRows per split:", dict(Counter(r["split"] for r in rows)))
    print("\nIntent x split:")
    for i in INTENTS:
        c = Counter(r["split"] for r in rows if r["intent"] == i)
        print("  %-20s" % i, {s: c[s] for s in SPLITS})
        for s in SPLITS:
            if c[s] == 0:
                problems.append("intent %s missing from split %s" % (i, s))

    print("\nIntent x language:")
    for i in INTENTS:
        c = Counter(r["language"] for r in rows if r["intent"] == i)
        print("  %-20s" % i, {l: c[l] for l in LANGS})
        for l in LANGS:
            if c[l] == 0:
                problems.append("intent %s has no %s rows" % (i, l))

    # family-level integrity
    fam_splits = defaultdict(set)
    fam_intents = defaultdict(set)
    fam_langs = defaultdict(set)
    for r in rows:
        fam_splits[r["family_id"]].add(r["split"])
        fam_intents[r["family_id"]].add(r["intent"])
        fam_langs[r["family_id"]].add(r["language"])
    leaks = {f: s for f, s in fam_splits.items() if len(s) > 1}
    print("\nFamilies:", len(fam_splits))
    print("Families shared across splits:", leaks if leaks else "none")
    if leaks:
        problems.append("families appear in more than one split: %s" % sorted(leaks))
    for f, ints in fam_intents.items():
        if len(ints) > 1:
            problems.append("family %s has more than one intent" % f)
    for f, langs in fam_langs.items():
        if len(langs) < 2:
            problems.append("family %s is missing a language" % f)

    # duplicates
    seen = Counter(norm(r["text"]) for r in rows)
    dups = [t for t, n in seen.items() if n > 1]
    print("Duplicate texts:", dups if dups else "none")
    if dups:
        problems.append("duplicate request texts")

    # valid labels
    for r in rows:
        if r["intent"] not in INTENTS or r["split"] not in SPLITS or r["language"] not in LANGS:
            problems.append("invalid label in row: %s" % r["text"])

    if args.acceptance:
        data = json.load(open(args.acceptance, encoding="utf-8"))
        prompts = set()
        for p in data["pairs"]:
            prompts.add(norm(p["en"]))
            prompts.add(norm(p["pcm"]))
        overlap = [r["text"] for r in rows if norm(r["text"]) in prompts]
        print("Overlap with acceptance prompts:", overlap if overlap else "none")
        if overlap:
            problems.append("intent texts copied from acceptance prompts")

    print()
    if problems:
        print("PROBLEMS FOUND:")
        for p in problems:
            print(" -", p)
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())