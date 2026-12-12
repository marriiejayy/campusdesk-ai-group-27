"""End-to-end evaluation: run the prompts, record human judgements, compute the aggregates.

Run from the repo root. Typical order for the FINAL test (once, after the system is frozen):

  1. python eval/score.py run      --tests eval_private/acceptance_tests.json --out eval/outputs.json
  2. python eval/score.py template --tests eval_private/acceptance_tests.json --outputs eval/outputs.json --out eval/judgements.csv
  3. Open eval/judgements.csv and fill the 1/0 columns by hand (marking rules are printed by step 2).
  4. python eval/score.py score    --tests eval_private/acceptance_tests.json --outputs eval/outputs.json --judgements eval/judgements.csv
  5. Voice tests:  python eval/score.py voice-template   then fill eval/voice_records.csv by hand, then
                   python eval/score.py voice

Evidence recall@3 is computed automatically. The other counts come from your 1/0 judgements, so
anything scored by hand is labelled as human judgement in the output.
"""
import argparse
import csv
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

ANSWERABLE = {"direct", "two_source", "partly_answerable"}
UNKNOWN = {"partly_answerable", "unanswerable"}
LANGS = ("en", "pcm")

RULES = """MARKING RULES (human judgement, 1 = yes, 0 = no, leave blank only if not applicable)
 supported_answer : every material claim is correct, complete for the part the notices support,
                    and backed by a cited passage that really contains it. (answerable + partly answerable rows)
 unknown_handled  : the reply names the missing information and does not guess; for partly answerable
                    rows the supported part must ALSO be answered. (partly answerable + unanswerable rows)
 pair_consistent  : fill on the 'en' row of each pair. 1 only if BOTH the English and Pidgin replies keep
                    the expected facts, dates and limits. If both are wrong, give 0."""


def _load(path):
    return json.load(open(path, encoding="utf-8"))


def _flag(v):
    v = (v or "").strip().lower()
    if v in ("1", "yes", "y", "true"):
        return 1
    if v in ("0", "no", "n", "false"):
        return 0
    return None


def cmd_run(a):
    from app import pipeline
    modes = pipeline.current_modes()
    mocks = [k for k, v in modes.items() if v == "mock" and k != "speech"]
    if mocks and not a.allow_mock:
        sys.exit("Refusing to run: these parts are still mocks: %s. Build them first (or pass --allow-mock for a dry run)." % mocks)
    tests = _load(a.tests)
    out = []
    for pair in tests["pairs"]:
        for lang in LANGS:
            res = pipeline.run(pair[lang], lang)
            out.append({"pair_id": pair["id"], "category": pair["category"], "language": lang,
                        "prompt": pair[lang], "result": res})
            print("%s %s done (%.0f ms)" % (pair["id"], lang, res["timings_ms"].get("total", 0)))
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("Saved %d outputs to %s (modes: %s)" % (len(out), a.out, modes))


def cmd_template(a):
    outputs = _load(a.outputs)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["pair_id", "language", "category", "prompt", "answer", "citations", "missing_info",
                    "supported_answer", "unknown_handled", "pair_consistent", "notes"])
        for o in outputs:
            r = o["result"]
            w.writerow([o["pair_id"], o["language"], o["category"], o["prompt"], r["answer"],
                        " ".join(r["citations"]), r.get("missing_info") or "", "", "", "", ""])
    print("Wrote %s\n\n%s" % (a.out, RULES))


def cmd_score(a):
    tests = {p["id"]: p for p in _load(a.tests)["pairs"]}
    outputs = _load(a.outputs)
    judge = {}
    if a.judgements and os.path.exists(a.judgements):
        for r in csv.DictReader(open(a.judgements, encoding="utf-8")):
            judge[(r["pair_id"], r["language"])] = r

    rows, recalls, supported, unknown, missing_judgements = [], [], [], [], 0
    for o in outputs:
        pid, lang, cat = o["pair_id"], o["language"], o["category"]
        gold = tests[pid]
        got = o["result"]["retrieved_ids"][:3]
        recall = None
        if cat in ANSWERABLE:
            req = gold["required_passages"]
            recall = sum(1 for r in req if r in got) / len(req)
            recalls.append(recall)
        j = judge.get((pid, lang), {})
        sup, unk, con = _flag(j.get("supported_answer")), _flag(j.get("unknown_handled")), _flag(j.get("pair_consistent"))
        if cat in ANSWERABLE:
            supported.append(sup)
        if cat in UNKNOWN:
            unknown.append(unk)
        rows.append({"pair_id": pid, "language": lang, "category": cat,
                     "recall_at_3": "" if recall is None else round(recall, 3),
                     "required": " ".join(gold["required_passages"]), "retrieved_top3": " ".join(got),
                     "supported_answer": "" if sup is None else sup,
                     "unknown_handled": "" if unk is None else unk,
                     "pair_consistent": "" if con is None else con})

    pair_ids = sorted({o["pair_id"] for o in outputs})
    consistent = []
    for pid in pair_ids:
        vals = [_flag(judge.get((pid, l), {}).get("pair_consistent")) for l in LANGS]
        vals = [v for v in vals if v is not None]
        consistent.append(vals[0] if vals else None)

    def count(lst):
        done = [x for x in lst if x is not None]
        return {"correct": sum(done), "judged": len(done), "total": len(lst)}

    agg = {
        "evidence_recall_at_3 (automatic)": {"mean": round(sum(recalls) / len(recalls), 3) if recalls else None, "prompts": len(recalls)},
        "supported_answers (human judgement)": count(supported),
        "handling_unknowns (human judgement)": count(unknown),
        "consistency_across_languages (human judgement)": count(consistent),
    }
    out_dir = os.path.dirname(a.outputs) or "."
    with open(os.path.join(out_dir, "per_case_scores.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    json.dump(agg, open(os.path.join(out_dir, "aggregates.json"), "w"), indent=2)
    print(json.dumps(agg, indent=2))
    print("\nPer-case table: %s" % os.path.join(out_dir, "per_case_scores.csv"))
    if any(v["judged"] < v["total"] for k, v in agg.items() if "human" in k):
        print("NOTE: some human judgements are still blank, so those counts are incomplete.")


def cmd_voice_template(a):
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "language", "intended_wording", "raw_transcript", "user_correction",
                    "final_answer", "key_facts_preserved", "notes"])
        for i, lang in enumerate(["en", "en", "pcm", "pcm"], 1):
            w.writerow(["V%d" % i, lang, "", "", "", "", "", ""])
    print("Wrote %s. Fill intended_wording BEFORE recording. key_facts_preserved: 1 if the RAW transcript kept every date and any negation, else 0." % a.out)


def cmd_voice(a):
    rows = list(csv.DictReader(open(a.records, encoding="utf-8")))
    flags = [_flag(r["key_facts_preserved"]) for r in rows]
    done = [f for f in flags if f is not None]
    print("Raw transcripts preserving key facts (dates, negation): %d / %d (human judgement)" % (sum(done), len(rows)))
    for lang in LANGS:
        sub = [_flag(r["key_facts_preserved"]) for r in rows if r["language"] == lang]
        sub = [x for x in sub if x is not None]
        print("  %-4s %d / %d" % (lang, sum(sub), len(sub)))
    if len(done) < len(rows):
        print("NOTE: some rows are not judged yet.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--tests", required=True)
    r.add_argument("--out", default="eval/outputs.json")
    r.add_argument("--allow-mock", action="store_true")
    t = sub.add_parser("template")
    t.add_argument("--tests")
    t.add_argument("--outputs", required=True)
    t.add_argument("--out", default="eval/judgements.csv")
    s = sub.add_parser("score")
    s.add_argument("--tests", required=True)
    s.add_argument("--outputs", required=True)
    s.add_argument("--judgements", default="eval/judgements.csv")
    vt = sub.add_parser("voice-template")
    vt.add_argument("--out", default="eval/voice_records.csv")
    v = sub.add_parser("voice")
    v.add_argument("--records", default="eval/voice_records.csv")
    a = ap.parse_args()
    {"run": cmd_run, "template": cmd_template, "score": cmd_score,
     "voice-template": cmd_voice_template, "voice": cmd_voice}[a.cmd](a)


if __name__ == "__main__":
    main()
