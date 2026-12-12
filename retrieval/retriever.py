"""CampusDesk AI retriever. Implements the contract in CONTRACTS.md (section 3).

    retrieve(question, intent, top_k=3) -> list of passage dicts, best first

How it works
1. BM25 keyword search over data/passages.jsonl (built in memory on first use; nothing to rebuild).
2. Light query clean-up: lower-casing, stop-word removal (English and Pidgin), simple stemming,
   and a few Pidgin/plain-word expansions (for example "paper" also searches "document").
3. The predicted intent PRIORITISES likely notices with a score boost. It never excludes anything,
   and intent="any" (low confidence or multi-part questions) searches all notices equally.
4. Amendment pairing: if the top results contain a rule that an amendment replaced (or the
   amending passage itself), the partner passage is pulled into the top results so the answer
   can see both the old rule and the dated change.

To rebuild after editing data/passages.jsonl, restart the app or call reload().
"""
import json
import os
import re

from rank_bm25 import BM25Okapi

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PASSAGES_PATH = os.path.join(ROOT, "data", "passages.jsonl")

# Which notices usually answer each intent. Used only to boost scores.
INTENT_DOCS = {
    "deadlines": {"NOT-A-2025", "NOT-B-2025", "NOT-F-2025"},
    "eligibility": {"NOT-C-2025", "NOT-G-2025"},
    "required_documents": {"NOT-D-2025", "NOT-A-2025"},
    "fees": {"FEE-CSV-2025", "NOT-G-2025"},
}
INTENT_BOOST = 1.25

STOP = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "to", "of", "for", "in", "on", "at",
    "by", "with", "and", "or", "do", "does", "did", "can", "could", "should", "would", "will", "i",
    "my", "me", "you", "your", "we", "our", "it", "its", "this", "that", "these", "those", "what",
    "which", "who", "when", "where", "how", "if", "as", "from", "about", "so", "there", "than",
    "then", "any", "some", "much", "many", "have", "has", "had", "am", "get", "got",
    # Nigerian Pidgin particles
    "dey", "don", "go", "fit", "wey", "na", "abi", "wetin", "abeg", "una", "sef", "dem", "make",
    "say", "wan", "pass", "no", "still", "also", "again", "person", "talk",
}

# Plain-word and Pidgin expansions, applied to the QUESTION only.
EXPAND = {
    "deadline": ["close", "closing"], "close": ["deadline"], "closes": ["deadline"],
    "closing": ["deadline"], "closed": ["deadline"],
    "paper": ["document"], "papers": ["document"],
    "carry": ["attach", "bring"], "bring": ["attach"], "upload": ["attach"],
    "apply": ["application"], "applying": ["application"], "applied": ["application"],
    "pay": ["payment", "fee"], "paying": ["payment"],
    "money": ["grant", "payment"],
    "qualify": ["eligible", "eligibility"], "qualifies": ["eligible"], "eligible": ["eligibility"],
    "fake": ["false"], "lie": ["false", "declarations"], "lied": ["false", "declarations"],
    "extend": ["extension"], "extended": ["extension"],
    "complain": ["enquiries"],
    "need": ["must", "requirement"], "needed": ["must", "requirement"], "needs": ["must", "requirement"],
    "minimum": ["least"],
}

_REPLACE_WORDS = ("replace", "no longer applies")
_REF = re.compile(r"Notice ([A-Z]) \u00a7(\d+(?:\.\d+)?)")


def _stem(w):
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            w = w[: -len(suf)]
            break
    if len(w) > 4 and w.endswith("e"):
        w = w[:-1]
    return w


def _doc_tokens(text):
    return [_stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


def _query_tokens(text):
    out = []
    # Pidgin "which day" means "which date"; plain "day" would wrongly match "working days"
    text = re.sub(r"\b(which|what|wetin)\s+day\b", "date", text.lower())
    for w in re.findall(r"[a-z0-9]+", text):
        if w in STOP:
            continue
        out.append(_stem(w))
        out.extend(_stem(x) for x in EXPAND.get(w, []))
    return out


class _Index:
    def __init__(self, path=PASSAGES_PATH):
        with open(path, encoding="utf-8") as f:
            self.passages = [json.loads(line) for line in f if line.strip()]
        self.by_id = {p["id"]: p for p in self.passages}
        self.bm25 = BM25Okapi([_doc_tokens(p["text"] + " " + p.get("heading", "")) for p in self.passages])
        self.pos = {p["id"]: i for i, p in enumerate(self.passages)}
        self.links = self._build_amendment_links()

    def _build_amendment_links(self):
        """Link each replaced passage to every passage in the amending section, and back."""
        links = {}

        def add(a, b):
            links.setdefault(a, set()).add(b)
            links.setdefault(b, set()).add(a)

        for p in self.passages:
            if not p.get("amends"):
                continue
            low = p["text"].lower()
            if not any(w in low for w in _REPLACE_WORDS):
                continue
            for letter, sec in _REF.findall(p["text"]):
                target_doc = "NOT-%s-2025" % letter
                if target_doc != p["amends"]:
                    continue
                target = "%s#\u00a7%s" % (target_doc, sec)
                if target not in self.by_id:
                    continue
                # the amending section = all passages in the same doc with the same section number
                sec_no = p["section"].lstrip("\u00a7").split(".")[0]
                prefix = "%s#\u00a7%s." % (p["doc_id"], sec_no)
                for q in self.passages:
                    if q["id"].startswith(prefix):
                        add(target, q["id"])
        return links


_INDEX = None


def reload():
    """Rebuild the index from data/passages.jsonl."""
    global _INDEX
    _INDEX = _Index()
    return _INDEX


def _index():
    return _INDEX or reload()


def retrieve(question: str, intent: str, top_k: int = 3) -> list:
    idx = _index()
    q = _query_tokens(question or "")
    if not q:
        return []
    raw = idx.bm25.get_scores(q)
    top_raw = max(raw)
    if top_raw <= 0:
        return []
    boosted = INTENT_DOCS.get(intent, set())
    score = {}
    for i, p in enumerate(idx.passages):
        s = max(raw[i], 0.0) / top_raw
        if p["doc_id"] in boosted:
            s *= INTENT_BOOST
        score[p["id"]] = s

    ranked = [pid for pid in sorted(score, key=score.get, reverse=True) if score[pid] > 0]
    chosen = ranked[:top_k]

    # Amendment pairing: keep the replaced rule and the amending change together.
    protected = set()
    for pid in list(chosen):
        partners = idx.links.get(pid)
        if not partners:
            continue
        group = partners | {pid}
        protected |= {x for x in chosen if x in group}
        if any(x in chosen for x in partners):
            continue
        best = max(partners, key=lambda x: score.get(x, 0.0))
        if len(chosen) < top_k:
            chosen.append(best)
            protected.add(best)
            continue
        evictable = [x for x in chosen if x not in protected and x not in group]
        if evictable:
            chosen.remove(min(evictable, key=lambda x: score[x]))
            chosen.append(best)
            protected.add(best)

    chosen = sorted(chosen, key=lambda x: score[x], reverse=True)[:top_k]
    out = []
    for pid in chosen:
        p = idx.by_id[pid]
        out.append({
            "id": pid, "doc_id": p["doc_id"], "text": p["text"], "date": p["date"],
            "version": p.get("version"), "amends": p.get("amends"), "section": p.get("section"),
            "score": round(score[pid], 3),
        })
    return out