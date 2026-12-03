"""Mock retriever. Same contract as retrieval/retriever.py: retrieve(question, intent, top_k) -> list[dict].

Uses simple word overlap over data/passages.jsonl, with a small boost for notices that usually
answer the predicted intent. Falls back to one fixed passage if the data file is missing.
"""
import json
import math
import os
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PASSAGES_PATH = os.path.join(ROOT, "data", "passages.jsonl")

STOPWORDS = {"the", "a", "an", "is", "are", "to", "of", "for", "i", "my", "me", "do", "does", "can",
             "in", "on", "and", "or", "what", "which", "how", "be", "it", "if", "you", "we", "dey",
             "na", "wey", "go", "fit", "abi"}

INTENT_BOOST = {
    "deadlines": {"NOT-A-2025", "NOT-B-2025", "NOT-F-2025"},
    "eligibility": {"NOT-C-2025", "NOT-G-2025"},
    "required_documents": {"NOT-D-2025", "NOT-A-2025"},
    "fees": {"FEE-CSV-2025", "NOT-G-2025"},
}

FALLBACK = [{"id": "NOT-B-2025#\u00a72.2", "doc_id": "NOT-B-2025",
             "text": "Applications now close on 10 June 2025 at 23:59 (WAT).",
             "date": "2025-06-08", "score": 0.9}]

_PASSAGES = None


def _tokens(text):
    return [w for w in re.findall(r"[a-z0-9\u00a7.]+", text.lower()) if w not in STOPWORDS]


def _load():
    global _PASSAGES
    if _PASSAGES is None:
        _PASSAGES = []
        if os.path.exists(PASSAGES_PATH):
            with open(PASSAGES_PATH, encoding="utf-8") as f:
                _PASSAGES = [json.loads(line) for line in f if line.strip()]
    return _PASSAGES


def retrieve(question: str, intent: str, top_k: int = 3) -> list:
    passages = _load()
    if not passages:
        return FALLBACK[:top_k]
    q = set(_tokens(question))
    boosted = INTENT_BOOST.get(intent, set())
    scored = []
    for p in passages:
        toks = set(_tokens(p["text"] + " " + p.get("heading", "")))
        overlap = len(q & toks)
        if overlap == 0:
            continue
        score = overlap / math.sqrt(len(toks) or 1)
        if p["doc_id"] in boosted:
            score *= 1.5
        scored.append((score, p))
    scored.sort(key=lambda x: x[0], reverse=True)
    out = []
    for score, p in scored[:top_k]:
        out.append({"id": p["id"], "doc_id": p["doc_id"], "text": p["text"],
                    "date": p["date"], "score": round(score, 3)})
    return out or FALLBACK[:top_k]
