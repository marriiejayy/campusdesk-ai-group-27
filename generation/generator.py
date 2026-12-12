"""CampusDesk AI generator. Implements the contract in CONTRACTS.md (section 4).

    answer(question, passages, language) -> {answer, citations, next_steps, missing_info}

Two modes (environment variable CAMPUSDESK_GEN):
    llm          (default) a small Hugging Face instruction model writes the reply from the passages
    extractive   no model: builds the reply from the passages in code (always works, English wording)

The model is set with CAMPUSDESK_GEN_MODEL (default Qwen/Qwen2.5-1.5B-Instruct; use
Qwen/Qwen2.5-0.5B-Instruct if your machine is slow). If the model cannot load, or its reply has no
valid citation, the generator falls back to extractive mode so the app never breaks.

Safeguards done in code, not left to the model:
  * no passages -> "the notices do not say" (the model is not asked to guess)
  * passages replaced by an amendment are marked SUPERSEDED in the prompt
  * only citations that match a given passage ID are kept
"""
import os
import re

GEN_MODE = os.environ.get("CAMPUSDESK_GEN", "llm").lower()
GEN_MODEL = os.environ.get("CAMPUSDESK_GEN_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
MAX_NEW_TOKENS = 320

NO_INFO = {
    "en": "The notices do not say anything about this.",
    "pcm": "The notices no talk anything about dis one.",
}

SYSTEM_PROMPT = """You are CampusDesk AI, a helpdesk assistant for the KSTU student bursary.
Answer ONLY from the numbered passages you are given. Follow these rules:
1. End every factual sentence with the passage ID in square brackets, copied exactly, e.g. [NOT-B-2025#\u00a72.2].
2. A passage marked SUPERSEDED has been replaced by an amendment. Never use its value. Use the amending passage instead.
   An amendment changes only the rule it names. Other rules in the original notice still apply.
3. If the passages do not answer part of the question (or all of it), write that part under MISSING.
   Never guess. Never invent dates, amounts, rooms, procedures or appeals.
4. Reply in {language}. Keep dates, numbers, room names and passage IDs exactly as written.
5. Use exactly this format:
ANSWER: <short answer with citations>
MISSING: <what the notices do not say, or NONE>
STEPS: <one "- " line per next step that the passages support, or NONE>

Example of the style (example only, not real facts):
ANSWER: No. Applications closed on 3 May [DOC-B#\u00a71.1]. You must still attach your ID [DOC-A#\u00a72.1].
MISSING: NONE
STEPS: - Keep your confirmation email [DOC-A#\u00a73.2]"""

_LLM = None


# ---------------------------------------------------------------- amendment awareness
def _amendment_maps(passages):
    """Return (superseded, amending): superseded[id] = (amending doc, date); amending[id] = amended doc."""
    sup, amend = {}, {}
    try:
        from retrieval.retriever import _index
        idx = _index()
    except Exception:
        return sup, amend
    for p in passages:
        for q in idx.links.get(p["id"], ()):
            qp = idx.by_id[q]
            if qp["doc_id"] != p["doc_id"] and qp.get("amends") == p["doc_id"]:
                sup[p["id"]] = (qp["doc_id"], qp["date"])
            elif qp["doc_id"] != p["doc_id"] and p.get("amends") == qp["doc_id"]:
                amend[p["id"]] = qp["doc_id"]
    return sup, amend


def _passage_block(passages, sup, amend):
    lines = []
    for p in passages:
        tag = ""
        if p["id"] in sup:
            doc, date = sup[p["id"]]
            tag = " [SUPERSEDED by %s dated %s - do not use this value]" % (doc, date)
        elif p["id"] in amend:
            tag = " [AMENDMENT that replaces an earlier rule in %s]" % amend[p["id"]]
        lines.append("[%s] (%s, dated %s)%s %s" % (p["id"], p["doc_id"], p.get("date", ""), tag, p["text"]))
    return "\n".join(lines)


# ---------------------------------------------------------------- model call
def _load_llm():
    global _LLM
    if _LLM is None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(GEN_MODEL)
        model = AutoModelForCausalLM.from_pretrained(GEN_MODEL, torch_dtype="auto")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        model.eval()
        _LLM = (tok, model, device)
    return _LLM


def _llm_generate(messages):
    import torch
    tok, model, device = _load_llm()
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


# ---------------------------------------------------------------- parsing
_CITE = re.compile(r"\[([^\[\]]+)\]")


def _clean_citations(text, valid_ids):
    """Keep only citations that match a given passage ID; return (clean text, ordered IDs used)."""
    used = []

    def fix(m):
        ids = [x.strip() for x in m.group(1).split(",")]
        good = [x for x in ids if x in valid_ids]
        for g in good:
            if g not in used:
                used.append(g)
        return "[" + ", ".join(good) + "]" if good else ""

    return re.sub(r"\s+", " ", _CITE.sub(fix, text)).strip(), used


def _parse(text, valid_ids):
    ans = re.search(r"ANSWER:\s*(.*?)(?=\n\s*MISSING:|\n\s*STEPS:|\Z)", text, re.S | re.I)
    miss = re.search(r"MISSING:\s*(.*?)(?=\n\s*STEPS:|\Z)", text, re.S | re.I)
    steps = re.search(r"STEPS:\s*(.*)", text, re.S | re.I)
    answer_raw = ans.group(1).strip() if ans else text.strip()
    answer, used = _clean_citations(answer_raw, valid_ids)

    missing = None
    if miss:
        m = miss.group(1).strip()
        if m and not re.match(r"none\b", m, re.I):
            missing = _clean_citations(m, valid_ids)[0]

    next_steps = []
    if steps:
        for line in steps.group(1).splitlines():
            line = line.strip()
            if re.match(r"none\b", line, re.I):
                break
            line = re.sub(r"^[-\u2022*\d.)\s]+", "", line)
            if line:
                cleaned, more = _clean_citations(line, valid_ids)
                next_steps.append(cleaned)
                used += [u for u in more if u not in used]
    return {"answer": answer, "citations": used, "next_steps": next_steps, "missing_info": missing}


# ---------------------------------------------------------------- extractive fallback
def _extractive(passages, language, sup, amend):
    usable = [p for p in passages if p["id"] not in sup]
    # skip pure "this rule is replaced" notes when a passage with the actual new value is available
    meta = re.compile(r"is REPLACED|no longer applies", re.I)
    kept = [p for p in usable if not meta.search(p["text"])]
    usable = (kept or usable)[:3]
    lead = "According to the notices:" if language == "en" else "Wetin the notices talk:"
    parts = [lead]
    for p in usable:
        parts.append("%s [%s]" % (p["text"], p["id"]))
    for pid, (doc, date) in sup.items():
        if language == "en":
            parts.append("The earlier rule in %s was replaced by %s (dated %s)." % (pid.split("#")[0], doc, date))
        else:
            parts.append("The old rule for %s don change by %s (dated %s)." % (pid.split("#")[0], doc, date))
    return {"answer": " ".join(parts), "citations": [p["id"] for p in usable],
            "next_steps": [], "missing_info": None}


# ---------------------------------------------------------------- public function
def answer(question: str, passages: list, language: str) -> dict:
    if language not in NO_INFO:
        language = "en"
    if not passages:
        return {"answer": NO_INFO[language], "citations": [], "next_steps": [],
                "missing_info": "No notice in the collection covers this question."}

    sup, amend = _amendment_maps(passages)

    if GEN_MODE == "extractive":
        return _extractive(passages, language, sup, amend)

    lang_name = "English" if language == "en" else "simple Nigerian Pidgin"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(language=lang_name)},
        {"role": "user", "content": "Passages:\n%s\n\nStudent question: %s" % (_passage_block(passages, sup, amend), question)},
    ]
    try:
        raw = _llm_generate(messages)
    except Exception:
        return _extractive(passages, language, sup, amend)

    result = _parse(raw, {p["id"] for p in passages})
    # no valid citation and no stated gap -> the model ignored the rules; use the safe fallback
    if not result["citations"] and not result["missing_info"]:
        return _extractive(passages, language, sup, amend)
    return result
