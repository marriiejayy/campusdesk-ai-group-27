"""CampusDesk AI pipeline: classify -> retrieve -> generate.

This is the single entry point the Gradio app and the scoring script call.
It returns the "pipeline answer object" defined in CONTRACTS.md (section 6).

Real modules are used when they exist; otherwise the mocks in mocks/ are used, so the
app works from day one. Control this with the CAMPUSDESK_MODE environment variable:

    CAMPUSDESK_MODE=auto   (default) real module if it imports, else mock (with a warning)
    CAMPUSDESK_MODE=mock   always use mocks
    CAMPUSDESK_MODE=real   always use real modules; raise an error if one is missing

Other settings:
    CAMPUSDESK_LOW_CONF    classifier confidence below this means "search all notices" (default 0.5)

Try it:   python -m app.pipeline
"""
import importlib
import os
import sys
import time
import warnings

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

MODE = os.environ.get("CAMPUSDESK_MODE", "auto").lower()
LOW_CONFIDENCE = float(os.environ.get("CAMPUSDESK_LOW_CONF", "0.5"))
TOP_K = 3
LANGUAGES = ("en", "pcm")

# part -> (real module, function name, mock module)
_PARTS = {
    "classifier": ("models.classifier", "predict", "mocks.mock_classifier"),
    "retriever": ("retrieval.retriever", "retrieve", "mocks.mock_retriever"),
    "generator": ("generation.generator", "answer", "mocks.mock_generator"),
    "speech": ("speech.transcribe", "transcribe", "mocks.mock_speech"),
}
_CACHE = {}


def _load(part):
    """Return (function, 'real' or 'mock') for a pipeline part."""
    if part in _CACHE:
        return _CACHE[part]
    real_mod, fn_name, mock_mod = _PARTS[part]
    result = None
    if MODE != "mock":
        try:
            result = (getattr(importlib.import_module(real_mod), fn_name), "real")
        except (ImportError, AttributeError) as exc:
            if MODE == "real":
                raise
            warnings.warn("Using MOCK %s (could not load %s: %s)" % (part, real_mod, exc))
    if result is None:
        result = (getattr(importlib.import_module(mock_mod), fn_name), "mock")
    _CACHE[part] = result
    return result


def current_modes():
    """Which parts are real and which are mocks, e.g. {'classifier': 'mock', ...}."""
    return {part: _load(part)[1] for part in _PARTS}


def transcribe_audio(audio_path, language):
    """Speech to text for the voice box. Returns {'text': ..., 'model': ...}.
    The app shows 'text' in an editable box; the student's corrected text is what gets submitted."""
    fn, _ = _load("speech")
    return fn(audio_path, language)


def _ms(start):
    return round((time.perf_counter() - start) * 1000, 1)


def run(question, reply_language="en", transcript_raw=None):
    """Answer one student question.

    question          the text to answer (for voice questions, the student-confirmed transcript)
    reply_language    "en" or "pcm"
    transcript_raw    the untouched speech-to-text output for voice questions, else None
    """
    if reply_language not in LANGUAGES:
        raise ValueError("reply_language must be one of %s" % (LANGUAGES,))
    question = (question or "").strip()

    result = {
        "question": question,
        "language": reply_language,
        "intent": None,
        "confidence": None,
        "classifier": None,
        "retrieval_intent": None,
        "retrieved_ids": [],
        "retrieved": [],
        "answer": "",
        "citations": [],
        "next_steps": [],
        "missing_info": None,
        "transcript_raw": transcript_raw,
        "transcript_final": question if transcript_raw is not None else None,
        "timings_ms": {},
        "modes": current_modes(),
        "warnings": [],
    }
    if not question:
        result["answer"] = "Please type or record a question."
        result["missing_info"] = "No question was provided."
        return result

    classify, _ = _load("classifier")
    retrieve, _ = _load("retriever")
    generate, _ = _load("generator")

    t_all = time.perf_counter()

    t = time.perf_counter()
    c = classify(question)
    result["timings_ms"]["classify"] = _ms(t)
    result["intent"] = c["intent"]
    result["confidence"] = c["confidence"]
    result["classifier"] = c.get("model")

    # The intent only PRIORITISES sources. If the classifier is unsure, search every notice.
    retrieval_intent = c["intent"] if c["confidence"] >= LOW_CONFIDENCE else "any"
    result["retrieval_intent"] = retrieval_intent

    t = time.perf_counter()
    passages = retrieve(question, retrieval_intent, TOP_K)
    result["timings_ms"]["retrieve"] = _ms(t)
    result["retrieved"] = passages
    result["retrieved_ids"] = [p["id"] for p in passages]

    t = time.perf_counter()
    g = generate(question, passages, reply_language)
    result["timings_ms"]["generate"] = _ms(t)
    result["answer"] = g.get("answer", "")
    result["citations"] = g.get("citations", [])
    result["next_steps"] = g.get("next_steps", [])
    result["missing_info"] = g.get("missing_info")

    # Safety check: every citation must be one of the passages the generator was given.
    unknown = [cid for cid in result["citations"] if cid not in result["retrieved_ids"]]
    if unknown:
        result["warnings"].append("Citations not in retrieved passages: %s" % unknown)

    result["timings_ms"]["total"] = _ms(t_all)
    return result


if __name__ == "__main__":
    import json

    demo = [
        ("When do applications close?", "en"),
        ("How much 300-level CS student dey pay for school fees?", "pcm"),
        ("When second semester exam go start?", "pcm"),
    ]
    print("Modes:", current_modes())
    for q, lang in demo:
        out = run(q, lang)
        print("\nQ (%s): %s" % (lang, q))
        print("  intent=%s (%.2f) retrieved=%s" % (out["intent"], out["confidence"], out["retrieved_ids"]))
        print("  answer:", out["answer"])
        print("  timings_ms:", json.dumps(out["timings_ms"]))
