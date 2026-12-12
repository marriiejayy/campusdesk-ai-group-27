"""CampusDesk AI intent classifier (runtime). Implements CONTRACTS.md section 2.

    predict(text) -> {"intent": ..., "confidence": ..., "model": ...}

Which model runs is decided by, in order: the CLASSIFIER environment variable ("tfidf" or "encoder"),
then the line in models/chosen.txt, then "tfidf". Train first with:  python models/train_classifiers.py
"""
import json
import os

HERE = os.path.abspath(os.path.dirname(__file__))
TFIDF_PATH = os.path.join(HERE, "tfidf_lr.joblib")
ENCODER_DIR = os.path.join(HERE, "encoder")

if not os.path.exists(TFIDF_PATH):  # lets the pipeline fall back to the mock until training has been run
    raise ImportError("No trained classifier found. Run: python models/train_classifiers.py")

_CACHE = {}


def _choice():
    c = os.environ.get("CLASSIFIER", "").strip().lower()
    if not c:
        path = os.path.join(HERE, "chosen.txt")
        c = open(path).read().strip().lower() if os.path.exists(path) else "tfidf"
    return c if c in ("tfidf", "encoder") else "tfidf"


def _load_tfidf():
    if "tfidf" not in _CACHE:
        import joblib
        _CACHE["tfidf"] = joblib.load(TFIDF_PATH)
    return _CACHE["tfidf"]


def _load_encoder():
    if "encoder" not in _CACHE:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(ENCODER_DIR)
        model = AutoModelForSequenceClassification.from_pretrained(ENCODER_DIR).eval()
        labels = json.load(open(os.path.join(HERE, "label_map.json")))["id2label"]
        _CACHE["encoder"] = (tok, model, labels, torch)
    return _CACHE["encoder"]


def predict(text: str) -> dict:
    if _choice() == "encoder" and os.path.isdir(ENCODER_DIR):
        tok, model, labels, torch = _load_encoder()
        with torch.no_grad():
            enc = tok([text], truncation=True, max_length=64, return_tensors="pt")
            probs = torch.softmax(model(**enc).logits, -1)[0]
        i = int(probs.argmax())
        return {"intent": labels[str(i)], "confidence": round(float(probs[i]), 3), "model": "hf-encoder"}
    art = _load_tfidf()
    pipe = art["pipeline"]
    probs = pipe.predict_proba([text])[0]
    i = int(probs.argmax())
    return {"intent": art["labels"][int(pipe.classes_[i])], "confidence": round(float(probs[i]), 3), "model": "tfidf-lr"}
