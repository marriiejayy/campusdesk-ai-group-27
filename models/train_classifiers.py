"""Train and compare the two intent classifiers on data/intents.csv.

    1. TF-IDF + logistic regression (baseline)
    2. a small pretrained Hugging Face encoder, fine-tuned on the same labels

Run from the repo root (use Colab with a GPU for the encoder):
    python models/train_classifiers.py
    python models/train_classifiers.py --skip-encoder          # baseline only (fast, CPU)
    python models/train_classifiers.py --model distilbert-base-uncased --epochs 6 --lrs 2e-5,5e-5

Settings are chosen on the VALIDATION split. Both models are then scored once on the same untouched
TEST split. Everything needed for the report is written to models/results.json plus confusion-matrix
images. Saved artifacts: models/tfidf_lr.joblib, models/encoder/ (checkpoint), models/label_map.json.
"""
import argparse
import csv
import json
import os
import platform
import random
import sys
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS = os.path.join(ROOT, "models")
LABELS = ["deadlines", "eligibility", "required_documents", "fees"]
L2I = {l: i for i, l in enumerate(LABELS)}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_data(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    split = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    fam = {}
    for r in rows:
        fam.setdefault(r["family_id"], set()).add(r["split"])
    leaks = [f for f, s in fam.items() if len(s) > 1]
    if leaks:
        sys.exit("Family IDs shared across splits: %s. Fix data/intents.csv first." % leaks)
    return split


def macro_f1(y_true, y_pred):
    return float(f1_score(y_true, y_pred, labels=list(range(len(LABELS))), average="macro", zero_division=0))


def report(texts, y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(LABELS))))
    confused = [{"text": t, "true": LABELS[a], "predicted": LABELS[b]}
                for t, a, b in zip(texts, y_true, y_pred) if a != b]
    return {
        "macro_f1": round(macro_f1(y_true, y_pred), 4),
        "accuracy": round(float(np.mean(np.array(y_true) == np.array(y_pred))), 4),
        "test_count_per_intent": {LABELS[i]: int(c) for i, c in Counter(y_true).items()},
        "confusion_matrix": {"labels": LABELS, "rows_true_cols_pred": cm.tolist()},
        "confused_examples": confused,
    }


def plot_cm(cm, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(LABELS)))
    ax.set_yticks(range(len(LABELS)))
    ax.set_xticklabels(LABELS, rotation=30, ha="right")
    ax.set_yticklabels(LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j, i, int(cm[i][j]), ha="center", va="center", color="black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ baseline
def build_tfidf(kind, C, seed):
    word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=True, sublinear_tf=True)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True, sublinear_tf=True)
    feats = {"word": word, "char": char, "word+char": FeatureUnion([("w", word), ("c", char)])}[kind]
    return Pipeline([("tfidf", feats), ("lr", LogisticRegression(C=C, max_iter=2000, random_state=seed))])


def run_tfidf(split, seed):
    import joblib
    Xtr, ytr = [r["text"] for r in split["train"]], [L2I[r["intent"]] for r in split["train"]]
    Xva, yva = [r["text"] for r in split["val"]], [L2I[r["intent"]] for r in split["val"]]
    Xte, yte = [r["text"] for r in split["test"]], [L2I[r["intent"]] for r in split["test"]]
    tried, best = [], None
    for kind in ("word", "char", "word+char"):
        for C in (1.0, 10.0):
            m = build_tfidf(kind, C, seed).fit(Xtr, ytr)
            f1 = macro_f1(yva, m.predict(Xva))
            tried.append({"features": kind, "C": C, "val_macro_f1": round(f1, 4)})
            if best is None or f1 > best[0]:
                best = (f1, kind, C)
    _, kind, C = best
    model = build_tfidf(kind, C, seed).fit(Xtr, ytr)
    joblib.dump({"pipeline": model, "labels": LABELS}, os.path.join(MODELS, "tfidf_lr.joblib"))
    pred = list(model.predict(Xte))
    out = report(Xte, yte, pred)
    out.update({"chosen_settings": {"features": kind, "C": C}, "validation_grid": tried})
    plot_cm(np.array(out["confusion_matrix"]["rows_true_cols_pred"]), "TF-IDF + LR (test)",
            os.path.join(MODELS, "confusion_tfidf.png"))
    return out


# ------------------------------------------------------------------ fine-tuned encoder
def run_encoder(split, args):
    import math
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    Xtr, ytr = [r["text"] for r in split["train"]], [L2I[r["intent"]] for r in split["train"]]
    Xva, yva = [r["text"] for r in split["val"]], [L2I[r["intent"]] for r in split["val"]]
    Xte, yte = [r["text"] for r in split["test"]], [L2I[r["intent"]] for r in split["test"]]

    def batch(texts):
        enc = tok(texts, padding=True, truncation=True, max_length=64, return_tensors="pt")
        return {k: v.to(device) for k, v in enc.items()}

    def predict(model, texts):
        model.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(texts), 32):
                preds += model(**batch(texts[i:i + 32])).logits.argmax(-1).cpu().tolist()
        return preds

    def new_model():
        return AutoModelForSequenceClassification.from_pretrained(
            args.model, num_labels=len(LABELS),
            id2label={i: l for l, i in L2I.items()}, label2id=L2I).to(device)

    best, tried = None, []
    for lr in [float(x) for x in args.lrs.split(",")]:
        set_seed(args.seed)
        model = new_model()
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        steps = args.epochs * math.ceil(len(Xtr) / args.batch)
        sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
        gen = torch.Generator().manual_seed(args.seed)
        for epoch in range(1, args.epochs + 1):
            model.train()
            order = torch.randperm(len(Xtr), generator=gen).tolist()
            for i in range(0, len(order), args.batch):
                idx = order[i:i + args.batch]
                labels = torch.tensor([ytr[j] for j in idx]).to(device)
                loss = model(**batch([Xtr[j] for j in idx]), labels=labels).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
            f1 = macro_f1(yva, predict(model, Xva))
            tried.append({"lr": lr, "epoch": epoch, "val_macro_f1": round(f1, 4)})
            print("  lr=%g epoch=%d val macro-F1=%.3f" % (lr, epoch, f1))
            if best is None or f1 > best["f1"]:
                best = {"f1": f1, "lr": lr, "epoch": epoch,
                        "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        del model

    model = new_model()
    model.load_state_dict(best["state"])
    out_dir = os.path.join(MODELS, "encoder")
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    pred = predict(model, Xte)
    out = report(Xte, yte, pred)
    out.update({
        "base_model": args.model,
        "model_revision": getattr(model.config, "_commit_hash", None),
        "chosen_settings": {"lr": best["lr"], "epoch": best["epoch"], "batch_size": args.batch,
                            "max_length": 64, "optimizer": "AdamW", "weight_decay": 0.01, "warmup": 0.1},
        "validation_grid": tried,
    })
    plot_cm(np.array(out["confusion_matrix"]["rows_true_cols_pred"]), "Fine-tuned encoder (test)",
            os.path.join(MODELS, "confusion_encoder.png"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "intents.csv"))
    ap.add_argument("--model", default="distilbert-base-uncased")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lrs", default="2e-5,5e-5")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-encoder", action="store_true")
    args = ap.parse_args()

    os.makedirs(MODELS, exist_ok=True)
    set_seed(args.seed)
    split = load_data(args.data)
    print("rows: train %d / val %d / test %d | no family shared across splits" % tuple(len(split[s]) for s in ("train", "val", "test")))
    json.dump({"id2label": {str(i): l for i, l in enumerate(LABELS)}, "label2id": L2I},
              open(os.path.join(MODELS, "label_map.json"), "w"), indent=2)

    results = {"seed": args.seed, "python": platform.python_version(), "data": os.path.relpath(args.data, ROOT)}
    try:
        import sklearn
        results["sklearn"] = sklearn.__version__
        import torch
        import transformers
        results["torch"], results["transformers"] = torch.__version__, transformers.__version__
    except ImportError:
        pass

    print("\n[1/2] TF-IDF + logistic regression")
    results["tfidf_lr"] = run_tfidf(split, args.seed)
    print("  test macro-F1 = %.3f (settings %s)" % (results["tfidf_lr"]["macro_f1"], results["tfidf_lr"]["chosen_settings"]))

    if not args.skip_encoder:
        print("\n[2/2] Fine-tuning %s" % args.model)
        results["encoder"] = run_encoder(split, args)
        print("  test macro-F1 = %.3f (settings %s)" % (results["encoder"]["macro_f1"], results["encoder"]["chosen_settings"]))
        gain = results["encoder"]["macro_f1"] - results["tfidf_lr"]["macro_f1"]
        suggested = "encoder" if gain >= 0.02 else "tfidf"
        results["suggested_classifier"] = suggested
        results["suggestion_rule"] = "encoder only if it beats TF-IDF by at least 0.02 macro-F1; otherwise the simpler, faster TF-IDF. Override by editing models/chosen.txt and justify in the report."
    else:
        suggested = "tfidf"
        results["suggested_classifier"] = "tfidf"
    chosen_path = os.path.join(MODELS, "chosen.txt")
    if not os.path.exists(chosen_path):
        open(chosen_path, "w").write(suggested + "\n")

    json.dump(results, open(os.path.join(MODELS, "results.json"), "w"), indent=2)
    print("\nSaved models/results.json, label_map.json, confusion images. Deployed classifier: %s" %
          open(chosen_path).read().strip())


if __name__ == "__main__":
    main()
