# CONTRACTS.md - CampusDesk AI

This file is the agreement between the four parts of the system. Everyone builds against it.
**Frozen rule:** once a contract is frozen, changing it needs all four owners to agree. You may add fields, never rename or remove them.

## 0. Repo layout

```
data/            notices, fees CSV, manifest, passages.jsonl, intents.csv     (Data owner)
models/          classifier code, checkpoint, label map                        (Model owner)
retrieval/       passage index and retriever                                   (Retrieval owner)
generation/      prompt and generator                                          (Generation owner)
speech/          voice transcription                                           (Model owner)
app/             Gradio app and pipeline                                       (Data owner)
eval/            scoring scripts and saved outputs                             (Data owner)
mocks/           fake versions of every module, so nobody waits for anyone
scripts/         build_corpus.py, check_splits.py
eval_private/    frozen acceptance tests - NOT committed until the system is frozen
```

Conventions used everywhere:
- Language codes: `"en"` (English) and `"pcm"` (Nigerian Pidgin).
- Intent labels (exactly these four strings): `"deadlines"`, `"eligibility"`, `"required_documents"`, `"fees"`.
- Passage IDs: `DOCID#§N.M` for notices (e.g. `NOT-B-2025#§2.2`) and `FEE-CSV-2025#rowCS_200` for fee rows.

## 1. Data files (Data owner produces, everyone reads)

`data/passages.jsonl` - one passage per line:

```json
{"id": "NOT-B-2025#§2.2", "doc_id": "NOT-B-2025", "text": "Applications now close on 10 June 2025 at 23:59 (WAT).",
 "date": "2025-06-08", "version": "v1", "amends": "NOT-A-2025", "format": "PDF", "section": "§2.2", "heading": "NEW CLOSING DATE"}
```

`data/intents.csv` - columns: `text,intent,family_id,split,language` (split is `train`, `val` or `test`).

`data/source_manifest.csv` - columns: `doc_id,title,format,file,date,version,amends,sections_or_rows,permission`.

`data/FEE-CSV-2025.csv` - columns: `programme_code,programme_name,level,session,fee_naira,payment_deadline,late_fee_naira,row_id`.

## 2. Classifier (Model owner produces; Retrieval owner and app consume)

```python
# models/classifier.py
def predict(text: str) -> dict:
    return {"intent": "deadlines", "confidence": 0.94, "model": "tfidf-lr"}   # or "hf-encoder"
```

- `intent` is one of the four labels. `confidence` is a float from 0 to 1.
- Which model is used is chosen by one setting, e.g. environment variable `CLASSIFIER=tfidf` or `encoder`.
- It must accept both English and Pidgin text.

## 3. Retriever (Retrieval owner produces; generator pipeline and app consume)

```python
# retrieval/retriever.py
def retrieve(question: str, intent: str, top_k: int = 3) -> list[dict]:
    return [{"id": "NOT-B-2025#§2.2", "doc_id": "NOT-B-2025", "text": "...", "date": "2025-06-08", "score": 0.88}]
```

- Returns at most `top_k` passages, best first, as in `passages.jsonl` plus a `score`.
- `intent` only **prioritises** likely sources. For multi-part questions or low confidence it must still be able to retrieve from all notices.
- If an amending passage is retrieved, the passage it amends should be reachable too (and vice versa).

## 4. Generator (Generation owner produces; pipeline and app consume)

```python
# generation/generator.py
def answer(question: str, passages: list[dict], language: str) -> dict:
    return {
        "answer": "No. Application don close on 10 June [NOT-B-2025#§2.2].",
        "citations": ["NOT-B-2025#§2.2"],
        "next_steps": ["Get your fee receipt", "Prepare your student ID"],
        "missing_info": None,        # a string naming what the notices do not say, or None
    }
```

Rules:
- Reply in the requested `language` (`"en"` or `"pcm"`).
- Every material claim is followed by a citation, and every ID in `citations` must be one of the passages given.
- Apply an amendment only to the rule it changes (e.g. closing date from NOT-B, documents from NOT-A or NOT-D).
- If the notices don't say, put it in `missing_info` and do not guess. For partial questions, answer the supported part too.

## 5. Speech (Model owner produces; app consumes)

```python
# speech/transcribe.py
def transcribe(audio_path: str, language: str) -> dict:
    return {"text": "I fit still apply on 12 June?", "model": "whisper-small"}
```

The app shows `text` in an editable box. The student's corrected text is what gets submitted. Text input always works as a fallback.

## 6. Pipeline answer object (the single shape the app and scoring script read)

```python
# app/pipeline.py
def run(question: str, reply_language: str, transcript_raw: str | None = None) -> dict:
    return {
        "question": "...",                  # text actually submitted
        "language": "pcm",                  # reply language
        "intent": "deadlines",
        "confidence": 0.94,
        "classifier": "tfidf-lr",
        "retrieved_ids": ["NOT-B-2025#§2.2", "NOT-A-2025#§2.2", "NOT-D-2025#§1.1"],   # top 3, in order
        "retrieved": [{"id": "...", "text": "...", "score": 0.88}],
        "answer": "...",
        "citations": ["NOT-B-2025#§2.2"],
        "next_steps": [],
        "missing_info": None,
        "transcript_raw": None,             # set for voice questions
        "transcript_final": None,           # what the student confirmed
        "timings_ms": {"classify": 5, "retrieve": 20, "generate": 900, "total": 940},
    }
```

`retrieved_ids` is what recall@3 is scored on. `timings_ms` feeds the response-time vs quality trade-off in the report.

## 7. Mocks

Every module has a fake version in `mocks/` with the same function name and return shape (fixed intent, fixed passage, fixed answer). Develop against mocks first and swap in the real module as soon as it lands.

## 8. Working rules

- `main` always runs. Nobody pushes to `main`; work on your own branch and open a pull request.
- The frozen 12 acceptance pairs are used once, on the frozen system. Develop on the separate dev set.
- Pin model IDs, seeds and settings in the code or README.