# CampusDesk AI

A bilingual (English and Nigerian Pidgin) helpdesk for a **fictional** campus bursary (Kaduna State University of Technology, KSTU). A student types a question or sends a voice note. The app classifies the request, retrieves evidence from the bursary notices, and answers in the student's chosen language with citations to the exact passages.

Capstone project: *Generative AI with Hugging Face* (Group 27).

> **Status:** work in progress. Items marked **TODO** are filled in as each part is finished. Do not trust any number in this README that is not marked as measured.

## How it works

```mermaid
flowchart LR
    V[Voice note] --> S[Speech model]
    S --> T[Editable transcript]
    Q[Typed question] --> P
    T --> P[Pipeline]
    P --> C[Intent classifier]
    C -->|intent| R[Retriever]
    P --> R
    R -->|top 3 passages| G[Generator]
    G --> A[Answer + citations + next steps]
```

| Stage | What it does | Where |
|---|---|---|
| Speech model | Turns a voice note into text the student can edit | `speech/` |
| Intent classifier | Labels the request: deadlines, eligibility, required_documents or fees | `models/` |
| Retriever | Finds the top 3 passages; the intent prioritises likely notices | `retrieval/` |
| Generator | Writes the reply in English or Pidgin, cites each claim, flags missing information | `generation/` |
| Pipeline | Runs the stages in order and returns one answer object | `app/pipeline.py` |

The exact inputs and outputs of each stage are in [`CONTRACTS.md`](CONTRACTS.md).

## Repository layout

```
data/            notices (PDF), fees CSV, source manifest, passages.jsonl, intents.csv
models/          classifiers, checkpoint, label map
retrieval/       passage index and retriever
generation/      prompt and generator
speech/          voice transcription
app/             pipeline and Gradio app
eval/            scoring scripts and saved outputs
mocks/           fake versions of each stage for development
scripts/         build_corpus.py, check_splits.py
CONTRACTS.md     interfaces between the stages
requirements.txt dependencies
```

## Setup

Python 3.10 or 3.11 is recommended. For voice you also need `ffmpeg` installed on your machine.

```bash
git clone <repo-url>
cd campusdeskai_group27

python -m venv .venv
# Windows:      .venv\Scripts\activate
# Mac / Linux:  source .venv/bin/activate

pip install -r requirements.txt
```

## Run

**Pipeline demo (works now, using mocks for any stage that is not built yet):**

```bash
python -m app.pipeline
```

**Gradio app:** **TODO** (launch command: `python app/app.py`, added once the app is built).

Sample inputs:

| Language | Question |
|---|---|
| English | `When do applications close?` |
| Pidgin | `I fit still apply on 12 June? Which paper I need carry?` |

Which stages are real or mock is controlled by `CAMPUSDESK_MODE`:

```bash
CAMPUSDESK_MODE=mock python -m app.pipeline   # always mocks
CAMPUSDESK_MODE=real python -m app.pipeline   # real stages only; errors if one is missing
```
(On Windows PowerShell: `$env:CAMPUSDESK_MODE="mock"` before the command.)

## Data

- **Notices:** 8 PDF notices (NOT-A to NOT-I, without NOT-E) and one CSV fee schedule, all authored for this project and cleared for sharing. They include a dated amendment (NOT-B replaces the closing date in NOT-A), a second amendment (NOT-I corrects the slip room in NOT-F), and a topic left unanswered (late-application appeals in NOT-H).
- **Source manifest:** `data/source_manifest.csv` lists each source's ID, date, version, sections or rows, and permission.
- **Passages:** `data/passages.jsonl` has 112 passages with stable IDs such as `NOT-B-2025#§2.2` and `FEE-CSV-2025#rowCS_200`.
- **Intent dataset:** `data/intents.csv` has 120 requests (30 per intent, English and Pidgin), 48 families, split 80 train / 20 validation / 20 test by family.

Rebuild the corpus files and check the splits:

```bash
python scripts/build_corpus.py
python scripts/check_splits.py
```

## Models

| Item | Value |
|---|---|
| Baseline classifier | TF-IDF + logistic regression. **TODO:** settings |
| Fine-tuned classifier | **TODO:** Hugging Face model ID and revision |
| Retriever | **TODO:** method |
| Generator | **TODO:** Hugging Face model ID |
| Speech model | **TODO:** Hugging Face model ID |
| Deployed classifier | **TODO:** choice and reason |
| Seed | **TODO** |

### Classifier results (held-out test set, same split for both models)

**TODO:** macro-F1 for both models, count per intent, confusion matrix for the fine-tuned model, examples of confused labels.

### Loading the trained classifier

**TODO:** loading example for the checkpoint, adapter and label map.

## Evaluation

- **12 bilingual scenarios (24 prompts)** are kept in a private folder and only run once, on the frozen system. They are added to the repository after testing, together with gold answers, passage IDs, outputs and per-case scores.
- Scores reported: evidence recall at 3 (20 prompts), supported answers (20), handling unknowns (8), consistency across languages (12 pairs). **TODO:** results and the command that recomputes them.
- **Voice test:** four recorded questions, two per language. **TODO:** records and results.

## Privacy note (draft, confirm before submission)

- All student details and recordings are fictional or recorded by team members with permission.
- **TODO:** state whether audio is processed locally or by a hosted service, whether audio files are saved, and how long transcripts are kept. This note must match what the code actually does.

## Known limitations

**TODO:** fill in after testing (for example, speech recognition for Nigerian Pidgin, amendments across notices, questions outside the four intents).

## Team workflow

- Nobody pushes to `main`. Create a branch (`yourname/your-task`), push it, and open a pull request.
- Update your branch from `main` before starting work each day.
- The Data owner reviews and merges pull requests.

## Authors

Group 27: **TODO** (names and roles).