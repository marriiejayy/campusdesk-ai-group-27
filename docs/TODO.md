# CampusDesk AI - everything left to do, in order

Work on your branch, commit after each step, open a PR (or merge) to `main` when a step works.
Stop and cut from the BOTTOM of this list if time runs out. Steps 1-6 earn most of the marks.

## 0. Add the kit to the repo (10 min)
- [ ] Unzip `remaining_kit.zip` into the repo root (it adds `generation/`, `models/`, `speech/`, `docs/`, `eval/score.py` and replaces `retrieval/retriever.py`).
- [ ] Add these lines to `.gitignore` (the checkpoint is too big for GitHub, which rejects files over 100 MB):
  ```
  models/encoder/
  eval/outputs*.json
  ```
- [ ] Commit: `Add generator, classifier training, speech module, scoring script and docs`

## 1. Install (15 min)
- [ ] `python -m venv .venv`, activate it, then `pip install -r requirements.txt`
- [ ] Install ffmpeg (needed for voice). Windows: `winget install ffmpeg`. Close and reopen the terminal afterwards.
- [ ] Check: `python eval/dev_recall.py` prints recall numbers.

## 2. Train the two classifiers (45 min)  [Model owner job]
The encoder needs a GPU, so use Google Colab (free): Runtime > Change runtime type > T4 GPU.
- [ ] In Colab: clone your repo (or upload the folder), then `!pip install -r requirements.txt`
- [ ] `!python models/train_classifiers.py` (about 5-10 minutes on a T4)
      On a laptop without a GPU use `python models/train_classifiers.py --skip-encoder` for the baseline only.
- [ ] Download from Colab: `models/results.json`, `models/label_map.json`, `models/tfidf_lr.joblib`, `models/chosen.txt`, both `confusion_*.png`, and the whole `models/encoder/` folder.
- [ ] Put them in your repo's `models/` folder. Commit everything EXCEPT `models/encoder/`.
- [ ] Zip `models/encoder/`, upload it to Google Drive (anyone with the link can view), and put the link in the README. The brief accepts a downloadable folder.
- [ ] Open `models/results.json`: it has macro-F1 for both models, counts per intent, the confusion matrix and confused examples. Copy the numbers into the README and the report.
- [ ] Decide the deployed classifier. `models/chosen.txt` holds a suggestion (encoder only if it wins by 0.02 macro-F1, otherwise TF-IDF). Change it if you want, and write WHY in the report. Either choice earns full marks if justified.
- [ ] Note: the test set has only 20 rows, so macro-F1 is noisy. Say so in the report.
- [ ] Commit: `Add trained classifiers and comparison results`

## 3. Test the generator (60 min, mostly waiting for downloads)
- [ ] First run downloads the model (about 3 GB). If your laptop is slow: `set CAMPUSDESK_GEN_MODEL=Qwen/Qwen2.5-0.5B-Instruct` (PowerShell: `$env:CAMPUSDESK_GEN_MODEL="Qwen/Qwen2.5-0.5B-Instruct"`).
- [ ] No GPU or too slow? `$env:CAMPUSDESK_GEN="extractive"` runs without a model (English wording only, but it always works).
- [ ] Run `python -m app.pipeline`, then `python app/app.py`, and try 8-10 DEV questions (not the 24 private ones). Check each answer:
  - cites a real passage ID for every claim
  - gives 10 June (not 14 June) for the closing date
  - says "the notices do not say" for unknowns instead of guessing
  - answers in Pidgin when Pidgin is chosen, keeping dates and numbers unchanged
- [ ] Fix wording problems in `SYSTEM_PROMPT` in `generation/generator.py` (small models need clear, short rules).
- [ ] Commit: `Tune generator prompt on dev questions`

## 4. Voice (45 min)
- [ ] `python app/app.py`, open Voice note, record "When do applications close?", press Transcribe. First run downloads Whisper (about 1 GB).
- [ ] If it fails, the app tells you to type instead. That fallback is a requirement, so test it too.
- [ ] Expect weaker results on Pidgin. That is a finding for the report, not a bug.

## 5. Record the 4 voice tests (30 min)
- [ ] `python eval/score.py voice-template`
- [ ] Write 4 questions in `eval/voice_records.csv` BEFORE recording: 2 English, 2 Pidgin. At least two should contain a date or a negation ("not").
- [ ] Record each in the app. For every one save: the raw transcript, your correction (if any) and the final answer in the CSV. Mark `key_facts_preserved` 1 or 0 for the RAW transcript.
- [ ] `python eval/score.py voice` prints the count.

## 6. FREEZE, then run the final test ONCE (45 min)
- [ ] Commit everything. Tag it: `git tag frozen-v1`. No code or prompt changes after you see the test results (except the labelled fix in step 7).
- [ ] Put `acceptance_tests.json` in `eval_private/` if it is not there already.
- [ ] `python eval/score.py run --tests eval_private/acceptance_tests.json --out eval/outputs.json`
- [ ] `python eval/score.py template --outputs eval/outputs.json --out eval/judgements.csv`
- [ ] Open `eval/judgements.csv` and fill the 1/0 columns by hand using the rules the command printed. Be strict. Wrong dates, uncited claims or guessed answers get 0.
- [ ] `python eval/score.py score --tests eval_private/acceptance_tests.json --outputs eval/outputs.json --judgements eval/judgements.csv`
- [ ] You now have: evidence recall@3 (20 prompts), supported answers (20), handling unknowns (8), consistency (12 pairs), and `eval/per_case_scores.csv`.

## 7. Investigate three failures and make ONE fix (60 min)
- [ ] From `eval/per_case_scores.csv` and the saved answer objects pick 3 failures or fragile cases.
- [ ] For each, find the stage that caused it using the answer object: wrong `intent`? wrong `retrieved_ids`? right passages but a bad `answer`? bad transcript?
- [ ] Write for each: the case, the evidence, the stage, a targeted fix.
- [ ] Make one fix. Run the 24 prompts again into `eval/outputs_retest.json` and report it SEPARATELY as a retest. Never replace the original results.
- [ ] Commit: `Add evaluation outputs, judgements and failure analysis`

## 8. Report, README, packaging (90 min)
- [ ] Fill `docs/REPORT_TEMPLATE.md` (2-4 pages). Export to PDF and add it to the repo.
- [ ] Fill every **TODO** in `README.md`: model IDs and revisions, seed, results, the loading example, limitations, authors, the Drive link for the encoder.
- [ ] Privacy note: write exactly what the code does. Audio is processed locally by Whisper, the app does not save recordings or transcripts, Gradio may keep temporary audio files, and all test material is fictional or recorded with permission.
- [ ] Move `eval_private/acceptance_tests.json` into `eval/` (the submission needs the gold answers) and commit it.
- [ ] `pip freeze > requirements-lock.txt` and commit it.
- [ ] Clean-launch test: clone the repo into a NEW folder, create a new virtual environment, follow only your README, and check the app starts. Fix the README where it fails.
- [ ] Commit: `Add report, final README and lock file`, then merge to `main`.

## 9. Defence (8 minutes) - rehearse twice
- [ ] 2 min: show the architecture diagram and the classifier comparison (macro-F1 table, one confusion pattern).
- [ ] 4 min: ask an UNSEEN question in English or Pidgin, open its citations, then ask something the notices do not cover and show the "notices do not say" answer.
- [ ] 2 min: explain one failure, the stage that caused it, and the fix.
- [ ] Be ready for: "which stage introduced this error?" (answer from the demo trace) and "why did you choose this classifier?"

## If you run out of time, protect in this order
1. Steps 3 and 6 (grounded answers and the final evaluation)
2. Step 2 (classifier comparison)
3. Step 7 (failure analysis) and step 8 (report, README)
4. Step 4-5 (voice): even a thin, honest voice test earns marks
