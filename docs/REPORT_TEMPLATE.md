# CampusDesk AI - Technical Report (2-4 pages)

Group 27 | Authors: <names>

## 1. System overview (a few lines)
<What the system does. Refer to the architecture diagram in the README: speech model -> intent classifier -> retriever -> generator.>

## 2. One design choice
**Choice:** <e.g. the retriever pulls the amending passage together with the passage it replaced, so the generator always sees the old rule and the dated change>
**Why:** <the problem it solves; the 14 June vs 10 June example>
**Evidence it helped:** <dev recall with vs without, or an example answer before/after>

## 3. Baseline comparison: TF-IDF + logistic regression vs fine-tuned encoder
Same untouched test split (20 requests, 5 per intent) for both. Seed: <42>. Encoder: <model ID, revision>, settings: <lr, epochs, batch size>.

| Model | Macro-F1 | Accuracy |
|---|---|---|
| TF-IDF + LR (<features, C>) | | |
| Fine-tuned encoder | | |

- Test count per intent: <deadlines, eligibility, required_documents, fees>
- Confusion matrix: include `models/confusion_encoder.png`
- Labels it confuses, with 2 examples: <from results.json confused_examples>
- Caveat: the test set is tiny (20 rows), so a gap of one or two requests changes macro-F1 noticeably.
- **Deployed classifier:** <tfidf / encoder>. **Reason:** <accuracy vs size, speed and simplicity>.

## 4. End-to-end results (24 held-out prompts, scored once on the frozen system)
| Measure | Result | How scored |
|---|---|---|
| Evidence recall@3 (20 prompts) | | automatic |
| Supported answers (of 20) | | human judgement, rule in `eval/score.py` |
| Handling unknowns (of 8) | | human judgement |
| English-Pidgin consistency (of 12 pairs) | | human judgement |
| Voice: raw transcripts keeping dates/negation (of 4) | | human judgement |

A better classifier score alone did not tell us whether students got the right deadline: <one sentence on what the end-to-end test showed that the classifier test did not>.

## 5. Three failures or fragile cases
For each: **case**, **evidence** (retrieved IDs, answer, transcript), **stage that caused it** (speech / classifier / retriever / generator), **targeted fix**.

1. <case> ...
2. <case> ...
3. <case> ...

## 6. The change I would make first
<One change, why it comes first, and the retest result if you ran it. Label a retest separately: "Retest after fix, not part of the main results".>

## 7. Observed trade-off
<e.g. response time vs answer quality: the 1.5B model averaged X ms and answered Y of 20 correctly; the extractive fallback averaged Z ms and answered W. Use `timings_ms` from the saved outputs.>

## 8. Privacy note
<Must match the code. Draft: All names and notices are fictional. Voice notes are transcribed locally by <model>; the app does not save recordings or transcripts and keeps the transcript in memory for the session only. Gradio may keep temporary audio files while it runs. Voice test recordings were made by team members who agreed to share them.>
