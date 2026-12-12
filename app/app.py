"""CampusDesk AI - Gradio app.

Run from the repo root:
    python app/app.py
(or: python -m app.app)

The app only talks to app/pipeline.py, so it works with mocks today and with the real
classifier, retriever, generator and speech model as they are added.
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import gradio as gr  # noqa: E402

from app import pipeline  # noqa: E402

LANG = {"English": "en", "Nigerian Pidgin": "pcm"}
INTENT_LABELS = {
    "deadlines": "Deadlines",
    "eligibility": "Eligibility",
    "required_documents": "Required documents",
    "fees": "Fees",
}

PRIVACY = (
    "All names, notices and recordings in this demo are fictional or recorded with permission. "
    "The app does not save recordings or transcripts; they are kept in memory for the current "
    "session only. Gradio may keep temporary audio files while it is running. "
    "*(Draft: confirm this matches the final code before submission.)*"
)


def _mode_banner():
    modes = pipeline.current_modes()
    mocks = [part for part, mode in modes.items() if mode == "mock"]
    if not mocks:
        return ""
    return "**Note:** running with mock components for: %s. Answers are placeholders for those parts." % ", ".join(mocks)


def do_transcribe(audio_path, speak_label):
    """Voice box: speech to text. The text goes into the editable question box."""
    if not audio_path:
        return gr.update(), None, "Record or upload a voice note first, or type your question below."
    try:
        out = pipeline.transcribe_audio(audio_path, LANG[speak_label])
    except Exception as exc:  # text input must always remain available
        return gr.update(), None, "Transcription failed (%s). Please type your question below." % exc
    text = out.get("text", "")
    return text, text, "Transcript ready. **Check it and fix any mistakes (dates and 'not' matter), then press Ask.**"


def _format_passage(p, cited):
    tag = " (cited in the answer)" if p["id"] in cited else ""
    date = p.get("date", "")
    return "**%s**%s\n\nNotice %s, dated %s\n\n> %s" % (p["id"], tag, p.get("doc_id", ""), date, p["text"])


def do_ask(question, reply_label, raw_transcript):
    try:
        res = pipeline.run(question, LANG[reply_label], transcript_raw=raw_transcript)
    except Exception as exc:
        msg = "Something went wrong: %s" % exc
        return (msg, "", gr.update(choices=[], value=[], visible=False), "", gr.update(choices=[], value=None),
                "", [], None, {}, None)

    # answer + sources
    answer_md = res["answer"] or ""
    if res["citations"]:
        answer_md += "\n\n**Sources:** " + ", ".join(res["citations"])
    missing_md = ""
    if res["missing_info"]:
        missing_md = "**What the notices do not say:** %s" % res["missing_info"]

    steps = res["next_steps"] or []
    steps_update = gr.update(choices=steps, value=[], visible=bool(steps))

    # demo trace
    t = res["timings_ms"]
    intent_name = INTENT_LABELS.get(res["intent"], res["intent"])
    trace = [
        "**Intent:** %s (confidence %s, classifier: %s)" % (intent_name, res["confidence"], res["classifier"]),
        "**Retrieval mode:** %s" % ("prioritised by intent" if res["retrieval_intent"] == res["intent"] else "all notices (low confidence)"),
        "**Top 3 passages:** %s" % (", ".join(res["retrieved_ids"]) or "none"),
        "**Time (ms):** classify %s, retrieve %s, generate %s, total %s" % (
            t.get("classify"), t.get("retrieve"), t.get("generate"), t.get("total")),
    ]
    if res["transcript_raw"] is not None:
        trace.append("**Voice transcript:** raw = \"%s\" | final = \"%s\"" % (res["transcript_raw"], res["transcript_final"]))
    for w in res["warnings"]:
        trace.append("**Warning:** %s" % w)
    banner = _mode_banner()
    if banner:
        trace.append(banner)

    # evidence viewer
    ids = res["retrieved_ids"]
    first = _format_passage(res["retrieved"][0], res["citations"]) if res["retrieved"] else ""
    return (answer_md, missing_md, steps_update, "\n\n".join(trace),
            gr.update(choices=ids, value=ids[0] if ids else None), first,
            res["retrieved"], res["citations"], res, None)


def show_passage(passage_id, retrieved, cited):
    for p in retrieved or []:
        if p["id"] == passage_id:
            return _format_passage(p, cited or [])
    return ""


def build():
    with gr.Blocks(title="CampusDesk AI") as demo:
        gr.Markdown("# CampusDesk AI\nAsk about the KSTU bursary in English or Nigerian Pidgin. "
                    "Every answer shows the notice passages it came from.")

        raw_state = gr.State(None)       # untouched transcript from the speech model
        retrieved_state = gr.State([])
        cited_state = gr.State([])

        with gr.Row():
            reply_lang = gr.Radio(list(LANG), value="English", label="Reply language")
            speak_lang = gr.Radio(list(LANG), value="English", label="Language of my voice note")

        with gr.Accordion("Voice note (optional)", open=False):
            audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Record or upload")
            transcribe_btn = gr.Button("Transcribe")
            voice_status = gr.Markdown("")

        question = gr.Textbox(label="Your question (type here, or edit the transcript)", lines=3,
                              placeholder="e.g. When do applications close?")
        ask_btn = gr.Button("Ask", variant="primary")

        answer = gr.Markdown(label="Answer")
        missing = gr.Markdown("")
        next_steps = gr.CheckboxGroup(label="Next steps", choices=[], visible=False)

        with gr.Accordion("Evidence: open the passages", open=True):
            passage_pick = gr.Dropdown(label="Retrieved passage", choices=[], interactive=True)
            passage_view = gr.Markdown("")

        with gr.Accordion("Demo trace", open=False):
            trace = gr.Markdown("")
        with gr.Accordion("Full answer object (for testing)", open=False):
            raw_json = gr.JSON()

        gr.Examples(
            examples=[["When do applications close?"],
                      ["I fit still apply on 12 June? Which paper I need carry?"],
                      ["How much 300-level CS student dey pay for school fees?"]],
            inputs=[question], label="Try an example")

        gr.Markdown("**Privacy:** " + PRIVACY)

        transcribe_btn.click(do_transcribe, [audio, speak_lang], [question, raw_state, voice_status])
        ask_btn.click(
            do_ask, [question, reply_lang, raw_state],
            [answer, missing, next_steps, trace, passage_pick, passage_view,
             retrieved_state, cited_state, raw_json, raw_state])
        passage_pick.change(show_passage, [passage_pick, retrieved_state, cited_state], passage_view)
    return demo


if __name__ == "__main__":
    build().launch()
