"""CampusDesk AI speech-to-text. Implements CONTRACTS.md section 5.

    transcribe(audio_path, language) -> {"text": ..., "model": ...}

Uses a small Hugging Face Whisper model running on THIS machine (nothing is sent to an online service).
It needs ffmpeg installed to read audio files. Whisper has no Nigerian Pidgin setting, so both
languages are decoded as English; expect more errors on Pidgin. That is a finding for the report.

Change the model with the CAMPUSDESK_ASR_MODEL environment variable (default openai/whisper-small).
"""
import os

import transformers  # noqa: F401  (ImportError here lets the pipeline fall back to the mock)

ASR_MODEL = os.environ.get("CAMPUSDESK_ASR_MODEL", "openai/whisper-small")
_PIPE = None


def _pipe():
    global _PIPE
    if _PIPE is None:
        from transformers import pipeline
        _PIPE = pipeline("automatic-speech-recognition", model=ASR_MODEL, chunk_length_s=30)
    return _PIPE


def transcribe(audio_path: str, language: str) -> dict:
    kwargs = {}
    if "whisper" in ASR_MODEL.lower():
        kwargs["generate_kwargs"] = {"language": "english", "task": "transcribe"}
    out = _pipe()(audio_path, **kwargs)
    return {"text": out["text"].strip(), "model": ASR_MODEL}
