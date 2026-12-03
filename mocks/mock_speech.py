"""Mock speech-to-text. Same contract as speech/transcribe.py: transcribe(audio_path, language) -> dict."""


def transcribe(audio_path: str, language: str) -> dict:
    if language == "pcm":
        text = "When application go close?"
    else:
        text = "When do applications close?"
    return {"text": text, "model": "mock"}
