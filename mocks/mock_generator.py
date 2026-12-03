"""Mock generator. Same contract as generation/generator.py: answer(question, passages, language) -> dict.

It does NOT reason about amendments. It just quotes the top passage with a citation so the app
shell, citations panel and scoring script can be built and tested.
"""


def answer(question: str, passages: list, language: str) -> dict:
    if not passages:
        return {"answer": "[mock] No matching notice found.",
                "citations": [],
                "next_steps": [],
                "missing_info": "No notice in the collection covers this question."}
    top = passages[0]
    prefix = "[mock answer]" if language == "en" else "[mock answer - Pidgin]"
    text = "%s %s [%s]" % (prefix, top["text"], top["id"])
    return {"answer": text,
            "citations": [top["id"]],
            "next_steps": ["Mock step: check the cited notice"],
            "missing_info": None}
