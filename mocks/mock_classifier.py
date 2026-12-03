"""Mock classifier. Same contract as models/classifier.py: predict(text) -> dict."""

KEYWORDS = {
    "deadlines": ["deadline", "close", "closing", "closes", "open", "opens", "last day", "extend",
                  "extension", "late", "date", "when", "which day", "time"],
    "eligibility": ["eligible", "eligibility", "qualify", "cgpa", "probation", "resident", "hostel",
                    "kaduna", "disciplinary", "who", "first-year", "100-level"],
    "required_documents": ["document", "attach", "upload", "receipt", "id card", "student id", "bank",
                           "paper", "checklist", "statement", "pdf", "carry", "file"],
    "fees": ["fee", "fees", "tuition", "pay", "naira", "cost", "how much", "price"],
}


def predict(text: str) -> dict:
    t = text.lower()
    scores = {intent: sum(1 for k in words if k in t) for intent, words in KEYWORDS.items()}
    best = max(scores, key=scores.get)
    if scores[best] == 0:
        return {"intent": "deadlines", "confidence": 0.25, "model": "mock"}
    total = sum(scores.values())
    return {"intent": best, "confidence": round(scores[best] / total, 2), "model": "mock"}
