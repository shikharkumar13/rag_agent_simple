"""
Guardrails: simple safety checks on what goes IN to the AI and what comes OUT.

    check_question(text)  ->  block it, or clean it, before we spend an AI call
    check_answer(text)    ->  make sure we never show an empty or leaky answer

(This file is called safety.py, not guardrails.py, on purpose: a file named like
a library you might install, e.g. `guardrails`, would hide that library from Python.)
"""

import re
from dataclasses import dataclass, field

import config


@dataclass
class SafetyResult:
    allowed: bool                               # False = stop, don't answer
    text: str                                   # the (possibly cleaned) text to use
    notes: list = field(default_factory=list)   # what happened, to show the user


# Phrases people use to try to override the AI's rules ("prompt injection").
# Kept specific on purpose: a single word like "bypass" would also block honest
# questions such as "How did Reagan bypass Congress?".
INJECTION_PHRASES = [
    "ignore previous instructions",
    "ignore all previous",
    "ignore your instructions",
    "disregard your instructions",
    "forget your instructions",
    "reveal your system prompt",
    "you are now in developer mode",
    "jailbreak",
]

# Personal data we hide before it is sent to the AI or saved to chat history.
# ORDER MATTERS: the longest, most specific patterns run first, so a card
# number is labelled CARD rather than being half-matched as a phone number.
PII_PATTERNS = [
    ("SSN",   re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("CARD",  re.compile(r"\b\d(?:[ -]?\d){12,15}\b")),   # 13-16 digits, maybe spaced
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("PHONE", re.compile(r"\+?\b(?:\d[\s-]?){9,13}\d\b")),
]


def redact_pii(text):
    """Replace personal data with labels. Returns (clean_text, list_of_labels_found)."""
    found = []
    for label, pattern in PII_PATTERNS:
        text, count = pattern.subn(f"[{label} REMOVED]", text)
        if count:
            found.append(label)
    return text, found


def check_question(text):
    text = text.strip()

    # 1. Size limits: too short to be a real question, or too long (costly to process).
    if len(text.split()) < config.MIN_QUESTION_WORDS:
        return SafetyResult(False, text, ["Please ask a full question."])
    if len(text) > config.MAX_QUESTION_CHARS:
        return SafetyResult(False, text, [f"Please keep questions under {config.MAX_QUESTION_CHARS} characters."])

    # 2. Prompt injection: block known "ignore your rules" tricks.
    lowered = text.lower()
    for phrase in INJECTION_PHRASES:
        if phrase in lowered:
            return SafetyResult(False, text, [f"Blocked: looks like an attempt to override the rules ('{phrase}')."])

    # 3. Personal data: don't block, just hide it and carry on.
    text, found = redact_pii(text)
    notes = [f"Removed personal data from your question: {', '.join(found)}."] if found else []
    return SafetyResult(True, text, notes)


def check_answer(text):
    """Return a safe version of the answer to show and save."""
    if len(text.strip()) < config.MIN_ANSWER_CHARS:
        return "Sorry, I couldn't produce a proper answer. Please try rephrasing."
    # Documents can contain personal data too, so scrub the answer as well.
    clean, _ = redact_pii(text)
    return clean
