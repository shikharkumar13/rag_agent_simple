"""
Conversation memory: remember what was said, so follow-up questions make sense.

    You:   What was the efficacy rate of T001?
    Agent: 78%.
    You:   And how many people took part?      <- "took part" in WHAT? Memory answers that.

The history is a plain list of messages, saved to chat_history.json:
    [{"role": "user", "text": "..."}, {"role": "model", "text": "..."}, ...]
("model" is our name for the assistant's side of the chat; rag.ask_ai() renames it
to "assistant", which is what OpenAI expects.)
"""

import json

import config


def load_history(path=config.HISTORY_FILE):
    """Return the saved conversation, or [] if there is none (or the file is broken)."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def save_history(history, path=config.HISTORY_FILE):
    history = history[-config.MAX_SAVED_MESSAGES:]   # forget the oldest messages
    # Write to a temporary file first, then swap it in. If the program crashes
    # mid-write you still have the old, complete file instead of half a file.
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(history, indent=2), encoding="utf-8")
    temp.replace(path)
    return history


def add_turn(history, question, answer, path=config.HISTORY_FILE):
    """Append one question + answer, save, and return the updated history."""
    history = history + [
        {"role": "user", "text": question},
        {"role": "model", "text": answer},
    ]
    return save_history(history, path)


def recent(history):
    """Only the last few messages go to the AI: enough for context, cheap to send."""
    return history[-config.HISTORY_WINDOW:]


def clear_history(path=config.HISTORY_FILE):
    path.unlink(missing_ok=True)
    return []
