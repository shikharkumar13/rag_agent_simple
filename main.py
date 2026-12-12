"""
Simple RAG Agent: chat with your documents in the terminal.

    python main.py

Each question goes through:
    safety check  ->  retrieve  ->  generate  ->  self-critique  ->  safety check  ->  remember

Commands while chatting:  /clear  (forget the conversation)   quit  (exit)
"""

import config
import memory
import safety
if config.LLM_PROVIDER == "bedrock":      # LLM_PROVIDER=bedrock in .env
    if config.VECTOR_STORE == "pgvector":     # VECTOR_STORE=pgvector: Aurora PostgreSQL (section C)
        from ingest_pgvector import build_index, docs_changed_since_index, get_embeddings, index_exists
    else:
        from ingest_chroma import build_index, docs_changed_since_index, get_embeddings, index_exists
    from rag_bedrock import answer_question, get_index
else:
    from ingest import build_index, docs_changed_since_index, get_embeddings, index_exists
    from rag import answer_question, get_index


def print_banner():
    if config.USE_AI and config.LLM_PROVIDER == "bedrock":
        store = "Aurora pgvector" if config.VECTOR_STORE == "pgvector" else "ChromaDB"
        mode = f"AI mode (Amazon Bedrock: {config.CHAT_MODEL_ID}, vectors in {store})"
    elif config.USE_AI:
        mode = f"AI mode (OpenAI: {config.OPENAI_MODEL})"
    elif config.OFFLINE_MODE:
        mode = "Offline mode (OFFLINE_MODE=true): answers are the matching passages"
    else:
        mode = "Offline mode (no OPENAI_API_KEY in .env): answers are the matching passages"
    print("=" * 64)
    print(" Simple RAG Agent: ask questions about the files in docs/")
    print(f" {mode}")
    print(" Commands: /clear = forget conversation, quit = exit")
    print("=" * 64)


def handle_question(question, history):
    """Run one question through the whole pipeline. Returns the updated history."""
    # 1. Check the question BEFORE spending any work on it.
    check = safety.check_question(question)
    for note in check.notes:
        print(f"  [safety] {note}")
    if not check.allowed:
        return history

    # 2-4. Retrieve, generate and critique (all inside rag.py).
    result = answer_question(check.text, memory.recent(history))

    # 5. Check the answer BEFORE showing it.
    answer = safety.check_answer(result["answer"])

    print(f"\nAgent: {answer}")
    if result["sources"]:
        print(f"\n  Sources: {'; '.join(result['sources'])}")
    for note in result["notes"]:
        print(f"  [debug] {note}")

    # 6. Remember the cleaned question and the final answer.
    return memory.add_turn(history, check.text, answer)


def main():
    if not index_exists():
        print("No index found yet, so building it from docs/ first (one time only)...")
        build_index()
    elif docs_changed_since_index():
        print("Files in docs/ changed since the index was built, so rebuilding it...")
        build_index()

    # Load the slow parts now, so the first question isn't the one that waits.
    get_embeddings()
    get_index()

    print_banner()
    history = memory.load_history()
    if history:
        print(f"(Resumed a previous conversation: {len(history)} messages. Type /clear to start fresh.)")

    while True:
        try:
            question = input("\nYou: ").strip()
        except EOFError:   # Ctrl+D
            print("\nBye!")
            break

        if not question:
            continue
        if question.lower() in {"quit", "exit"}:
            print("Bye!")
            break
        if question.lower() == "/clear":
            history = memory.clear_history()
            print("Conversation cleared.")
            continue

        history = handle_question(question, history)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:   # Ctrl+C, even while waiting for an answer
        print("\nBye!")
