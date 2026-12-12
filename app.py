"""
Simple RAG Agent: chat with your documents in the browser (Streamlit).

    streamlit run app.py

This is the web version of main.py. The pipeline is exactly the same:
    safety check  ->  retrieve  ->  generate  ->  self-critique  ->  safety check  ->  remember

One difference: memory. main.py saves the conversation to chat_history.json,
which is fine when you are the only user. On a website, everyone would share
that one file (and Render wipes it on every restart). So here each visitor's
conversation lives in their own browser session (`st.session_state`) instead.

Optional: set APP_PASSWORD (in .env or in Render's dashboard) and visitors must
type it before they can ask anything. That stops strangers spending your OpenAI credit.
"""

import hmac
import os
import sys

import streamlit as st

st.set_page_config(page_title="Simple RAG Agent", page_icon="📄")

# A missing package almost always means Streamlit was started from a different
# Python than the project's .venv (e.g. Anaconda's `streamlit`). Say how to fix
# that, instead of showing a traceback.
try:
    import config
    import safety
    if config.LLM_PROVIDER == "bedrock":
        if config.VECTOR_STORE == "pgvector":   # VECTOR_STORE=pgvector: Aurora PostgreSQL (section C)
            from ingest_pgvector import build_index, docs_changed_since_index, get_embeddings, index_exists
        else:
            from ingest_chroma import build_index, docs_changed_since_index, get_embeddings, index_exists
        from rag_bedrock import answer_question, get_index
    else:
        from ingest import build_index, docs_changed_since_index, get_embeddings, index_exists
        from rag import answer_question, get_index
except ModuleNotFoundError as error:
    st.error(
        f"**Missing package: `{error.name}`.**\n\n"
        f"Streamlit is running from this Python, which doesn't have the project's packages:\n\n"
        f"`{sys.executable}`\n\n"
        "Stop it (Ctrl+C), then start it from the project's virtual environment:\n\n"
        "```bash\n"
        "source .venv/bin/activate\n"
        "pip install -r requirements.txt\n"
        "python -m streamlit run app.py\n"
        "```"
    )
    st.stop()


# ---------------------------------------------------------------- Load once per server

@st.cache_resource(show_spinner="Loading the documents and the embedding model...")
def load_pipeline():
    """Build the index if needed, then load the slow parts once for every visitor.

    On Render the build command already runs `python ingest.py`, so this only
    loads. Locally it also builds or rebuilds the index, just like main.py does.
    """
    if not index_exists() or docs_changed_since_index():
        build_index()
    get_embeddings()
    get_index()
    return True


# ---------------------------------------------------------------- Optional password

def password_ok():
    """True if no APP_PASSWORD is set, or this visitor has already typed it correctly."""
    expected = os.getenv("APP_PASSWORD", "")
    if not expected or st.session_state.get("unlocked"):
        return True

    st.title("📄 Simple RAG Agent")
    typed = st.text_input("Password", type="password")
    if typed:
        # compare_digest takes the same time whatever the input, so the
        # password can't be guessed one character at a time by timing replies.
        if hmac.compare_digest(typed.encode(), expected.encode()):
            st.session_state.unlocked = True
            st.rerun()
        st.error("Wrong password.")
    return False


# ---------------------------------------------------------------- Chat helpers

def show_message(message, show_debug):
    with st.chat_message("assistant" if message["role"] == "model" else "user"):
        st.markdown(message["text"])
        if message.get("sources"):
            st.caption("Sources: " + "; ".join(message["sources"]))
        if show_debug and message.get("notes"):
            st.caption(" · ".join(message["notes"]))


def recent_history():
    """The last few messages, in the plain {"role", "text"} shape rag.py expects."""
    return [{"role": m["role"], "text": m["text"]} for m in st.session_state.messages][-config.HISTORY_WINDOW:]


def handle_question(question, show_debug):
    # 1. Check the question BEFORE spending any work on it.
    check = safety.check_question(question)
    for note in check.notes:
        (st.info if check.allowed else st.warning)(note)
    if not check.allowed:
        return

    user_message = {"role": "user", "text": check.text}
    show_message(user_message, show_debug)

    # 2-4. Retrieve, generate and critique (all inside rag.py).
    with st.spinner("Searching the documents..."):
        result = answer_question(check.text, recent_history())

    # 5. Check the answer BEFORE showing it.
    answer = {
        "role": "model",
        "text": safety.check_answer(result["answer"]),
        "sources": result["sources"],
        "notes": result["notes"],
    }
    show_message(answer, show_debug)

    # 6. Remember it, for this visitor only. Drop the oldest messages past the limit.
    st.session_state.messages = (st.session_state.messages + [user_message, answer])[-config.MAX_SAVED_MESSAGES:]


# ---------------------------------------------------------------- The page

def main():
    if not password_ok():
        return

    load_pipeline()
    st.session_state.setdefault("messages", [])

    with st.sidebar:
        if config.USE_AI and config.LLM_PROVIDER == "bedrock":
            store = "Aurora pgvector" if config.VECTOR_STORE == "pgvector" else "ChromaDB"
            st.success(f"AI mode: Amazon Bedrock ({config.CHAT_MODEL_ID}), vectors in {store}")
        elif config.USE_AI:
            st.success(f"AI mode: OpenAI ({config.OPENAI_MODEL})")
        elif config.OFFLINE_MODE:
            st.warning("Offline mode (OFFLINE_MODE=true): answers are the matching passages.")
        else:
            st.warning("Offline mode (no OPENAI_API_KEY set): answers are the matching passages.")
        documents = sorted(p.name for p in config.DOCS_DIR.glob("*") if p.suffix.lower() in (".pdf", ".txt", ".md"))
        st.markdown("**Documents**\n" + "\n".join(f"- {name}" for name in documents))
        show_debug = st.toggle("Show debug notes", value=False)
        if st.button("Clear conversation"):
            st.session_state.messages = []
            st.rerun()

    st.title("📄 Simple RAG Agent")
    st.caption("Ask questions about the documents listed in the sidebar.")

    for message in st.session_state.messages:
        show_message(message, show_debug)

    question = st.chat_input("e.g. What was the efficacy rate of T001?")
    if question:
        handle_question(question, show_debug)


main()
