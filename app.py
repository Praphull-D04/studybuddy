import os

import streamlit as st

from rag import llm
from rag.loader import chunk_pages, read_pages
from rag.store import KnowledgeBase

st.set_page_config(page_title="StudyBuddy", page_icon=📖"", layout="wide")


def load_secret(name):
    """Copy a setting from .streamlit/secrets.toml (or the Secrets box on Streamlit Cloud)
    into the environment. It stays on the server and is never shown to users."""
    if not os.environ.get(name):
        try:
            os.environ[name] = str(st.secrets[name])
        except Exception:
            pass


load_secret("GEMINI_API_KEY")
load_secret("STUDYBUDDY_PUBLIC")

# Public mode (set STUDYBUDDY_PUBLIC = "1" when you deploy): every visitor gets their own
# private library that lives only in their session and is never written to disk.
PUBLIC = os.environ.get("STUDYBUDDY_PUBLIC") == "1"
MAX_CHUNKS = int(os.environ.get("MAX_CHUNKS_PER_SESSION", "3000"))
# Soft cap on AI requests per browser session, so one visitor can't use up the quota.
MAX_AI_REQUESTS = int(os.environ.get("MAX_AI_REQUESTS_PER_SESSION", "40"))


@st.cache_resource(show_spinner="Loading the search model (only once per start)...")
def warm_up():
    """Load the embedding model now, so the first question doesn't have to wait for it."""
    from rag.store import embed_texts

    embed_texts(["warm up"])
    return True


@st.cache_resource
def shared_kb():
    """Local mode: one saved library, loaded once and shared across reruns."""
    return KnowledgeBase.load()


def get_kb():
    if PUBLIC:
        if "kb" not in st.session_state:
            st.session_state.kb = KnowledgeBase()
        return st.session_state.kb
    return shared_kb()


warm_up()
kb = get_kb()
st.session_state.setdefault("messages", [])
st.session_state.setdefault("ai_requests", 0)


def save_kb():
    if not PUBLIC:  # public mode keeps nothing on the server's disk
        kb.save()


def show_sources(hits):
    with st.expander(f"📎 Sources ({len(hits)})"):
        for i, h in enumerate(hits, 1):
            st.markdown(f"**[{i}] {h['source']} — page {h['page']}** · similarity {h['score']:.2f}")
            text = h["text"]
            st.caption(text[:400] + ("…" if len(text) > 400 else ""))


def ready():
    """Check everything needed for an AI request, and count it against the session cap."""
    if not llm.is_configured():
        st.error("The AI service is not set up on this server yet. (App owner: see the README.)")
        return False
    if not kb.chunks:
        st.info("Upload at least one document in the sidebar first.")
        return False
    if st.session_state.ai_requests >= MAX_AI_REQUESTS:
        st.warning("You've used all the AI requests for this session. Please come back later.")
        return False
    st.session_state.ai_requests += 1
    return True


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("📚 StudyBuddy")
    st.caption("Chat with your notes, quiz yourself, and get revision summaries.")
    quota_box = st.empty()
    if PUBLIC:
        st.caption(
            "🔒 Your documents are private to this session and are not saved on the server. "
            "Passages from them are sent to Google's Gemini to answer your questions."
        )

    st.divider()
    uploads = st.file_uploader(
        "Upload notes (PDF / TXT / MD)", type=["pdf", "txt", "md"], accept_multiple_files=True
    )
    if uploads and st.button("➕ Add to library", use_container_width=True):
        with st.spinner("Reading and indexing..."):
            for u in uploads:
                if u.name in kb.sources():
                    continue
                chunks = chunk_pages(u.name, read_pages(u.name, u.getvalue()))
                if not chunks:
                    st.warning(f"No readable text in {u.name} (is it a scanned PDF?).")
                    continue
                if PUBLIC and len(kb.chunks) + len(chunks) > MAX_CHUNKS:
                    st.warning(f"{u.name} is too big for this demo's library limit. Try a smaller file.")
                    continue
                kb.add(chunks)
            save_kb()

    st.subheader("Your library")
    sources = kb.sources()
    if not sources:
        st.caption("No documents yet.")
    for s in sources:
        c1, c2 = st.columns([5, 1])
        c1.write(f"📄 {s} · {len(kb.chunks_of(s))} chunks")
        if c2.button("🗑", key=f"del_{s}", help=f"Remove {s}"):
            kb.remove(s)
            save_kb()
            st.rerun()

    st.divider()
    selected = st.multiselect("Search only in", sources, help="Leave empty to search every document.")
    top_k = st.slider("Passages to retrieve", 2, 10, 5)
    mode = st.radio("Mode", ["💬 Chat", "📝 Quiz", "📄 Summary"])
    if mode == "💬 Chat" and st.button("🧹 Clear chat"):
        st.session_state.messages = []

# --------------------------------------------------------------------- chat
if mode == "💬 Chat":
    st.header("Chat with your notes")
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("sources"):
                show_sources(m["sources"])

    prompt = st.chat_input("Ask a question about your notes...")
    if prompt and ready():
        history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            try:
                query = llm.standalone_question(history, prompt)
                hits = kb.search(query, k=top_k, only=selected)
                answer = st.write_stream(llm.stream_answer(history, prompt, hits))
                if query != prompt:
                    st.caption(f"🔎 Searched for: {query}")
                show_sources(hits)
            except llm.LLMError as e:
                st.error(str(e))
                st.stop()
        st.session_state.messages += [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer, "sources": hits},
        ]

# --------------------------------------------------------------------- quiz
elif mode == "📝 Quiz":
    st.header("Practice quiz")
    topic = st.text_input("Topic (optional)", placeholder="e.g. deadlock, normalization, Newton's laws")
    n = st.slider("Number of questions", 3, 10, 5)

    if st.button("Generate quiz", type="primary") and ready():
        with st.spinner("Writing questions..."):
            try:
                if topic.strip():
                    hits = kb.search(topic, k=8, only=selected)
                else:
                    hits = kb.sample(8, only=selected)
                st.session_state.quiz = llm.make_quiz(hits, n)
                st.session_state.quiz_id = st.session_state.get("quiz_id", 0) + 1
            except (llm.LLMError, ValueError) as e:
                st.error(f"Could not make the quiz: {e}")

    quiz = st.session_state.get("quiz")
    if quiz:
        qid = st.session_state.quiz_id
        picks = []
        for i, q in enumerate(quiz):
            st.markdown(f"**Q{i + 1}. {q['question']}**")
            picks.append(
                st.radio(
                    "Your answer",
                    q["options"],
                    index=None,
                    key=f"quiz{qid}_{i}",
                    label_visibility="collapsed",
                )
            )
        if st.button("✅ Check answers"):
            score = 0
            for i, q in enumerate(quiz):
                correct = q["options"][q["answer"]]
                if picks[i] == correct:
                    score += 1
                    st.success(f"Q{i + 1}: Correct!")
                else:
                    st.error(f"Q{i + 1}: The answer is **{correct}**. {q.get('explanation', '')}")
            st.metric("Your score", f"{score} / {len(quiz)}")

# ------------------------------------------------------------------ summary
else:
    st.header("Summarise a document")
    if not sources:
        st.info("Upload a document in the sidebar first.")
    else:
        doc = st.selectbox("Choose a document", sources)
        if st.button("Summarise", type="primary") and ready():
            with st.spinner("Reading and summarising..."):
                try:
                    st.session_state.summary = (doc, llm.summarize(kb.chunks_of(doc)))
                except llm.LLMError as e:
                    st.error(str(e))
        if "summary" in st.session_state:
            name, text = st.session_state.summary
            st.subheader(f"Revision notes: {name}")
            st.markdown(text)
            st.download_button("⬇️ Download notes (.md)", text, file_name=f"{name}-summary.md")

# Shown last so the number is up to date after this run's request.
if llm.is_configured():
    left = max(MAX_AI_REQUESTS - st.session_state.ai_requests, 0)
    quota_box.caption(f"AI requests left this session: {left}")
else:
    quota_box.error("AI service is not configured on this server.")
