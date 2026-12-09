# 📚 StudyBuddy: chat with your notes

StudyBuddy is a study assistant built on **Retrieval-Augmented Generation (RAG)**. A student uploads lecture notes or textbook PDFs, then can:

- **Chat** with them and get answers that cite the exact file and page (`[1]`, `[2]`)
- **Practise** with an auto-generated multiple-choice **quiz**, with scoring and explanations
- Get a one-click **revision summary** of any document, downloadable as Markdown

The chatbot only answers from the uploaded material. If the answer is not in the notes, it says so instead of making something up.

## How it works

```
Upload PDF / TXT
      │
      ▼
Page-aware chunking (800 chars, 150 overlap) ──► Embeddings (all-MiniLM-L6-v2) ─┐
      │                                                                          ├─► saved in index/
      └──────────────────────────────────────► BM25 keyword index ───────────────┘

Question ─► follow-ups rewritten into a standalone query
         ─► Hybrid search: BM25 + embeddings, merged with Reciprocal Rank Fusion
         ─► top-k passages ─► Gemini answers only from them, with citations
         ─► streamed answer + expandable "Sources" panel
```

Design choices worth knowing for your viva:

| Feature | Why it is there |
|---|---|
| **Page-aware chunking** | Every chunk remembers its file and page, so citations are exact. |
| **Hybrid search** | Embeddings catch meaning ("memory problem" → "fragmentation"), BM25 catches exact terms ("Banker's algorithm"). Combining them beats either alone. |
| **Reciprocal Rank Fusion** | Merges two ranked lists without having to compare their different score scales. |
| **Follow-up rewriting** | "What are its disadvantages?" is useless as a search query; it is rewritten using chat history into a full question first. |
| **Grounded prompt + citations** | Reduces hallucination and lets the student verify every claim. |
| **Persistent index** | Embeddings are saved to `index/`, so documents are processed only once. |
| **Server-side API key** | The key is never shown to users, never sent to the browser (see "Keeping your API key safe"). |
| **BM25 written from scratch** | `rag/store.py`, about 25 lines, no extra library. |

## Setup

Requires Python 3.10+ and a Gemini API key from [Google AI Studio](https://aistudio.google.com/).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Add your key (it stays on your machine, users never see it):**

1. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`
2. Open it and replace the placeholder with your real key

```toml
GEMINI_API_KEY = "your-real-key"
```

Then start the app:

```bash
streamlit run app.py
```

Alternatively, set an environment variable instead of the file: `export GEMINI_API_KEY="your-key"` (Windows PowerShell: `$env:GEMINI_API_KEY="your-key"`).

Try it with `sample_docs/operating_systems.txt`, then ask:
*"What are the four conditions for deadlock?"*, then *"How can it be prevented?"* (a follow-up), or switch to **Quiz** mode.

The first run downloads the small embedding model (about 90 MB).

### Choosing the Gemini model

The default model is `gemini-3.5-flash-lite` (listed by Google as the fastest stable model), with `gemini-3.6-flash` as an automatic backup when the main one is overloaded (set `GEMINI_FALLBACK_MODEL` to change it, or to an empty value to switch it off). Models and free-tier limits change over time, so if you get a "model not available" message, open Google AI Studio, pick a Flash model your key can use, and set it without editing code:

```bash
export GEMINI_MODEL="the-model-id"      # or add GEMINI_MODEL = "..." to your environment
```

### If you see "503 UNAVAILABLE / high demand"

That is Google's server being overloaded for a moment; it is not a bug in the app and your key is fine. StudyBuddy automatically retries once after a short pause, then switches to the backup model. A request that hangs for more than 40 seconds is cut off and retried. If it still fails, wait a few seconds and ask again. To make it more robust, set a second model to fall back to:

```bash
export GEMINI_FALLBACK_MODEL="another-model-id"   # optional
```

Quota errors (429) and key errors (403) are not retried, since waiting a second would not fix them.

## Keeping your API key safe

- The key is read **only on the server**, from `.streamlit/secrets.toml` or the `GEMINI_API_KEY` environment variable. There is no key box in the interface.
- Error messages shown to users are generic and never contain the key; technical details go to the server log only.
- `.gitignore` excludes `secrets.toml` and `.env`, so the key is not uploaded if you push to GitHub. **Check before every push** that `secrets.toml` does not appear in `git status`.
- If you ever leak the key (a screenshot, a commit), delete it in Google AI Studio and create a new one.
- When you deploy (for example on Streamlit Community Cloud), paste the same `GEMINI_API_KEY = "..."` line into the app's **Secrets** settings instead of uploading the file.
- Each browser session is limited to 40 AI requests (change with `MAX_AI_REQUESTS_PER_SESSION`). This is a *soft* limit that stops accidental overuse; it can be reset by refreshing the page. The real protection is the quota on your key.
- Privacy: check Google's current terms for the free tier, which may allow content sent to it to be used to improve their products. Don't upload private or sensitive documents.

## Deploying (Streamlit Community Cloud, free)

1. **Put the code on GitHub.** In the `studybuddy` folder:
   ```bash
   git init
   git add .
   git status        # CHECK: .streamlit/secrets.toml must NOT be in this list
   git commit -m "StudyBuddy"
   git branch -M main
   git remote add origin https://github.com/YOUR-USERNAME/studybuddy.git
   git push -u origin main
   ```
   (Create the empty `studybuddy` repository on github.com first. A public repository is simplest; your key is not in the code.)
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, click **Create app**, choose **Yup, I have an app**, then pick your repository, branch `main` and the file `app.py`.
3. Open **Advanced settings**, keep the default Python version, and paste this into **Secrets**:
   ```toml
   GEMINI_API_KEY = "your-real-key"
   STUDYBUDDY_PUBLIC = "1"
   ```
4. Click **Deploy**. The first start takes a few minutes while the libraries install and the search model downloads.

What `STUDYBUDDY_PUBLIC = "1"` does: every visitor gets their **own private library** that exists only in their session and is never saved on the server. Without it (local use) there is one shared library saved in `index/`. Visitors must upload their own notes each time they open the app.

Good to know:
- Free apps have limited memory (about 2.7 GB at most, per Streamlit's docs at the time of writing) and go to sleep after 12 hours without visitors; anyone can wake them with one click. This is why the project uses `fastembed` (no PyTorch) instead of `sentence-transformers`.
- All visitors share your Gemini key's quota. Limits in the app: 40 AI requests per session, 25 MB per upload, about 3,000 passages per session (`MAX_AI_REQUESTS_PER_SESSION`, `MAX_CHUNKS_PER_SESSION`).
- Passages from uploaded notes are sent to Gemini. The app says so in the sidebar. Tell your users not to upload private documents.

## Project structure

```
app.py            Streamlit interface (chat, quiz, summary modes)
rag/loader.py     Reads PDF/TXT and splits into page-aware chunks
rag/store.py      Embeddings + BM25 + hybrid search + save/load
rag/llm.py        All Gemini calls: rewrite, answer (streaming), quiz, summary
test_core.py      Tests for chunking, BM25, search, persistence
test_llm.py       Tests for the Gemini layer (uses a fake, no key needed)
sample_docs/      Example notes to try
.streamlit/       secrets.toml.example (key template) and app settings
```

Run the tests (no API key or internet needed): `python test_core.py` and `python test_llm.py`

## Limitations and future work

- Scanned PDFs (images) have no text layer; adding OCR (e.g. Tesseract) would support them.
- Add a **reranker** (cross-encoder) as a second stage for better precision.
- Add an **evaluation script**: a set of question/page pairs to measure retrieval hit-rate, to compare chunk sizes or hybrid vs. embeddings-only with real numbers. This makes a strong results section in your report.
- Swap the file-based index for a vector database (Chroma, Qdrant, pgvector) for larger libraries.
- Add user accounts so each student has a private library (right now all visitors share one library).
