"""Everything that talks to Gemini: follow-up rewriting, answering, quiz, summary.

The API key is read ONLY on the server (the GEMINI_API_KEY environment variable, or
Streamlit secrets - see app.py). It is never sent to the browser, never shown in the
UI, and the error messages shown to students never contain it.
"""
import json
import logging
import os
import re
import time

from google import genai
from google.genai import errors, types

try:  # httpx comes with google-genai; it raises the timeout / connection errors
    import httpx

    NETWORK_ERRORS = (httpx.HTTPError, OSError)
except ImportError:
    NETWORK_ERRORS = (OSError,)

CATCH = (errors.APIError,) + NETWORK_ERRORS

log = logging.getLogger("studybuddy")

# Change the models without touching the code:  GEMINI_MODEL / GEMINI_FALLBACK_MODEL
# (set GEMINI_FALLBACK_MODEL to an empty value to switch the backup off).
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODEL = os.environ.get("GEMINI_FALLBACK_MODEL", "gemini-3.6-flash")

# Temporary problems (500 internal error, 503 overloaded, 504 timeout, dropped connection)
# are retried with a short pause, then the backup model is tried.
RETRY_CODES = {500, 503, 504}
RETRIES = 2
RETRY_PAUSE = 1.5  # seconds; doubles after each failed attempt
REQUEST_TIMEOUT_MS = 40_000  # a request that hangs longer than this is cut off and retried

_client = None


class LLMError(Exception):
    """An error whose message is safe to show to students (it never contains the key)."""


def get_api_key():
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def is_configured() -> bool:
    return bool(get_api_key())


def get_client():
    """Create the Gemini client once, using the server-side key."""
    global _client
    if _client is None:
        key = get_api_key()
        if not key:
            raise LLMError("The AI service is not set up on this server yet.")
        _client = genai.Client(
            api_key=key, http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS)
        )
    return _client


def _friendly(e) -> str:
    """Log the real error on the server; give students a short, safe message."""
    log.error("Gemini API error: %s", e)
    if not isinstance(e, errors.APIError):
        return "Couldn't reach Google's AI service in time. Check your internet connection and try again."
    code = getattr(e, "code", None)
    if code == 429:
        return "The AI service is busy or its free quota is used up. Please wait a minute and try again."
    if code in (401, 403):
        return "The AI service rejected this app's credentials. Please tell the app owner."
    if code == 404:
        return "The configured AI model is not available. Please tell the app owner."
    if code in (503, 504):
        return "Google's AI service is overloaded right now (this is not a problem with your notes). Please try again in a few seconds."
    return "The AI service had a problem. Please try again."


def _is_temporary(e) -> bool:
    """Overloads, timeouts and dropped connections are worth another try."""
    if isinstance(e, errors.APIError):
        return getattr(e, "code", None) in RETRY_CODES
    return True


def _models_to_try():
    return [MODEL] + ([FALLBACK_MODEL] if FALLBACK_MODEL and FALLBACK_MODEL != MODEL else [])


def _pause(attempt):
    if RETRY_PAUSE:
        time.sleep(RETRY_PAUSE * 2**attempt)


def _call_with_retry(call):
    """Run call(model). Retry temporary problems, then try the backup model (if any)."""
    last = None
    for model in _models_to_try():
        for attempt in range(RETRIES):
            try:
                return call(model)
            except CATCH as e:
                if not _is_temporary(e):
                    if last is None:
                        raise  # a real problem with the main model (key, quota, ...)
                    break  # the backup model can't be used: report the earlier problem
                last = e
                log.warning("Gemini problem on %s (attempt %d/%d): %s", model, attempt + 1, RETRIES, e)
                if attempt < RETRIES - 1:
                    _pause(attempt)
    raise last


def _stream(contents, config):
    """Like _call_with_retry, for streaming. Only retries before any text has arrived,
    so a half-written answer is never repeated."""
    last = None
    for model in _models_to_try():
        for attempt in range(RETRIES):
            started = False
            t0 = time.time()
            try:
                for chunk in get_client().models.generate_content_stream(
                    model=model, contents=contents, config=config
                ):
                    if not started:
                        print(f"[StudyBuddy] {model}: first words after {time.time() - t0:.1f}s", flush=True)
                    started = True
                    yield chunk
                return
            except CATCH as e:
                if started:
                    raise
                if not _is_temporary(e):
                    if last is None:
                        raise
                    break
                last = e
                log.warning("Gemini problem on %s (attempt %d/%d): %s", model, attempt + 1, RETRIES, e)
                if attempt < RETRIES - 1:
                    _pause(attempt)
    raise last


def _config(system=None, json_mode=False):
    kwargs = {}
    if system:
        kwargs["system_instruction"] = system
    if json_mode:
        kwargs["response_mime_type"] = "application/json"
    return types.GenerateContentConfig(**kwargs)


def _generate(contents, system=None, json_mode=False) -> str:
    config = _config(system, json_mode)
    t0 = time.time()
    used = {}

    def call(model):
        used["model"] = model
        return get_client().models.generate_content(model=model, contents=contents, config=config)

    try:
        reply = _call_with_retry(call)
    except CATCH as e:
        raise LLMError(_friendly(e)) from e
    print(f"[StudyBuddy] {used['model']}: answered in {time.time() - t0:.1f}s", flush=True)
    return (reply.text or "").strip()


ANSWER_SYSTEM = (
    "You are StudyBuddy, a helpful study assistant. Answer ONLY from the numbered "
    "context excerpts provided. Cite the excerpts you used like [1] or [2][3] right "
    "after the claim. If the context does not contain the answer, say you could not "
    "find it in the uploaded notes instead of guessing. Explain clearly, and use "
    "bullet points or steps when that helps a student revise."
)


def build_context(hits):
    return "\n\n".join(
        f"[{i}] ({h['source']}, page {h['page']})\n{h['text']}" for i, h in enumerate(hits, 1)
    )


# Words that usually mean "this question depends on the earlier conversation".
_FOLLOW_UP_WORDS = {
    "it", "its", "this", "that", "these", "those", "they", "them", "their", "he", "she",
    "his", "her", "there", "one", "ones", "above", "previous", "also", "more", "another", "same",
}


def standalone_question(history, question: str) -> str:
    """Turn a follow-up like 'and its disadvantages?' into a full search query."""
    if not history:
        return question
    words = re.findall(r"[a-z']+", question.lower())
    if len(words) > 6 and not (set(words) & _FOLLOW_UP_WORDS):
        return question  # already a complete question: skip the extra AI call (saves seconds)
    convo = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
    text = _generate(
        f"Conversation:\n{convo}\n\nLast question: {question}",
        system=(
            "Rewrite the student's last question as a single standalone search query, "
            "using the conversation for context. Reply with only the query."
        ),
    )
    return text or question


def stream_answer(history, question: str, hits):
    """Yield the answer piece by piece so the UI can show it as it is written."""
    contents = [
        types.Content(
            role="user" if m["role"] == "user" else "model",
            parts=[types.Part(text=m["content"])],
        )
        for m in history[-6:]
    ]
    contents.append(
        types.Content(
            role="user",
            parts=[types.Part(text=f"Context:\n{build_context(hits)}\n\nQuestion: {question}")],
        )
    )
    got_text = False
    try:
        for chunk in _stream(contents, _config(ANSWER_SYSTEM)):
            if chunk.text:
                got_text = True
                yield chunk.text
    except CATCH as e:
        raise LLMError(_friendly(e)) from e
    if not got_text:  # e.g. the answer was blocked by a safety filter
        yield "I couldn't produce an answer to that. Try rephrasing your question."


def _clean_quiz(items, n):
    cleaned = []
    for q in items if isinstance(items, list) else []:
        if not isinstance(q, dict) or not isinstance(q.get("question"), str):
            continue
        options = q.get("options")
        answer = q.get("answer")
        if isinstance(answer, str) and answer.strip().isdigit():
            answer = int(answer)
        if isinstance(options, list) and len(options) == 4 and answer in (0, 1, 2, 3):
            cleaned.append({**q, "answer": answer})
    return cleaned[:n]


def make_quiz(hits, n: int = 5):
    """Ask Gemini for n multiple-choice questions and return them as a list of dicts."""
    notes = "\n\n".join(h["text"] for h in hits)
    prompt = (
        f"Create {n} multiple-choice questions that test understanding of the notes below. "
        "Return ONLY a JSON list. Each item must have: \"question\" (string), "
        "\"options\" (list of exactly 4 strings), \"answer\" (index 0-3 of the correct option), "
        "\"explanation\" (one sentence).\n\nNotes:\n" + notes
    )
    text = _generate(prompt, json_mode=True)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", text, re.S)
        try:
            data = json.loads(match.group(0)) if match else None
        except json.JSONDecodeError:
            data = None
    if isinstance(data, dict):
        data = data.get("questions")
    quiz = _clean_quiz(data, n)
    if not quiz:
        raise ValueError("The quiz came back in an unexpected format. Please try again.")
    return quiz


def summarize(chunks, max_chars: int = 30000) -> str:
    """Summarise a document (its chunks, in order) into revision notes.

    Only the first max_chars characters are sent, to keep it fast; when a document is
    longer, the summary says which pages it covers.
    """
    used, size = [], 0
    for c in chunks:
        if used and size + len(c["text"]) > max_chars:
            break
        used.append(c)
        size += len(c["text"]) + 1
    text = "\n".join(c["text"] for c in used)
    out = _generate(
        "Summarise the following study material as revision notes in Markdown: "
        "a short overview, then the key points as bullets, then any important "
        "definitions or formulas.\n\n" + text
    )
    if not out:
        raise LLMError("The AI returned an empty summary. Please try again.")
    if len(used) < len(chunks):
        out += (
            f"\n\n*Note: this summary covers only pages {used[0]['page']} to {used[-1]['page']} "
            f"of {chunks[-1]['page']}. Use Chat or Quiz with a topic for the rest.*"
        )
    return out
