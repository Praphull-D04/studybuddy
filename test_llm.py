"""Checks for rag/llm.py using a stand-in for the Gemini SDK (no API key, no internet).

Run with:  python test_llm.py
"""
import json
import os
import sys
import types as pytypes

SECRET = "SECRET-TEST-KEY-123"
os.environ["GEMINI_API_KEY"] = SECRET

# ---- a minimal fake of google.genai ------------------------------------------------
google = pytypes.ModuleType("google")
genai = pytypes.ModuleType("google.genai")
gtypes = pytypes.ModuleType("google.genai.types")
gerrors = pytypes.ModuleType("google.genai.errors")


class APIError(Exception):
    def __init__(self, code):
        super().__init__(f"{code} error")
        self.code = code


class Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


gerrors.APIError = APIError
gtypes.Part = lambda text: Obj(text=text)
gtypes.Content = lambda role, parts: Obj(role=role, parts=parts)
gtypes.GenerateContentConfig = lambda **kw: Obj(**kw)
gtypes.HttpOptions = lambda timeout: Obj(timeout=timeout)

CALLS, NEXT, CLIENT_OPTIONS = [], {}, []


class FakeModels:
    """Behaviour is controlled by NEXT: text / chunks = what to return,
    error = always fail with this code, oserror = always fail with a network error,
    fail_times = fail with 503 this many times first,
    bad_model = always fail with 503 when this model is used,
    by_model = {model: code} to fail with a different code per model."""

    def _maybe_fail(self, model):
        if NEXT.get("oserror"):
            raise TimeoutError("timed out")
        if NEXT.get("error"):
            raise APIError(NEXT["error"])
        code = NEXT.get("by_model", {}).get(model)
        if code:
            raise APIError(code)
        if NEXT.get("bad_model") == model:
            raise APIError(503)
        if NEXT.get("fail_times", 0) > 0:
            NEXT["fail_times"] -= 1
            raise APIError(503)

    def generate_content(self, model, contents, config):
        CALLS.append((contents, config, model))
        self._maybe_fail(model)
        return Obj(text=NEXT.get("text"))

    def generate_content_stream(self, model, contents, config):
        CALLS.append((contents, config, model))
        self._maybe_fail(model)
        return iter(Obj(text=t) for t in NEXT.get("chunks", []))


class FakeClient:
    def __init__(self, api_key, http_options=None):
        assert api_key == SECRET
        CLIENT_OPTIONS.append(http_options)
        self.models = FakeModels()


genai.Client = FakeClient
genai.types, genai.errors, google.genai = gtypes, gerrors, genai
sys.modules.update(
    {"google": google, "google.genai": genai, "google.genai.types": gtypes, "google.genai.errors": gerrors}
)

from rag import llm  # noqa: E402  (must come after the fake is installed)

llm.RETRY_PAUSE = 0  # don't really wait between retries in tests
llm.FALLBACK_MODEL = None  # tests that need a backup model switch it on themselves

HITS = [{"source": "os.txt", "page": 2, "text": "Deadlock text", "score": 0.5}]
HIST = [{"role": "user", "content": "what is deadlock"}, {"role": "assistant", "content": "..."}]


def reset(**kw):
    CALLS.clear()
    NEXT.clear()
    NEXT.update(kw)


def test_client_has_a_timeout():
    llm._client = None
    llm.get_client()
    assert CLIENT_OPTIONS[-1].timeout == llm.REQUEST_TIMEOUT_MS


def test_context_has_citation_numbers():
    assert "[1] (os.txt, page 2)" in llm.build_context(HITS)


def test_followup_is_rewritten():
    reset(text="deadlock prevention methods")
    assert llm.standalone_question([], "hi") == "hi" and not CALLS  # no history: no API call
    assert llm.standalone_question(HIST, "how to prevent it?") == "deadlock prevention methods"
    assert CALLS[0][1].system_instruction.startswith("Rewrite")


def test_full_question_skips_the_rewrite_call():
    reset(text="should not be used")
    q = "How can deadlock be prevented in an operating system"
    assert llm.standalone_question(HIST, q) == q and not CALLS
    reset(text="rewritten")
    assert llm.standalone_question(HIST, "Why is it used in operating systems today?") == "rewritten"


def test_stream_answer_maps_roles_and_yields_text():
    reset(chunks=["Four ", None, "conditions [1]."])
    out = "".join(llm.stream_answer(HIST, "q", HITS))
    assert out == "Four conditions [1]."
    contents = CALLS[0][0]
    assert [c.role for c in contents] == ["user", "model", "user"]  # Gemini calls the bot "model"
    assert "Context:" in contents[-1].parts[0].text
    assert "ONLY from the numbered" in CALLS[0][1].system_instruction


def test_stream_answer_empty_has_fallback():
    reset(chunks=[None])
    assert "rephrasing" in "".join(llm.stream_answer([], "q", HITS))


def test_quiz_parsing_and_cleaning():
    good = {"question": "Q1?", "options": ["a", "b", "c", "d"], "answer": "2", "explanation": "x"}
    bad = {"question": "bad", "options": ["a"], "answer": 9}
    reset(text=json.dumps([good, bad]))
    quiz = llm.make_quiz(HITS, 5)
    assert len(quiz) == 1 and quiz[0]["answer"] == 2
    assert CALLS[0][1].response_mime_type == "application/json"
    reset(text="Sure! Here: " + json.dumps([good]))  # text around the JSON still works
    assert len(llm.make_quiz(HITS, 5)) == 1
    reset(text=json.dumps({"questions": [good]}))  # wrapped in an object also works
    assert len(llm.make_quiz(HITS, 5)) == 1


def test_quiz_garbage_raises_valueerror():
    reset(text="no json here")
    try:
        llm.make_quiz(HITS, 3)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_summary():
    reset(text="## Overview\n- point")
    out = llm.summarize([{"text": "abc", "page": 1}])
    assert out == "## Overview\n- point"  # short document: no coverage note


def test_summary_empty_answer_is_an_error():
    reset(text=None)
    try:
        llm.summarize([{"text": "abc", "page": 1}])
        assert False, "expected LLMError"
    except llm.LLMError as e:
        assert "empty" in str(e)


def test_summary_of_long_document_is_capped_and_says_so():
    chunks = [{"text": "x" * 10000, "page": p} for p in range(1, 11)]  # 100,000 characters
    reset(text="## Overview")
    out = llm.summarize(chunks)
    assert len(CALLS[0][0]) < 31000  # only the first part was sent
    assert "pages 1 to 2 of 10" in out


def test_errors_are_friendly_and_never_leak_the_key():
    for code, words in [(429, "quota"), (403, "owner"), (404, "model"), (503, "overloaded"), (500, "problem")]:
        reset(error=code)
        try:
            llm.standalone_question(HIST, "x")
            assert False, "expected LLMError"
        except llm.LLMError as e:
            assert words in str(e) and SECRET not in str(e)
    reset(error=429)
    try:
        "".join(llm.stream_answer([], "q", HITS))
        assert False, "expected LLMError"
    except llm.LLMError as e:
        assert SECRET not in str(e)


def test_overload_503_is_retried_then_succeeds():
    reset(fail_times=1, text="ok")  # fails once, works on the 2nd try
    assert llm.standalone_question(HIST, "x") == "ok"
    assert len(CALLS) == 2


def test_overload_gives_up_after_retries():
    reset(error=503)
    try:
        llm.standalone_question(HIST, "x")
        assert False, "expected LLMError"
    except llm.LLMError as e:
        assert "overloaded" in str(e)
    assert len(CALLS) == llm.RETRIES


def test_network_timeout_is_retried_and_reported():
    reset(oserror=True)
    try:
        llm.standalone_question(HIST, "x")
        assert False, "expected LLMError"
    except llm.LLMError as e:
        assert "reach" in str(e) and SECRET not in str(e)
    assert len(CALLS) == llm.RETRIES


def test_quota_and_key_errors_are_not_retried():
    for code in (429, 403, 404):
        reset(error=code)
        try:
            llm.standalone_question(HIST, "x")
        except llm.LLMError:
            pass
        assert len(CALLS) == 1, code


def test_stream_retries_before_text_starts():
    reset(fail_times=1, chunks=["Hello ", "world"])
    assert "".join(llm.stream_answer([], "q", HITS)) == "Hello world"
    assert len(CALLS) == 2


def test_fallback_model_is_used_when_main_stays_overloaded():
    llm.FALLBACK_MODEL = "backup-model"
    try:
        reset(bad_model=llm.MODEL, text="from backup")
        assert llm.standalone_question(HIST, "x") == "from backup"
        assert CALLS[-1][2] == "backup-model" and len(CALLS) == llm.RETRIES + 1
    finally:
        llm.FALLBACK_MODEL = None


def test_unusable_fallback_does_not_hide_the_overload_message():
    llm.FALLBACK_MODEL = "backup-model"
    try:
        reset(by_model={llm.MODEL: 503, "backup-model": 404})
        try:
            llm.standalone_question(HIST, "x")
            assert False, "expected LLMError"
        except llm.LLMError as e:
            assert "overloaded" in str(e)  # not the confusing "model not available"
    finally:
        llm.FALLBACK_MODEL = None


def test_missing_key_is_reported():
    llm._client = None
    del os.environ["GEMINI_API_KEY"]
    assert not llm.is_configured()
    try:
        llm.get_client()
        assert False, "expected LLMError"
    except llm.LLMError as e:
        assert "not set up" in str(e)
    os.environ["GEMINI_API_KEY"] = SECRET
    assert llm.is_configured()


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"\nAll {len(tests)} tests passed.")
