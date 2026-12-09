"""Quick checks for the core logic (no API key or model download needed).

Run with:  python test_core.py
"""
import io
import os
import tempfile
import zlib

import numpy as np

from rag.loader import chunk_pages, read_pages
from rag.store import BM25, KnowledgeBase, tokenize


def fake_embed(texts):
    """A tiny stand-in for the real embedding model: hashed bag-of-words vectors."""
    out = np.zeros((len(texts), 64), dtype="float32")
    for r, t in enumerate(texts):
        for w in tokenize(t):
            out[r, zlib.crc32(w.encode()) % 64] += 1
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return out / norms


def make_kb():
    kb = KnowledgeBase(embed_fn=fake_embed)
    kb.add(
        chunk_pages("os.txt", [(1, "A deadlock happens when processes wait for each other forever."),
                               (2, "Paging divides memory into frames and pages.")])
    )
    kb.add(
        chunk_pages("db.txt", [(1, "Normalization removes redundancy from database tables."),
                               (3, "A primary key uniquely identifies every row in a table.")])
    )
    return kb


def test_chunking_keeps_pages_and_size():
    sentence = "This is a sentence about scheduling. "
    pages = [(1, sentence * 5), (2, sentence * 60)]
    chunks = chunk_pages("a.txt", pages, size=800, overlap=150)
    assert {c["page"] for c in chunks} == {1, 2}
    assert all(len(c["text"]) <= 800 for c in chunks)
    assert sum(1 for c in chunks if c["page"] == 2) >= 3
    assert all(c["source"] == "a.txt" for c in chunks)


def test_chunking_empty_text():
    assert chunk_pages("a.txt", [(1, "   \n  ")]) == []


def test_read_pages():
    assert read_pages("n.txt", b"hello world") == [(1, "hello world")]
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    buf = io.BytesIO()
    writer.write(buf)
    pages = read_pages("blank.pdf", buf.getvalue())
    assert len(pages) == 1 and pages[0][0] == 1
    assert chunk_pages("blank.pdf", pages) == []  # a scanned/blank PDF yields no text


def test_bm25_ranks_by_term_frequency():
    docs = [tokenize(t) for t in ["the cat sat", "dogs bark loudly", "cat and cat and cat"]]
    scores = BM25(docs).scores(tokenize("cat"))
    assert int(np.argmax(scores)) == 2
    assert scores[1] == 0


def test_search_finds_right_chunk():
    kb = make_kb()
    top = kb.search("what is a deadlock", k=1)[0]
    assert top["source"] == "os.txt" and top["page"] == 1
    top = kb.search("primary key", k=1)[0]
    assert top["source"] == "db.txt" and top["page"] == 3


def test_search_filter_and_unknown_words():
    kb = make_kb()
    hits = kb.search("deadlock", k=5, only=["db.txt"])
    assert hits and all(h["source"] == "db.txt" for h in hits)
    assert kb.search("zzzzqqq", k=2)  # no keyword match still returns something


def test_remove_and_sample():
    kb = make_kb()
    kb.remove("os.txt")
    assert kb.sources() == ["db.txt"]
    assert len(kb.vectors) == len(kb.chunks)
    assert all(c["source"] == "db.txt" for c in kb.sample(5))
    kb.remove("db.txt")
    assert kb.search("anything") == []
    kb.add(chunk_pages("new.txt", [(1, "fresh start after emptying the library")]))
    assert kb.sources() == ["new.txt"]


def test_save_and_load_roundtrip():
    kb = make_kb()
    with tempfile.TemporaryDirectory() as folder:
        kb.save(folder)
        loaded = KnowledgeBase.load(folder, embed_fn=fake_embed)
    assert loaded.chunks == kb.chunks
    assert np.allclose(loaded.vectors, kb.vectors)
    assert loaded.search("deadlock", k=1)[0]["source"] == "os.txt"


def _with_fake_embedders(fastembed=None, sentence_transformers=None):
    """Temporarily install fake embedding libraries (None = 'not installed')."""
    import contextlib
    import sys
    import types

    from rag import store

    @contextlib.contextmanager
    def ctx():
        saved_mods = {n: sys.modules.get(n, "missing") for n in ("fastembed", "sentence_transformers")}
        saved_state = (store._model, store._backend)
        store._model = None
        for name, attrs in (("fastembed", fastembed), ("sentence_transformers", sentence_transformers)):
            if attrs is None:
                sys.modules[name] = None  # makes "import name" raise ImportError
            else:
                module = types.ModuleType(name)
                module.__dict__.update(attrs)
                sys.modules[name] = module
        try:
            yield store
        finally:
            store._model, store._backend = saved_state
            for name, mod in saved_mods.items():
                if mod == "missing":
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = mod

    return ctx()


def test_embed_prefers_fastembed_and_normalises():
    class FakeTextEmbedding:
        def __init__(self, model_name):
            assert model_name == "sentence-transformers/all-MiniLM-L6-v2"

        def embed(self, docs):  # a generator of un-normalised vectors, like the real library
            return (np.full(384, 3.0, dtype="float32") for _ in docs)

    with _with_fake_embedders(fastembed={"TextEmbedding": FakeTextEmbedding}) as store:
        vecs = store.embed_texts(["a", "b"])
        assert store._backend == "fastembed" and vecs.shape == (2, 384)
        assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0)
        assert store.embed_texts([]).shape == (0, 384)


def test_embed_falls_back_to_sentence_transformers():
    class FakeSentenceTransformer:
        def __init__(self, name):
            pass

        def encode(self, texts, show_progress_bar=False):
            return np.ones((len(texts), 384), dtype="float32")

    with _with_fake_embedders(
        fastembed=None, sentence_transformers={"SentenceTransformer": FakeSentenceTransformer}
    ) as store:
        vecs = store.embed_texts(["a", "b", "c"])
        assert store._backend == "sentence-transformers" and vecs.shape == (3, 384)
        assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"\nAll {len(tests)} tests passed.")
