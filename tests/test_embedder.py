import numpy as np
import pytest

from contextslim.embedder import Embedder


def test_embed_returns_unit_vector():
    e = Embedder()
    v = e.embed("hello world")
    assert abs(np.linalg.norm(v) - 1.0) < 1e-5


def test_embed_empty_string_returns_zero_vector():
    e = Embedder()
    v = e.embed("")
    assert np.all(v == 0.0)


def test_embed_correct_dimension():
    e = Embedder(dim=512)
    v = e.embed("test text")
    assert v.shape == (512,)
    assert v.dtype == np.float32


def test_similarity_identical_texts():
    e = Embedder()
    v = e.embed("fix the authentication bug in user login")
    assert e.similarity(v, v) == pytest.approx(1.0, abs=1e-5)


def test_similarity_similar_texts_high():
    e = Embedder()
    a = e.embed("How do I fix the AC-2 account management control?")
    b = e.embed("What is the solution for AC-2 account management compliance?")
    assert e.similarity(a, b) > 0.3


def test_similarity_unrelated_texts_low():
    e = Embedder()
    a = e.embed("orbital mechanics sgp4 satellite conjunction analysis")
    b = e.embed("chocolate cake baking recipe ingredients flour sugar")
    assert e.similarity(a, b) < 0.5


def test_similarity_is_symmetric():
    e = Embedder()
    a = e.embed("NIST 800-53 control baseline")
    b = e.embed("DoD information system categorization FIPS")
    assert abs(e.similarity(a, b) - e.similarity(b, a)) < 1e-6


def test_embed_different_texts_differ():
    e = Embedder()
    a = e.embed("rapidfuzz entity matching OFAC screening")
    b = e.embed("scRNA-seq UMAP clustering Leiden resolution")
    assert not np.allclose(a, b)
