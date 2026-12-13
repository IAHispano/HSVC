"""Sparse FAISS search results must not corrupt nearby speech frames."""

from types import SimpleNamespace

import numpy as np

from hsvc.vc.pipeline import HSVCPipeline


def test_empty_index_keeps_content_without_searching():
    pipe = HSVCPipeline.__new__(HSVCPipeline)
    pipe.faiss_index = SimpleNamespace(ntotal=0)
    pipe.faiss_feats = np.empty((0, 2), dtype=np.float32)
    query = np.array([[0.5, 0.1]], dtype=np.float32)
    assert pipe._apply_index_retrieval(query, 1.0) is query


def test_sparse_index_keeps_content_only_for_empty_rows():
    def search(x, k):
        assert k == 3 and x.dtype == np.float32
        # The second IVF cell is empty. The others have two and one hits.
        ids = np.array([[0, 1, -1], [-1, -1, -1], [2, -1, -1]])
        pad = np.finfo(np.float32).max
        distances = np.array([[1, 4, pad], [pad, pad, pad], [0, pad, pad]], dtype=np.float32)
        return distances, ids

    pipe = HSVCPipeline.__new__(HSVCPipeline)
    pipe.faiss_index = SimpleNamespace(ntotal=3, search=search)
    pipe.faiss_feats = np.array([[0, 0], [3, 0], [20, 20]], dtype=np.float32)
    query = np.array([[1, 0], [9, 10], [20, 20]], dtype=np.float32)
    expected = np.array([[3 / 17, 0], [9, 10], [20, 20]], dtype=np.float32)
    with np.errstate(divide="raise", invalid="raise"):
        for rate in (1.0, 0.75):
            result = pipe._apply_index_retrieval(query, rate)
            np.testing.assert_array_equal(result[1], query[1])
            np.testing.assert_allclose(result, rate * expected + (1 - rate) * query)
