import numpy as np
import pytest

from vector_index import build_inner_product_index


def test_index_preserves_vector_ids_across_batches():
    calls = []

    class Embedder:
        def encode(self, texts, *, batch_size, normalize_embeddings):
            assert normalize_embeddings
            assert len(texts) <= batch_size
            calls.append(len(texts))
            return np.eye(3, dtype=np.float32)[[int(text) for text in texts]]

    index = build_inner_product_index(["0", "1", "2"], Embedder(), batch_size=2)
    _, ids = index.search(np.eye(3, dtype=np.float32), 1)
    assert ids.ravel().tolist() == [0, 1, 2]
    assert calls == [2, 1]


def test_index_rejects_an_empty_corpus():
    with pytest.raises(ValueError, match="without text"):
        build_inner_product_index([], None)
