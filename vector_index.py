import faiss
import numpy as np


def build_inner_product_index(texts, embedder, batch_size: int = 16):
    """Build a normalized FlatIP index without retaining a full embedding matrix."""
    if not texts:
        raise ValueError("Cannot build a vector index without text.")

    index = None
    for start in range(0, len(texts), batch_size):
        embeddings = embedder.encode(
            texts[start:start + batch_size],
            batch_size=batch_size,
            normalize_embeddings=True,
        )
        vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
        if index is None:
            index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)

    return index
