"""Stage 1: coarse dense recall via FashionCLIP + FAISS.
Casts a wide net (top ~150) -- precision is handled by subsequent stages, not this stage's."""
import faiss

from indexer.build_embeddings import embed_text


def dense_recall(query: str, index: faiss.Index, top_k: int = 150):
    """Returns [(image_id, similarity_score), ...] sorted by similarity descending."""
    query_emb = embed_text(query).astype("float32").reshape(1, -1)
    scores, ids = index.search(query_emb, top_k)
    return list(zip(ids[0].tolist(), scores[0].tolist()))
