"""Maximal Marginal Relevance (Carbonell & Goldstein, SIGIR 1998). Uses the dense index."""
from .retrievers import _encoder

def dense_mmr_load(index, model, lam=0.7, candidates=50):
    import numpy as np
    encoder, vecs = _encoder(model), np.load(index / "emb.npy").astype("float32")

    def search(query, top_k):
        q = encoder.encode([query], normalize_embeddings=True)[0].astype("float32")
        rel = vecs @ q
        pool = [int(i) for i in np.argsort(-rel)[:candidates]]
        picked = []
        while pool and len(picked) < top_k:
            best = max(pool, key=lambda i: lam * rel[i] - (1 - lam) * (
                max(float(vecs[i] @ vecs[j]) for j, _ in picked) if picked else 0.0))
            pool.remove(best)
            picked.append((best, float(rel[best])))
        return picked
    return search
