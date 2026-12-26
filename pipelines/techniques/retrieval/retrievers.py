"""X_build writes an index to a folder; X_load returns search(query, top_k) -> [(chunk_index, score)]."""
import json, math, re
from collections import Counter
from functools import lru_cache
from ..common.io import nfc, read_json, write_json

def tokenize(text):
    """Vietnamese syllables plus adjacent pairs (many words are two syllables)."""
    s = re.findall(r"\w+", nfc(text).lower())
    return s + [f"{a}_{b}" for a, b in zip(s, s[1:])]

def bm25_build(chunks, out):
    write_json(out / "tf.json", [Counter(tokenize(c["text"])) for c in chunks])

def bm25_load(index, k1=1.5, b=0.75):
    tfs = read_json(index / "tf.json")
    lens = [sum(t.values()) for t in tfs]
    avg = sum(lens) / len(lens)
    df = Counter(w for t in tfs for w in t)
    idf = {w: math.log(1 + (len(tfs) - n + .5) / (n + .5)) for w, n in df.items()}

    def search(query, top_k):
        words = set(tokenize(query))
        scores = [sum(idf[w] * t[w] * (k1 + 1) / (t[w] + k1 * (1 - b + b * n / avg))
                      for w in words if w in t) for t, n in zip(tfs, lens)]
        best = sorted(range(len(tfs)), key=lambda i: -scores[i])[:top_k]
        return [(i, scores[i]) for i in best if scores[i] > 0]
    return search

@lru_cache(maxsize=2)
def _encoder(model):
    import torch
    from sentence_transformers import SentenceTransformer
    encoder = SentenceTransformer(model)
    if torch.cuda.is_available():
        encoder.half()  # fits 4 GB GPUs
    return encoder

def free_encoder():
    import gc, torch
    _encoder.cache_clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def dense_build(chunks, out, model):
    import numpy as np
    vecs = _encoder(model).encode([c["text"] for c in chunks], normalize_embeddings=True)
    np.save(out / "emb.npy", vecs)

def dense_load(index, model):
    import numpy as np
    encoder, vecs = _encoder(model), np.load(index / "emb.npy")

    def search(query, top_k):
        sims = vecs @ encoder.encode([query], normalize_embeddings=True)[0]
        return [(int(i), float(sims[i])) for i in np.argsort(-sims)[:top_k]]
    return search
