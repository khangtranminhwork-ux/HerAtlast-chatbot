"""Late chunking (Guenther et al., 2024, arXiv 2409.04701).

Encode the whole document, then mean-pool the token vectors of each chunk.
late=False encodes each chunk alone with the same pooling: the control for this method.
Note: bge-m3 is trained for first-token pooling, so mean pooling is a departure for it.
"""
from functools import lru_cache
from .chunkers import _docs

@lru_cache(maxsize=1)
def _model(name):
    import torch
    from transformers import AutoModel, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(name).to(device).eval()
    if device == "cuda":
        model.half()
    return AutoTokenizer.from_pretrained(name), model

def _tokens(name, text, max_tokens):
    """Token vectors and character offsets; long texts are read in consecutive windows."""
    import torch
    tok, model = _model(name)
    enc = tok(text, truncation=True, max_length=max_tokens, return_overflowing_tokens=True,
              return_offsets_mapping=True, padding=False)
    vecs, offsets = [], []
    for ids, off in zip(enc["input_ids"], enc["offset_mapping"]):
        with torch.no_grad():
            hidden = model(input_ids=torch.tensor([ids]).to(model.device)).last_hidden_state[0]
        keep = [i for i, (a, b) in enumerate(off) if b > a]
        vecs.append(hidden[keep].float().cpu().numpy())
        offsets += [off[i] for i in keep]
    import numpy as np
    return np.concatenate(vecs), offsets

def _unit(v):
    import numpy as np
    return v / (np.linalg.norm(v) or 1.0)

def late_build(chunks, out, model, late=True, max_tokens=8192):
    import numpy as np
    result, cache = [None] * len(chunks), {}
    docs = dict(_docs())
    for n, c in enumerate(chunks):
        if late:
            if c["doc"] not in cache:
                cache[c["doc"]] = _tokens(model, docs[c["doc"]], max_tokens)
            vecs, offsets = cache[c["doc"]]
            rows = [i for i, (a, b) in enumerate(offsets) if a < c["end"] and b > c["start"]]
            result[n] = _unit(vecs[rows].mean(0))
        else:
            result[n] = _unit(_tokens(model, c["text"], max_tokens)[0].mean(0))
    np.save(out / "emb.npy", np.stack(result))

def late_load(index, model, late=True, max_tokens=8192):
    import numpy as np
    vecs = np.load(index / "emb.npy")
    _model(model)

    def search(query, top_k):
        sims = vecs @ _unit(_tokens(model, query, max_tokens)[0].mean(0))
        return [(int(i), float(sims[i])) for i in np.argsort(-sims)[:top_k]]
    return search
