"""RAPTOR (Sarthi et al., ICLR 2024, arXiv 2401.18059): a tree of cluster summaries.

Differs from the paper: PCA instead of UMAP, a fixed cluster size instead of BIC, and a
retrieved summary is expanded to the passages beneath it so it can be scored like the others.
"""
from ..common import llm
from ..common.io import read_json, write_json
from ..retrieval.retrievers import _encoder, free_encoder

SYSTEM = "Bạn tóm tắt tài liệu y khoa bằng tiếng Việt, giữ tên bệnh, triệu chứng và cách điều trị."

def _embed(model, texts):
    return _encoder(model).encode(texts, normalize_embeddings=True).astype("float32")

def _clusters(vecs, size, seed=0):
    from sklearn.decomposition import PCA
    from sklearn.mixture import GaussianMixture
    n = max(1, round(len(vecs) / size))
    if n == 1:
        return [list(range(len(vecs)))]
    low = PCA(min(10, len(vecs) - 1, vecs.shape[1]), random_state=seed).fit_transform(vecs)
    gm = GaussianMixture(n, covariance_type="diag", random_state=seed).fit(low)
    probs = gm.predict_proba(low)  # soft: a passage may join several clusters
    groups = [[i for i in range(len(vecs)) if probs[i, c] > 0.1] for c in range(n)]
    return [g for g in groups if g]

def raptor_build(chunks, out, model, llm_model, cluster_size=8, max_levels=2,
                 summary_tokens=250, max_chars=8000):
    import numpy as np, torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    nodes = [{"text": c["text"], "leaves": [i]} for i, c in enumerate(chunks)]
    vecs = _embed(model, [n["text"] for n in nodes])
    level = list(range(len(nodes)))
    for depth in range(max_levels):
        if len(level) <= cluster_size:
            break
        groups = _clusters(vecs[level], cluster_size)
        free_encoder()  # the LLM and encoder do not both fit in a small GPU
        new = []
        for k, g in enumerate(groups, 1):
            members = [level[i] for i in g]
            share = max_chars // len(members)
            text = llm.generate(llm_model, device, SYSTEM, "Tóm tắt:\n" + "\n".join(
                nodes[i]["text"][:share] for i in members), summary_tokens)
            new.append({"text": text or nodes[members[0]]["text"][:500], "level": depth + 1,
                        "leaves": sorted({x for i in members for x in nodes[i]["leaves"]})})
            print(f"  RAPTOR level {depth + 1}: summary {k}/{len(groups)}", flush=True)
        llm.free()
        level = list(range(len(nodes), len(nodes) + len(new)))
        nodes += new
        vecs = np.concatenate([vecs, _embed(model, [n["text"] for n in new])])
    np.save(out / "emb.npy", vecs)
    write_json(out / "nodes.json", nodes)

def raptor_load(index, model, llm_model, **_):
    import numpy as np
    encoder = _encoder(model)
    vecs, nodes = np.load(index / "emb.npy"), read_json(index / "nodes.json")
    n_leaves = sum("level" not in n for n in nodes)

    def search(query, top_k):
        sims = vecs @ encoder.encode([query], normalize_embeddings=True)[0].astype("float32")
        ranked = {}
        for i in np.argsort(-sims):  # collapsed tree: all levels compete
            for leaf in sorted(nodes[i]["leaves"], key=lambda j: -sims[j]):
                ranked.setdefault(leaf, float(sims[i]))
            if len(ranked) >= min(top_k, n_leaves):
                break
        return list(ranked.items())[:top_k]
    return search
