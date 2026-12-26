"""HyDE (Gao et al., ACL 2023, arXiv 2212.10496). Uses the dense index.

Differs from the paper: one greedy hypothetical answer instead of several samples.
"""
from ..common import llm
from .retrievers import _encoder

SYSTEM = "Bạn là bác sĩ sản phụ khoa. Trả lời bằng tiếng Việt, ngắn gọn."
PROMPT = "Viết một đoạn tài liệu y khoa trả lời câu hỏi sau:\n{q}"

def hyde_load(index, model, llm_model, max_tokens=200):
    import numpy as np
    encoder, vecs = _encoder(model), np.load(index / "emb.npy").astype("float32")
    device = llm.default_device()
    llm.load(llm_model, device)

    def search(query, top_k):
        fake = llm.generate(llm_model, device, SYSTEM, PROMPT.format(q=query), max_tokens)
        v = encoder.encode([query, fake], normalize_embeddings=True).astype("float32").mean(0)
        sims = vecs @ (v / np.linalg.norm(v))
        return [(int(i), float(sims[i])) for i in np.argsort(-sims)[:top_k]]
    return search
