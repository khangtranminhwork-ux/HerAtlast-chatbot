from functools import lru_cache

def rrf(result_lists, top_k, k=60):
    """Reciprocal rank fusion of several [(chunk_index, score)] rankings."""
    scores = {}
    for ranking in result_lists:
        for rank, (i, _) in enumerate(ranking, 1):
            scores[i] = scores.get(i, 0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])[:top_k]

@lru_cache(maxsize=1)
def _model(name):
    import torch
    from sentence_transformers import CrossEncoder
    model = CrossEncoder(name)
    if torch.cuda.is_available():
        model.model.half()
    return model

def load_model(name):
    _model(name)

def cross_encoder(query, ranking, chunks, top_k, model):
    if not ranking:
        return []
    scores = _model(model).predict([(query, chunks[i]["text"]) for i, _ in ranking], batch_size=8)
    return sorted(((i, float(s)) for (i, _), s in zip(ranking, scores)), key=lambda x: -x[1])[:top_k]
