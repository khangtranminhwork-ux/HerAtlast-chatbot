"""Declarative pipeline definitions. Add a pipeline = add one entry.

chunker:    (name, params)              build time
retrievers: {name: params}              more than one -> fused with RRF
rerank:     params or None              query time
"""
EMBED = "BAAI/bge-m3"
RERANK = "BAAI/bge-reranker-v2-m3"

LLM = "Qwen/Qwen2.5-1.5B-Instruct"

FIXED = ("fixed", {"size": 800, "overlap": 150})
SECTION = ("section", {"max_size": 2000, "add_title": True})
STRUCTURED = ("structured", {"max_size": 800, "overlap_units": 1, "heading": True})
BM25 = {"k1": 1.5, "b": 0.75}
DENSE = {"model": EMBED}

PIPELINES = {
    "bm25":              {"chunker": FIXED,   "retrievers": {"bm25": BM25}},
    "bm25_section":      {"chunker": SECTION, "retrievers": {"bm25": BM25}},
    "dense":             {"chunker": FIXED,   "retrievers": {"dense": DENSE}},
    "hybrid_rrf":        {"chunker": FIXED,   "retrievers": {"bm25": BM25, "dense": DENSE}},
    "hybrid_rrf_rerank": {"chunker": FIXED,   "retrievers": {"bm25": BM25, "dense": DENSE},
                          "rerank": {"model": RERANK, "candidates": 30}},

    # paper-based
    "dense_mmr":         {"chunker": FIXED,   "retrievers": {
                             "dense_mmr": {**DENSE, "lam": 0.7, "candidates": 50}}},
    "hyde":              {"chunker": FIXED,   "retrievers": {
                             "hyde": {**DENSE, "llm_model": LLM, "max_tokens": 200}}},
    "raptor":            {"chunker": FIXED,   "retrievers": {
                             "raptor": {**DENSE, "llm_model": LLM, "cluster_size": 8,
                                        "max_levels": 2, "summary_tokens": 250}}},
    "late_chunking":     {"chunker": FIXED,   "retrievers": {"late": {**DENSE, "late": True}}},
    "dense_meanpool":    {"chunker": FIXED,   "retrievers": {"late": {**DENSE, "late": False}}},

    # improvements
    "dense_rerank":      {"chunker": FIXED,      "retrievers": {"dense": DENSE},
                          "rerank": {"model": RERANK, "candidates": 30}},
    "dense_structured":  {"chunker": STRUCTURED, "retrievers": {"dense": DENSE}},
    "dense_structured_rerank": {"chunker": STRUCTURED, "retrievers": {"dense": DENSE},
                          "rerank": {"model": RERANK, "candidates": 30}},
}
