"""Maps a retriever name in pipelines.py to its code."""
from .data_processing import late_chunking, raptor
from .retrieval import hyde, mmr, retrievers

# name: (index type, build function, load function, parameters that change the index)
# Retrievers with the same index type share one index.
RETRIEVERS = {
    "bm25":      ("bm25", retrievers.bm25_build, retrievers.bm25_load, ()),
    "dense":     ("dense", retrievers.dense_build, retrievers.dense_load, ("model",)),
    "dense_mmr": ("dense", retrievers.dense_build, mmr.dense_mmr_load, ("model",)),
    "hyde":      ("dense", retrievers.dense_build, hyde.hyde_load, ("model",)),
    "late":      ("late", late_chunking.late_build, late_chunking.late_load,
                  ("model", "late")),
    "raptor":    ("raptor", raptor.raptor_build, raptor.raptor_load,
                  ("model", "llm_model", "cluster_size", "max_levels", "summary_tokens")),
}
