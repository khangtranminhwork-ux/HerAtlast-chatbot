"""Timing, size and theoretical complexity records."""
import platform, time
from contextlib import contextmanager

# N chunks, L tokens per chunk, q query terms, d vector size, C rerank candidates,
# T total corpus characters. Describes THIS code, not the best possible algorithm.
# Add an entry for every new technique.
COMPLEXITY = {
    "fixed":         {"build": "O(T)"},
    "section":       {"build": "O(T)"},
    "structured":    {"build": "O(T)"},
    "bm25":          {"build": "O(N*L)", "query": "O(N*q + N log N)", "space": "O(N*L)"},
    "dense":         {"build": "N encoder passes", "query": "1 encoder pass + O(N*d + N log N)",
                      "space": "O(N*d)"},
    "dense_mmr":     {"build": "as dense", "query": "1 encoder pass + O(N*d + N log N + k^2*C*d)",
                      "space": "O(N*d)"},
    "hyde":          {"build": "as dense", "query": "1 LLM generation + 1 encoder pass + O(N*d)",
                      "space": "O(N*d)"},
    "late":          {"build": "1 encoder pass per document window", "query": "as dense",
                      "space": "O(N*d)"},
    "raptor":        {"build": "about N/(s-1) LLM summaries (cluster size s) + GMM clustering",
                      "query": "1 encoder pass + O(M*d + M log M), M = passages + summaries",
                      "space": "O(M*d)"},
    "rrf":           {"query": "O(C log C)"},
    "cross_encoder": {"query": "C cross-encoder passes"},
}

@contextmanager
def timed(record, key):
    start = time.perf_counter()
    yield
    record[key] = record.get(key, 0.0) + time.perf_counter() - start

def folder_bytes(path):
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())

def hardware():
    info = {"platform": platform.platform(), "python": platform.python_version(),
            "processor": platform.processor() or platform.machine(), "gpu": None}
    try:
        import torch
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info
