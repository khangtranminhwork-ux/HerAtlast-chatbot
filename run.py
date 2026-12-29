"""Engine that links pipelines, techniques and artifacts. Holds no run names or parameters.

build() is used by create_artifacts.py; retrieve() by test.py and, later, a live app.
"""
from pipelines.techniques.common.io import (ARTIFACTS, corpus_fingerprint, digest,
                                            read_json, read_jsonl, write_json,
                                            write_jsonl)
from pipelines.techniques.common.profiling import folder_bytes, hardware, timed
from pipelines.techniques.common import llm
from pipelines.techniques.data_processing import chunkers, late_chunking, structured_chunker
from pipelines.techniques.registry import RETRIEVERS
from pipelines.techniques.retrieval import rankers, retrievers

CHUNKERS = {"fixed": chunkers.fixed, "section": chunkers.section,
            "structured": structured_chunker.structured}

def free_models():
    """Release cached models so one pipeline's do not crowd out the next on a small GPU."""
    import gc, sys
    for cached in (retrievers._encoder, rankers._model, late_chunking._model, llm.load):
        cached.cache_clear()
    gc.collect()
    torch = sys.modules.get("torch")
    if torch and torch.cuda.is_available():
        torch.cuda.empty_cache()

def build(run_name, spec):
    """Build what is missing. Identical steps within a run share one folder."""
    run_dir = ARTIFACTS / run_name
    corpus = corpus_fingerprint()
    name, params = spec["chunker"]
    chunk_key = f"chunks-{name}-{digest(corpus, name, params)}"
    chunk_file = run_dir / chunk_key / "chunks.jsonl"
    if not chunk_file.exists():
        cost = {}
        with timed(cost, "seconds"):
            chunks = CHUNKERS[name](**params)
        if not chunks:
            raise SystemExit("No chunks: put .txt files in data/raw/corpus/")
        write_jsonl(chunk_file, chunks)
        write_json(chunk_file.parent / "cost.json", {
            **cost, "n_chunks": len(chunks), "bytes": chunk_file.stat().st_size,
            "mean_chars": sum(len(c["text"]) for c in chunks) / len(chunks),
            "hardware": hardware()})
    chunks = read_jsonl(chunk_file)

    indexes = {}
    for r, p in spec["retrievers"].items():
        kind, builder, _, build_keys = RETRIEVERS[r]
        build_params = {k: p[k] for k in build_keys if k in p}
        key = f"index-{kind}-{digest(chunk_key, build_params)}"
        out = run_dir / key
        if not (out / "_done").exists():
            out.mkdir(parents=True, exist_ok=True)
            cost = {}
            with timed(cost, "seconds"):  # includes model loading on first use
                builder(chunks, out, **build_params)
            write_json(out / "cost.json", {**cost, "bytes": folder_bytes(out),
                                           "hardware": hardware()})
            (out / "_done").touch()
        indexes[r] = key
    return {"chunks": chunk_key, "indexes": indexes, "corpus": corpus}

def build_costs(run_name, built):
    """Cost of each step as first built, so shared (cached) steps are not reported as free."""
    keys = [built["chunks"], *built["indexes"].values()]
    return {k: read_json(ARTIFACTS / run_name / k / "cost.json") for k in keys}

def load(run_name, spec, built):
    """Load indexes and models once; return search(query, top_k, times=None)."""
    run_dir = ARTIFACTS / run_name
    chunks = read_jsonl(run_dir / built["chunks"] / "chunks.jsonl")
    searchers = {r: RETRIEVERS[r][2](run_dir / built["indexes"][r], **p)
                 for r, p in spec["retrievers"].items()}
    rerank = spec.get("rerank")
    if rerank:
        rankers.load_model(rerank["model"])

    def search(query, top_k, times=None):
        times = {} if times is None else times
        depth = rerank["candidates"] if rerank else top_k
        rankings = []
        for r, searcher in searchers.items():
            with timed(times, r):
                rankings.append(searcher(query, max(depth, 50)))
        if len(rankings) == 1:
            ranked = rankings[0][:depth]
        else:
            with timed(times, "rrf"):
                ranked = rankers.rrf(rankings, depth)
        if rerank:
            with timed(times, "cross_encoder"):
                ranked = rankers.cross_encoder(query, ranked, chunks, top_k, rerank["model"])
        return [{**chunks[i], "score": s} for i, s in ranked[:top_k]]
    return search

def retrieve(run_name, spec, built, queries, top_k):
    """Return, for every query, a ranked list of chunks with scores."""
    search = load(run_name, spec, built)
    return [search(q, top_k) for q in queries]
