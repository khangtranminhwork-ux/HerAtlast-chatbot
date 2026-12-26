# OB/GYN RAG retrieval benchmark

Compares retrieval pipelines on Vietnamese obstetrics and gynaecology questions.
Only retrieval is evaluated; no answers are generated.

## Setup
    conda create -n rag_bench python=3.11
    conda activate rag_bench
    pip install -r requirements.txt        # exact pilot versions: requirements-lock.txt
    python -c "import torch; print(torch.cuda.is_available())"   # False: install CUDA torch (pytorch.org)

Data is not in git. Request it from the project team and place it as follows:

    data/raw/corpus/   OB/GYN .txt articles (identical files for everyone: labels use character positions)
    data/raw/qa/       data1_phusantrunguong_qa.csv
    data/eval/         pool.csv and qrels.jsonl, to reuse existing labels

## Pilot check (BM25 only, no model downloads)
    python create_artifacts.py --pipelines bm25
    python test.py --run run_1 --eval data/eval/smoke.jsonl

smoke.jsonl only proves the code runs. It needs the articles it names.

## Flow
```mermaid
flowchart LR
  corpus --> create_artifacts --> artifacts
  csv --> prepare_data --> queries
  artifacts --> label
  queries --> label --> qrels
  artifacts --> test
  qrels --> test --> results --> visualization --> figures
```
`create_artifacts.py`, `label.py` and `test.py` all go through `run.py`.

## Full benchmark
    python prepare_data.py                              # CSV -> queries.jsonl (repairs data1)
    python create_artifacts.py --pipelines bm25 dense   # prints the new run name
    python label.py pool --run run_N --limit 80         # fill blank 'relevant' cells: 1 or 0
    python label.py import
    python test.py --run run_N
    python visualization.py --run run_N --metric recall@5
    python compare.py run_N dense bm25 recall@5

Check the LLM labels by hand: `python spotcheck.py make`, fill `data/eval/check.csv`,
then `python spotcheck.py score`.

Add pipelines to a run: `create_artifacts.py --run run_N --pipelines ...`, then
`label.py pool` again, label the new blanks, `import`, and re-test **all** pipelines.

Parameters: `--set bm25.chunker.size=500` (PIPELINE.STEP.KEY=VALUE, STEP = chunker, rerank or retriever).

## Evaluation
1. **Pooling:** for each question, the top 5 chunks of each pipeline are collected.
2. **Labelling:** each chunk is marked 1 (helps answer the question) or 0. The pilot labels
   came from an LLM (Claude) and have not been checked by a person. The labelling prompt
   is not yet recorded here.
3. **Matching (metrics.py):** a labelled chunk keeps its own label. An unlabelled one counts as
   relevant only if it shares at least half of the shorter text with a relevant chunk.
4. **Recall:** relevant chunks that largely duplicate each other count as one passage.
5. Questions with no relevant chunk in the pool are excluded.

Recall is relative to the pooled passages, not to everything in the corpus.
After changing labels or scoring, run `python label.py import`, then `test.py`, or
`rescore.py --run run_N` to recompute from saved results without loading models.

## Pipelines
| Name | What it does | Source |
|---|---|---|
| bm25 | keyword search, fixed 800-character chunks | Robertson & Zaragoza, 2009 |
| bm25_section | BM25 on article sections with title | baseline |
| dense | bge-m3 embeddings | Chen et al., arXiv 2402.03216 |
| hybrid_rrf | BM25 + dense, reciprocal rank fusion | Cormack et al., SIGIR 2009 |
| hybrid_rrf_rerank | hybrid + bge-reranker-v2-m3 | common two-stage design |
| dense_mmr | dense with diversity re-ordering | Carbonell & Goldstein, SIGIR 1998 |
| hyde | search with an LLM-written hypothetical answer | Gao et al., arXiv 2212.10496 |
| raptor | tree of cluster summaries | Sarthi et al., arXiv 2401.18059 |
| late_chunking | embed the document, then pool per chunk | Guenther et al., arXiv 2409.04701 |
| dense_meanpool | control for late_chunking (same pooling, no document context) | control |

These are adaptations, not replications:
- hyde: one greedy hypothetical answer, not several samples.
- raptor: PCA instead of UMAP, fixed cluster size, summaries expanded to their passages for scoring.
- late_chunking: mean pooling, although bge-m3 is trained for first-token pooling.
  Compare it with dense_meanpool to isolate the effect.
- hyde and raptor use Qwen2.5-1.5B-Instruct; a stronger LLM may change their results.

HyDE runs its LLM on CPU when the GPU has under 6 GB, so it is slow and its latency
is not comparable. Override with the LLM_DEVICE environment variable (cpu or cuda).

## Layout
    pipelines/pipelines.py     pipeline definitions
    pipelines/techniques/      registry.py, data_processing/, retrieval/, common/
    artifacts/<run>/           manifest.json + one folder per unique build step (shared)
    results/<run>/             summary.csv + <pipeline>/{metrics, raw, config, cost}
    run.py                     engine: build(), load(), retrieve()
    create_artifacts.py  prepare_data.py  label.py  spotcheck.py
    test.py  metrics.py  rescore.py  compare.py  visualization.py

## Runtime and complexity
`summary.csv` has latency (mean, p50, p95; one query at a time after a warm-up), time per stage,
build_s, artifact_mb and n_chunks. `cost.json` has per-step costs, hardware and theoretical
complexity (written by hand in common/profiling.py). build_s includes model downloads and loading.
Compare times only from the same idle machine.

## Pilot results (run_4, provisional)
80 questions labelled, 53 answerable (27 had no relevant passage in the pool).
Labels were generated by an LLM and are **not yet spot-checked**. RTX 3050 (4 GB).
Scored with the passage-matching rule described under Evaluation.

| Pipeline | recall@5 | MRR | Mean latency per query |
|---|---|---|---|
| hybrid_rrf_rerank | 0.425 | 0.583 | 606 ms |
| dense | 0.421 | 0.569 | 17 ms |
| hyde | 0.406 | 0.635 | 50 s (LLM on CPU) |
| hybrid_rrf | 0.377 | 0.584 | 27 ms |
| raptor | 0.343 | 0.498 | not listed |
| bm25_section | 0.326 | 0.502 | 4 ms |
| dense_meanpool | 0.313 | 0.557 | not listed |
| bm25 | 0.300 | 0.527 | 6 ms |
| dense_mmr | 0.277 | 0.533 | not listed |
| late_chunking | 0.122 | 0.410 | not listed |

How to read this:
- The top pipelines are very close. Do not rank them without a significance check (`compare.py`).
- No paper-based addition shows a clear gain over `dense` in this setup.
- `late_chunking` is far below its control `dense_meanpool`. The cause is unverified
  (possibly the embedding model's pooling, possibly a bug).
- recall@10 is omitted because only each pipeline's top 5 results were pooled.

## Rules
- Parameters are fixed at build time and recorded in manifest.json.
- Changed corpus or edited technique code => new run (cached artifacts do not notice code changes).
- Check judged@k. If it is below 1.0, label more before comparing.

## Adding things
New retriever: write build/load functions, add to techniques/registry.py and pipelines.py,
and add its complexity to common/profiling.py.
