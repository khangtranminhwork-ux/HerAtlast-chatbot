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

Add pipelines to a run: `create_artifacts.py --run run_N --pipelines ...`, then
`label.py pool` again, label the new blanks, `import`, and re-test **all** pipelines.

Parameters: `--set bm25.chunker.size=500` (PIPELINE.STEP.KEY=VALUE, STEP = chunker, rerank or retriever).

## Evaluation
1. **Pooling:** for each question, the top 5 chunks of each pipeline are collected.
2. **Labelling:** `judge.py` sends passages to Gemini (gemini-3.5-flash-lite) with one fixed
   prompt (see `PROMPT` in the file). 1 = helps answer the question, even partly; 0 = does not.
   Passages are read from the articles without chunker prefixes.
3. **Matching (metrics.py):** a labelled chunk keeps its own label. An unlabelled one counts as
   relevant only if it shares at least half of the shorter text with a relevant chunk.
4. **Recall:** relevant chunks that largely duplicate each other count as one passage.
5. Questions with no relevant chunk in the pool are excluded.

Recall is relative to the pooled passages, not to everything in the corpus.

    $env:GEMINI_API_KEY = "..."                  # never commit the key
    python judge.py --dry-run
    python judge.py --confirm-data-sharing      # sends patient questions to Google: get approval
    python label.py import

`spotcheck.py` compares the labels with your own; `diagnose.py` checks whether a gap between two
pipelines comes from inconsistent labels.

## Tuning and test questions
- Questions 1-150 are the **tuning set** (`qrels_tune.jsonl`, the default for test.py).
- Questions 151 onwards are the **final test set**. Do not label or look at them until the
  pipelines are fixed. Then:

      python label.py pool --run run_N --start 150 --limit 241
      python label.py import
      python test.py --run run_N --eval data/eval/qrels_test.jsonl    # -> results/run_N_test/

## Parameter sweeps
`sweep.py` builds one pipeline per value of a single parameter, named like
`dense_rerank__rerank-candidates-15`, and leaves the base pipeline untouched.

    python sweep.py build --run run_5 --base dense_rerank --param rerank.candidates --values 15 30 60
    python label.py pool --run run_5 --limit 150 --pipelines <names printed by build>
    python judge.py --confirm-data-sharing
    python label.py import
    python sweep.py score --run run_5 --base dense_rerank --param rerank.candidates --values 15 30 60

`score` prints quality against latency and saves `results/<run>/sweep_*.csv`.

| Sweep | --base and --param | Cost |
|---|---|---|
| reranker candidates | dense_rerank, rerank.candidates | reuses the index |
| BM25 | bm25, bm25.k1 or bm25.b | reuses the index |
| chunk size | dense, chunker.size | new index, many passages to judge |
| embedding model | dense, dense.model | new index |

Sweep on the tuning set only. The best of many values looks better than it is, so confirm the
final choice once on the test set. Only the swept family is re-tested by `score`; run
`test.py --run run_N` before comparing with other pipelines.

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
| dense_rerank | dense + reranker | improvement |
| dense_structured | dense on section-aware 800-character chunks with headings | improvement |
| dense_structured_rerank | the two combined | improvement |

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
    judge.py  diagnose.py  sweep.py
    test.py  metrics.py  rescore.py  compare.py  visualization.py

## Runtime and complexity
`summary.csv` has latency (mean, p50, p95; one query at a time after a warm-up), time per stage,
build_s, artifact_mb and n_chunks. `cost.json` has per-step costs, hardware and theoretical
complexity (written by hand in common/profiling.py). build_s includes model downloads and loading.
Compare times only from the same idle machine.

## Preliminary results (run_5, tuning set)
82 answerable questions out of 150. Manual check of 100 LLM labels by one person: 87 agreed
(47/50 negatives, 40/50 positives). RTX 3050 (4 GB).

| Pipeline | recall@5 | hit@5 | MRR | Latency |
|---|---|---|---|---|
| dense_rerank | 0.41 | 0.66 | 0.48 | 660 ms |
| hybrid_rrf_rerank | 0.40 | 0.65 | 0.47 | 626 ms |
| dense_structured_rerank | 0.35 | 0.68 | 0.49 | 626 ms |
| hybrid_rrf | 0.33 | 0.57 | 0.40 | 25 ms |
| dense | 0.29 | 0.55 | 0.45 | 19 ms |
| raptor | 0.28 | 0.50 | 0.42 | 17 ms |
| dense_structured | 0.27 | 0.54 | 0.40 | 19 ms |
| dense_meanpool | 0.26 | 0.48 | 0.34 | 18 ms |
| bm25 | 0.25 | 0.51 | 0.37 | 6 ms |
| bm25_section | 0.25 | 0.51 | 0.39 | 5 ms |
| dense_mmr | 0.21 | 0.52 | 0.44 | 46 ms |
| late_chunking | 0.09 | 0.37 | 0.24 | 19 ms |

- `dense_rerank` beats `dense` on recall@5 (+0.12, 95% interval +0.04 to +0.20).
- `dense_rerank` and `hybrid_rrf_rerank` cannot be told apart.
- `late_chunking` is unverified: it may reflect the embedding model's pooling or a bug.
- These are tuning-set results with off-the-shelf models. The test set has not been used.

## Rules
- Parameters are fixed at build time and recorded in manifest.json.
- Changed corpus or edited technique code => new run (cached artifacts do not notice code changes).
- Check judged@k. If it is below 1.0, label more before comparing.

## Adding things
New retriever: write build/load functions, add to techniques/registry.py and pipelines.py,
and add its complexity to common/profiling.py.
