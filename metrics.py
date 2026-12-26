"""Passage-level metrics, comparable across chunk sizes.

- A retrieved chunk that was labelled itself keeps its own label (1 or 0).
- An unlabelled chunk counts as relevant only if it shares at least half of the shorter
  of the two texts with a chunk labelled relevant.
- Relevant chunks that largely duplicate each other count as one passage for recall.
"""
import math

MIN_OVERLAP = 0.5

def matches(a, b):
    if a["doc"] != b["doc"]:
        return False
    shared = min(a["end"], b["end"]) - max(a["start"], b["start"])
    return shared >= MIN_OVERLAP * min(a["end"] - a["start"], b["end"] - b["start"])

def key(span):
    return span["doc"], span["start"], span["end"]

def passages(relevant):
    """Shortest first, so one long chunk does not swallow two separate short passages."""
    kept = []
    for s in sorted(relevant, key=lambda s: (s["end"] - s["start"], key(s))):
        if not any(matches(s, k) for k in kept):
            kept.append(s)
    return kept

def score_query(ranked, relevant, irrelevant, ks):
    gold = passages(relevant)
    yes, no = {key(s) for s in relevant}, {key(s) for s in irrelevant}
    out, found, gains = {}, set(), []
    for chunk in ranked:
        hit = key(chunk) in yes or (key(chunk) not in no
                                    and any(matches(chunk, s) for s in relevant))
        new = {i for i, g in enumerate(gold) if matches(chunk, g)} - found if hit else set()
        found |= new
        gains.append((1 if new else 0, len(found), hit))
    first = next((r for r, (_, _, hit) in enumerate(gains, 1) if hit), None)
    out["mrr"] = 1 / first if first else 0.0
    for k in ks:
        top = gains[:k]
        out[f"hit@{k}"] = float(any(hit for _, _, hit in top))
        out[f"recall@{k}"] = (top[-1][1] if top else 0) / len(gold)
        dcg = sum(g / math.log2(r + 1) for r, (g, _, _) in enumerate(top, 1))
        ideal = sum(1 / math.log2(r + 1) for r in range(1, min(k, len(gold)) + 1))
        out[f"ndcg@{k}"] = dcg / ideal
        # Share of results labelled themselves. Low = treat the score at this k with caution.
        out[f"judged@{k}"] = sum(key(c) in yes or key(c) in no for c in ranked[:k]) / k
        out[f"chars@{k}"] = sum(c["end"] - c["start"] for c in ranked[:k])
    return out
