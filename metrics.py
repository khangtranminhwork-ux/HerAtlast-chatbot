"""Span-based metrics, comparable across chunk sizes.

A retrieved chunk is a hit if it overlaps a gold span that has not been found yet.
"""
import math

def overlaps(chunk, span):
    return (chunk["doc"] == span["doc"] and chunk["start"] < span["end"]
            and span["start"] < chunk["end"])

def score_query(ranked, gold, judged, ks):
    out, found, gains = {}, set(), []
    for chunk in ranked:
        new = {i for i, g in enumerate(gold) if overlaps(chunk, g)} - found
        found |= new
        gains.append((1 if new else 0, len(found)))
    first = next((r for r, (g, _) in enumerate(gains, 1) if g), None)
    out["mrr"] = 1 / first if first else 0.0
    for k in ks:
        top = gains[:k]
        out[f"hit@{k}"] = float(any(g for g, _ in top))
        out[f"recall@{k}"] = (top[-1][1] if top else 0) / len(gold)
        dcg = sum(g / math.log2(r + 1) for r, (g, _) in enumerate(top, 1))
        ideal = sum(1 / math.log2(r + 1) for r in range(1, min(k, len(gold)) + 1))
        out[f"ndcg@{k}"] = dcg / ideal
        # Share of results anyone has labelled. Low = the scores are unfair to this pipeline.
        out[f"judged@{k}"] = sum(any(overlaps(c, s) for s in judged) for c in ranked[:k]) / k
        out[f"chars@{k}"] = sum(c["end"] - c["start"] for c in ranked[:k])
    return out
