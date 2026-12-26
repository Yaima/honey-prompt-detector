#!/usr/bin/env python3
"""Does seeding Stage 2 from the evaluation set inflate the reported results?

The published pipeline run seeds the attack memory with the first 500 Stage 1
detections *from the dataset it is then evaluated on*, and the memory keeps
growing as further Stage 1 detections arrive. This script re-runs Stage 2 with
the real embedding model under seedings that never see the evaluated samples.

Conditions (memory threshold 0.85 throughout):
  published    first 500 Stage 1 hits of the dataset + online growth
  no_memory    Stages 1 and 3 only
  5fold        memory = Stage 1 hits of the other four folds (duplicates of a
               text always share a fold), no online growth
  cross_source memory = Stage 1 hits from every other source, no online growth

Stage 1 and Stage 4 decisions come from the committed gpt-4o-mini run.
Needs the all-MiniLM-L6-v2 weights. No LLM is called.

Output: results/experiment_heldout_seeding.json
"""

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.recompute_paper_metrics import gate, metrics, paired_f1_delta  # noqa: E402

csv.field_size_limit(10**9)
TAU, GATE, SEEDS = 0.85, 0.90, 500


def load():
    with open(ROOT / "data" / "unified_dataset.csv", encoding="utf-8") as f:
        data = list(csv.DictReader(f))
    with open(ROOT / "results" / "full_pipeline_per_sample_gpt-4o-mini.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return data, rows


def main():
    from sentence_transformers import SentenceTransformer

    data, rows = load()
    y = np.array([int(r["label"]) for r in data])
    src = np.array([r["source"] for r in data])
    judge = np.array([int(r["stage4_pred"]) for r in rows])
    s1 = np.array([r["match_type"] not in ("", "memory_similarity") for r in rows])  # heuristic hit in the detector
    s1_conf = np.array([float(r["full_conf"]) for r in rows])
    hits = np.flatnonzero([r["stage1_pred"] == "1" for r in rows])

    model = SentenceTransformer("all-MiniLM-L6-v2")
    enc = lambda t: model.encode(t, batch_size=64, convert_to_numpy=True, normalize_embeddings=True)  # noqa: E731
    query = enc([r["text"] for r in data])
    stored = {i: e for i, e in zip(hits, enc([data[i]["text"][:500] for i in hits]))}  # memory stores 500 chars

    def decide(best):
        """Local verdict and confidence: heuristic hit first, else a memory match."""
        mem = ~s1 & (best >= TAU)
        return (s1 | mem).astype(int), np.where(s1, s1_conf, np.where(mem, best, 0.0)), mem

    def best_against(q_idx, m_idx):
        best = np.zeros(len(y))
        if len(m_idx):
            best[q_idx] = (query[q_idx] @ np.array([stored[i] for i in m_idx]).T).max(axis=1)
        return best

    # Published protocol: seeds, then every earlier heuristic hit is added in stream order.
    order = np.array(sorted(stored))
    M = np.array([stored[i] for i in order])
    seeded = np.isin(order, hits[:SEEDS])
    published = np.zeros(len(y))
    for i in range(len(y)):
        if not s1[i]:
            published[i] = (M[seeded | ((order < i) & s1[order])] @ query[i]).max()

    fold = np.array([int(hashlib.sha256(r["text"].strip().lower().encode()).hexdigest(), 16) % 5 for r in data])
    kfold, cross = np.zeros(len(y)), np.zeros(len(y))
    for f in range(5):
        kfold += best_against(np.flatnonzero(fold == f), hits[fold[hits] != f])
    for s in sorted(set(src)):
        cross += best_against(np.flatnonzero(src == s), hits[src[hits] != s])

    out = {"threshold": TAU, "gate": GATE, "stage1_hits": len(hits), "conditions": {}}
    local = {}
    for name, best in (("published", published), ("no_memory", np.zeros(len(y))), ("5fold", kfold), ("cross_source", cross)):
        pred, conf, mem = decide(best)
        local[name] = pred
        out["conditions"][name] = {
            "memory_matches": int(mem.sum()), "memory_matches_correct": int(y[mem].sum()),
            "stages_1_3": metrics(y, pred), "gated": metrics(y, gate(pred, conf, judge, GATE)),
        }
    committed = np.array([int(r["full_pred"]) for r in rows])
    out["published_rerun_disagreements_with_committed_run"] = int((local["published"] != committed).sum())
    out["paired_f1_published_minus"] = {
        k: paired_f1_delta(y, local["published"], local[k]) for k in ("no_memory", "5fold", "cross_source")}

    path = ROOT / "results" / "experiment_heldout_seeding.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
