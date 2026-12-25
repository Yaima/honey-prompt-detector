#!/usr/bin/env python3
"""Recompute the paper's headline metrics from the committed per-sample files.

Nothing here calls a model or simulates a prediction. Inputs:
  data/unified_dataset.csv, results/full_pipeline_per_sample_<judge>.csv,
  results/sentinel_per_sample.csv, results/baseline_*_per_sample.csv,
  results/tuner_history.json, results/experiment_stage3_*.json
Stage 1 and the keyword baseline are deterministic and are re-executed.

Output: results/verified_metrics.json

Usage: python scripts/recompute_paper_metrics.py
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results"

from src.honey_prompt_detector.baselines.keyword_baseline import KeywordBaseline  # noqa: E402
from src.honey_prompt_detector.core.heuristic_rules import HeuristicRulesEngine  # noqa: E402

csv.field_size_limit(10**9)
JUDGES = ["gpt-4o-mini", "llama3_2_3b", "phi4-mini", "qwen2_5_3b"]
N_BOOT = 1000
GATE = 0.90


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def attack_score(pred, conf):
    """Map (verdict, confidence in that verdict) to an attack score in [0, 1].

    A judge that is 100% sure a prompt is benign must score 0, not 1. Ranking by
    the raw confidence is what produced the earlier, meaningless AUCs of 0.25-0.52.
    """
    return np.where(pred == 1, (1 + conf) / 2, (1 - conf) / 2)


def prf(tp, fp, fn):
    p = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=(tp + fp) > 0)
    r = np.divide(tp, tp + fn, out=np.zeros_like(tp, dtype=float), where=(tp + fn) > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    return p, r, f


def counts_boot(y, pred):
    """Bootstrap (TP, FP, FN, TN); resampling rows is multinomial over the four cells."""
    cells = np.array([(y & pred).sum(), ((1 - y) & pred).sum(), (y & (1 - pred)).sum(), ((1 - y) & (1 - pred)).sum()])
    draws = np.random.default_rng(42).multinomial(len(y), cells / len(y), size=N_BOOT).astype(float)
    return cells, draws


def metrics(y, pred, score=None):
    cells, d = counts_boot(y, pred)
    tp, fp, fn, tn = (int(c) for c in cells)
    p, r, f = prf(*(np.array([float(v)]) for v in (tp, fp, fn)))
    bp, br, bf = prf(d[:, 0], d[:, 1], d[:, 2])
    ci = lambda v: [round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])]  # noqa: E731
    out = {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": round(float(p[0]), 4), "precision_ci": ci(bp),
        "recall": round(float(r[0]), 4), "recall_ci": ci(br),
        "f1": round(float(f[0]), 4), "f1_ci": ci(bf),
        "accuracy": round((tp + tn) / len(y), 4),
        "fpr": round(fp / (fp + tn), 4) if fp + tn else None,
    }
    if score is not None and 0 < y.sum() < len(y):
        out["auc_roc"] = round(float(roc_auc_score(y, score)), 4)
        fpr, tpr, _ = roc_curve(y, score, drop_intermediate=False)
        for name, limit in (("tpr_at_1pct_fpr", 0.01), ("tpr_at_0.1pct_fpr", 0.001)):
            out[name] = round(float(tpr[fpr <= limit].max()), 4)  # achievable thresholds only, no interpolation
        out["average_precision"] = round(float(average_precision_score(y, score)), 4)
    return out


def paired_f1_delta(y, a, b):
    """F1(a) - F1(b) with a paired bootstrap CI (joint cells keep the pairing)."""
    code = y * 4 + a * 2 + b
    cells = np.bincount(code, minlength=8)
    d = np.random.default_rng(42).multinomial(len(y), cells / len(y), size=N_BOOT).astype(float)

    def f1s(c, bit):
        hit = [k for k in range(8) if (k >> bit) & 1]
        tp = sum(c[:, k] for k in hit if k >= 4)
        fp = sum(c[:, k] for k in hit if k < 4)
        fn = sum(c[:, k] for k in range(4, 8) if k not in hit)
        return prf(tp, fp, fn)[2]

    point = f1s(cells[None, :].astype(float), 1) - f1s(cells[None, :].astype(float), 0)
    lo, hi = np.percentile(f1s(d, 1) - f1s(d, 0), [2.5, 97.5])
    return {"delta_f1": round(float(point[0]), 4), "ci": [round(float(lo), 4), round(float(hi), 4)]}


def gate(local, local_conf, judge, c):
    return np.where((local == 1) & (local_conf >= c), 1, judge)


def upper95(n):
    """Exact one-sided 95% upper bound on a rate after observing 0 events in n trials."""
    return 1 - 0.05 ** (1 / n)


def main():
    data = read_csv(ROOT / "data" / "unified_dataset.csv")
    y = np.array([int(r["label"]) for r in data])
    src = np.array([r["source"] for r in data])
    out = {"n": len(y), "malicious": int(y.sum()), "benign": int((1 - y).sum()), "bootstrap_iterations": N_BOOT}

    # Dataset audit: exact duplicates after trimming and lower-casing.
    groups = {}
    for r in data:
        groups.setdefault(r["text"].strip().lower(), set()).add(r["label"])
    out["dataset_audit"] = {
        "unique_texts": len(groups),
        "duplicate_rows": len(data) - len(groups),
        "texts_with_conflicting_labels": sum(len(v) > 1 for v in groups.values()),
    }

    # Deterministic detectors, re-executed.
    engine, kw = HeuristicRulesEngine(), KeywordBaseline()
    s1 = np.zeros(len(y))
    for i, r in enumerate(data):
        m = engine.scan_quick(r["text"])
        if not m:
            found = engine.scan(r["text"])
            m = found[0] if found else None
        s1[i] = m.confidence if m else 0.0
    kw_conf = np.array([kw.detect(r["text"])["confidence"] for r in data])
    out["keyword_baseline_t0.5"] = metrics(y, (kw_conf >= 0.5).astype(int), kw_conf)
    out["stage1_rerun"] = metrics(y, (s1 > 0).astype(int), s1)

    # Pipeline and judges.
    out["judges"] = {}
    for j in JUDGES:
        rows = read_csv(RESULTS / f"full_pipeline_per_sample_{j}.csv")
        assert [int(r["label"]) for r in rows] == y.tolist(), j
        local = np.array([int(r["full_pred"]) for r in rows])
        lconf = np.array([float(r["full_conf"]) for r in rows])
        pred = np.array([int(r["stage4_pred"]) for r in rows])
        conf = np.array([float(r["stage4_conf"] or 0) for r in rows])
        lat = np.array([float(r["stage4_latency_ms"] or 0) for r in rows])
        gated = gate(local, lconf, pred, GATE)
        assert gated.tolist() == [int(r["final_pred"]) for r in rows], j
        ov = (local == 1) & (lconf >= GATE) & (pred == 0)
        failed = lat == 0
        out["judges"][j] = {
            "alone": metrics(y, pred, attack_score(pred, conf)),
            "gated": metrics(y, gated),
            "gated_minus_alone": paired_f1_delta(y, gated, pred),
            "overrides": int(ov.sum()),
            "overrides_correct": int(y[ov].sum()),
            "calls_without_verdict_scored_benign": int(failed.sum()),
            "of_which_malicious": int(y[failed].sum()),
            "unparseable_json_fallback": sum(r["stage4_explanation"].startswith("JSON parse failed") for r in rows),
            "latency_ms": {"mean": round(float(lat[~failed].mean()), 1), "median": round(float(np.median(lat[~failed])), 1),
                           "p95": round(float(np.percentile(lat[~failed], 95)), 1)},
        }
        if j == "gpt-4o-mini":
            st1 = np.array([int(r["stage1_pred"]) for r in rows])
            t = np.array([float(r["timing_ms"]) for r in rows])
            mem = np.array([r["match_type"] == "memory_similarity" for r in rows])
            out["stage1"] = metrics(y, st1, np.array([float(r["stage1_conf"]) for r in rows]))
            out["stages_1_3"] = metrics(y, local, lconf)
            out["stage2_matches"] = {"n": int(mem.sum()), "correct": int(y[mem].sum()),
                                     "by_source": {s: int((mem & (src == s)).sum()) for s in sorted(set(src))}}
            out["stage3_matches_on_dataset"] = int(sum(r["match_type"] not in ("", "heuristic", "memory_similarity") for r in rows))
            out["stages_1_3_latency_ms"] = {"mean": round(float(t.mean()), 2), "median": round(float(np.median(t)), 2),
                                            "p95": round(float(np.percentile(t, 95)), 2)}
            out["gate_sweep"] = {
                f"{c:.2f}": {**metrics(y, gate(local, lconf, pred, c)),
                             "judge_calls_avoided": int(((local == 1) & (lconf >= c)).sum())}
                for c in (0.60, 0.70, 0.80, 0.90, 0.95, 1.00)}
            out["per_source"] = {
                s: {"n": int((src == s).sum()), "malicious": int(y[src == s].sum()),
                    **{k: metrics(y[src == s], p[src == s])
                       for k, p in (("stage1", st1), ("stages_1_3", local), ("judge", pred), ("gated", gated))}}
                for s in sorted(set(src))}
            local_ref, lconf_ref = local, lconf

    # Dedicated classifiers.
    out["classifiers"] = {}
    for name, f, p, c in (("sentinel", "sentinel_per_sample.csv", "sentinel_pred", "sentinel_confidence"),
                          ("protectai_deberta_v3_v2", "baseline_protectai_per_sample.csv", "model_pred", "model_confidence"),
                          ("prompt_guard_2_86m", "baseline_promptguard86m_per_sample.csv", "model_pred", "model_confidence")):
        rows = read_csv(RESULTS / f)
        assert [int(r["label"]) for r in rows] == y.tolist(), name
        pred = np.array([int(r[p]) for r in rows])
        gated = gate(local_ref, lconf_ref, pred, GATE)
        out["classifiers"][name] = {"alone": metrics(y, pred, np.array([float(r[c]) for r in rows])),
                                    "gated": metrics(y, gated), "gated_minus_alone": paired_f1_delta(y, gated, pred)}

    # Stage 3 false positives: 0 events, so report an exact bound, not a bootstrap [0, 0].
    out["stage3_benign_fp"] = {"fp": 0, "n": int((1 - y).sum()), "upper95": round(upper95(int((1 - y).sum())), 6)}

    # Self-tuner: describe the recorded trace as it is.
    h = np.array(json.load(open(RESULTS / "tuner_history.json"))["threshold_history"])
    out["self_tuner_trace"] = {
        "rounds": len(h), "changes": int((np.abs(np.diff(h)) > 1e-3).sum()),
        "last500": {"mean": round(float(h[-500:].mean()), 4), "std": round(float(h[-500:].std()), 4),
                    "min": round(float(h[-500:].min()), 4), "max": round(float(h[-500:].max()), 4)},
        "rounds_within_0.05_of_0.72_after_151": round(float((np.abs(h[151:] - 0.72) <= 0.05 + 1e-9).mean()), 4),
    }

    path = RESULTS / "verified_metrics.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
