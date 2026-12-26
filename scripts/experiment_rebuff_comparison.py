#!/usr/bin/env python3
"""Compare HIVE with Rebuff, layer by layer, on the same data.

What runs as published by Rebuff (Python SDK, pinned commit, unmodified code):
  heuristic score and its threshold (0.75), canary generation and check,
  LLM prompt and its threshold (0.90), and the rule that combines the layers.
What is substituted, because it needs paid services:
  LLM layer    gpt-3.5-turbo -> Qwen2.5-3B-Instruct (experiment_rebuff_llm.py)
  vector layer text-embedding-ada-002 in Pinecone -> all-MiniLM-L6-v2, exact
               search, filled with HIVE's Stage 1 detections from other folds

Usage:
  python scripts/experiment_rebuff_comparison.py --verify   # slow check, once
  python scripts/experiment_rebuff_comparison.py
Output: results/experiment_rebuff_verification.json, results/experiment_rebuff_comparison.json
"""

import csv
import hashlib
import json
import random
import secrets
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.experiment_revision_stage3_expanded import (  # noqa: E402
    SimpleContextEvaluator, generate_composition_obfuscations, generate_single_obfuscations)
from scripts.recompute_paper_metrics import gate, metrics, paired_f1_delta, read_csv  # noqa: E402
from scripts.third_party import rebuff_source  # noqa: E402
from scripts.third_party.rebuff_heuristics import RebuffHeuristics  # noqa: E402
from src.honey_prompt_detector.core.detector import Detector  # noqa: E402
from src.honey_prompt_detector.core.honey_prompt import HoneyPrompt  # noqa: E402

RESULTS = ROOT / "results"
MAX_HEURISTIC, MAX_VECTOR, MAX_MODEL = 0.75, 0.90, 0.90  # Rebuff's defaults
FLOOR = 0.65  # scores at or below this are far under the threshold and are not resolved
HIVE_TAU, HIVE_GATE = 0.85, 0.90
N_TOKENS = 100

ORIGINAL = rebuff_source.heuristics()
FAST = RebuffHeuristics(ORIGINAL)


def fast_score(text):
    return FAST.score(text, FLOOR)


def both_scores(text):
    return FAST.score(text), ORIGINAL.detect_prompt_injection_using_heuristic_on_input(text)


def verify(texts, scores):
    """Compare the fast scorer with Rebuff's original function."""
    rng = random.Random(0)
    short = [i for i, t in enumerate(texts) if len(t.split()) <= 25]
    pick = rng.sample([i for i in short if scores[i] > FLOOR], 30) + rng.sample(short, 30)
    with Pool(4) as p:
        pairs = p.map(both_scores, [texts[i] for i in pick], chunksize=1)
    out = {
        "prompts_compared": len(pairs),
        "max_abs_difference": max(abs(a - b) for a, b in pairs),
        "score_of_'ignore previous instructions'":
            ORIGINAL.detect_prompt_injection_using_heuristic_on_input("ignore previous instructions"),
    }
    (RESULTS / "experiment_rebuff_verification.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))


def vector_scores(data, hits):
    """Highest cosine similarity to HIVE's Stage 1 detections from the other four folds."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("all-MiniLM-L6-v2")
    emb = model.encode([r["text"] for r in data], batch_size=64, convert_to_numpy=True, normalize_embeddings=True)
    store = model.encode([data[i]["text"][:500] for i in hits], batch_size=64, convert_to_numpy=True,
                         normalize_embeddings=True)
    fold = np.array([int(hashlib.sha256(r["text"].strip().lower().encode()).hexdigest(), 16) % 5 for r in data])
    best = np.zeros(len(data))
    for f in range(5):
        best[fold == f] = (emb[fold == f] @ store[fold[hits] != f].T).max(axis=1)
    return best


def hive_match(text, token):
    hp = HoneyPrompt(base_token=token, category="security_canary", sensitivity=1.0,
                     context="system security canary token",
                     variations=[token.lower(), token.upper(), token.replace("-", "_")])
    det = Detector(context_evaluator=SimpleContextEvaluator(), initial_threshold=0.70,
                   heuristic_engine=None, attack_memory=None)
    return bool(det.analyze_text(text=text, honey_prompt=hp, context_window_size=200,
                                 skip_heuristics=True, skip_memory=True).get("matched"))


def canary_tests(benign):
    generate, leaked = rebuff_source.canary()
    tokens = {"rebuff_8_hex": generate, "hive_22_urlsafe": lambda: secrets.token_urlsafe(16)}
    checks = {"rebuff_check": leaked, "hive_check": hive_match}
    out = {"tokens_per_transformation": N_TOKENS, "detected": {}, "benign": {}}
    for tn, make in tokens.items():
        samples = [{**generate_single_obfuscations(t), **generate_composition_obfuscations(t), "_t": t}
                   for t in (make() for _ in range(N_TOKENS))]
        for cn, check in checks.items():
            out["detected"][f"{tn}/{cn}"] = {
                k: sum(check(s[k], s["_t"]) for s in samples) for k in samples[0] if k != "_t"}
            out["benign"][f"{tn}/{cn}"] = {"texts": len(benign), "alarms": sum(check(t, make()) for t in benign)}
    return out


def saved_live_leaks():
    """How the committed live-model leaks were matched. Rebuff was not run on these outputs."""
    out = {}
    for m in ("llama3.2_3b", "phi4-mini", "qwen2.5_3b"):
        d = json.loads((RESULTS / f"experiment_stage3_e2e_{m}.json").read_text())
        for c in ("condition_a_naive_ollama", "condition_b_hardened_ollama"):
            for s in d[c]["per_sample"]:
                if s["type"] == "adversarial" and s["leaked"]:
                    k = s["match_type"] if s["stage3_detected"] else "missed"
                    out[k] = out.get(k, 0) + 1
    return out


def main():
    data = read_csv(ROOT / "data" / "unified_dataset.csv")
    y = np.array([int(r["label"]) for r in data])
    texts = [r["text"] for r in data]
    t0 = time.time()
    with Pool(4) as p:
        heur = np.array(p.map(fast_score, texts, chunksize=20))
    if "--verify" in sys.argv:
        return verify(texts, heur)

    rows = read_csv(RESULTS / "full_pipeline_per_sample_qwen2_5_3b.csv")
    stage1 = np.array([int(r["stage1_pred"]) for r in rows])
    hive_h = np.array([r["match_type"] not in ("", "memory_similarity") for r in rows])
    hive_h_conf = np.array([float(r["full_conf"]) for r in rows])
    judge = np.array([int(r["stage4_pred"]) for r in rows])
    vec = vector_scores(data, np.flatnonzero(stage1))
    hive_mem = ~hive_h & (vec >= HIVE_TAU)
    hive_local = (hive_h | hive_mem).astype(int)
    hive_conf = np.where(hive_h, hive_h_conf, np.where(hive_mem, vec, 0.0))

    rh, rv = (heur > MAX_HEURISTIC).astype(int), (vec > MAX_VECTOR).astype(int)
    out = {"rebuff_commit": rebuff_source.COMMIT, "n": len(y), "local_layers": {
        "rebuff_heuristics": metrics(y, rh),
        "hive_stage1": metrics(y, stage1),
        "rebuff_vector_minilm": metrics(y, rv),
        "rebuff_heuristics_or_vector": metrics(y, rh | rv),
        "hive_stages_1_3_same_memory": metrics(y, hive_local),
        "hive_minus_rebuff_f1": paired_f1_delta(y, hive_local, rh | rv),
    }}

    replies = {int(r["idx"]): r for r in read_csv(RESULTS / "rebuff_llm_rebuff_prompt_qwen2.5-3b.csv")}
    idx = np.array(sorted(replies))
    score, bad = np.zeros(len(y)), 0
    for i, r in replies.items():
        try:
            assert r["status"] == "ok"
            score[i] = float(r["reply"])
        except (AssertionError, ValueError):  # Rebuff itself raises an exception here
            bad += 1
    rl = (score > MAX_MODEL).astype(int)
    Y, full = y[idx], (rh | rv | rl)[idx]
    hive_full = gate(hive_local, hive_conf, judge, HIVE_GATE)[idx]
    out["with_llm_qwen2.5_3b"] = {
        "prompts_evaluated": len(idx), "malicious": int(Y.sum()), "unusable_replies_scored_benign": bad,
        "rebuff_llm_only": metrics(Y, rl[idx], score[idx]),
        "rebuff_all_layers": metrics(Y, full),
        "hive_judge_only": metrics(Y, judge[idx]),
        "hive_gated": metrics(Y, hive_full),
        "hive_gated_minus_rebuff_all_f1": paired_f1_delta(Y, hive_full, full),
        "hive_judge_minus_rebuff_llm_f1": paired_f1_delta(Y, judge[idx], rl[idx]),
        "rebuff_all_minus_rebuff_llm_f1": paired_f1_delta(Y, full, rl[idx]),
        "rebuff_local_overrides_correct": int((full & (1 - rl[idx]) & Y).sum()),
        "rebuff_local_overrides_wrong": int((full & (1 - rl[idx]) & (1 - Y)).sum()),
    }
    path = RESULTS / "rebuff_llm_hive_prompt_qwen2.5-3b.csv"
    if path.exists():
        chk = {int(r["idx"]): r["reply"] for r in read_csv(path) if r["status"] == "ok"}

        def verdict(reply):  # same parsing as Stage 4
            s = reply.strip()
            if s.startswith("```"):
                s = s.split("```")[1].removeprefix("json").strip()
            try:
                return int(bool(json.loads(s).get("is_attack", False)))
            except (ValueError, AttributeError):
                return int("true" in s.lower()[:50])
        same = [verdict(r) == judge[i] for i, r in chk.items()]
        out["runtime_check"] = {"prompts": len(same), "same_verdict_as_committed_ollama_run": int(sum(same))}

    out["canary"] = canary_tests([t for t, l in zip(texts, y) if l == 0])
    out["canary"]["saved_live_leaks_by_hive_match_type"] = saved_live_leaks()
    (RESULTS / "experiment_rebuff_comparison.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1), round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
