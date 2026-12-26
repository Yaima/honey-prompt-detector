#!/usr/bin/env python3
"""Draw every data figure in the paper from the committed per-sample results.

Nothing is simulated or smoothed here. Run scripts/recompute_paper_metrics.py
first: labels and values are read from results/verified_metrics.json.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.recompute_paper_metrics import attack_score, read_csv  # noqa: E402
from src.honey_prompt_detector.baselines.keyword_baseline import KeywordBaseline  # noqa: E402

RESULTS = ROOT / "results"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(RESULTS / name, dpi=300, facecolor="white")
    plt.close(fig)
    print("wrote", name)


def curves(verified):
    data = read_csv(ROOT / "data" / "unified_dataset.csv")
    y = np.array([int(r["label"]) for r in data])
    gpt = read_csv(RESULTS / "full_pipeline_per_sample_gpt-4o-mini.csv")
    column = lambda rows, k: np.array([float(r[k]) for r in rows])  # noqa: E731
    keyword = KeywordBaseline(threshold=0.5)
    series = [
        ("Sentinel", BLUE, "-", column(read_csv(RESULTS / "sentinel_per_sample.csv"), "sentinel_confidence")),
        ("gpt-4o-mini judge", ORANGE, "-", attack_score(column(gpt, "stage4_pred"), column(gpt, "stage4_conf"))),
        ("ProtectAI DeBERTa", AQUA, "-",
         column(read_csv(RESULTS / "baseline_protectai_per_sample.csv"), "model_confidence")),
        ("HIVE Stages 1–3", YELLOW, "--", column(gpt, "full_conf")),
        ("Keyword baseline", MAGENTA, ":", np.array([keyword.detect(r["text"])["confidence"] for r in data])),
    ]
    saved = {
        "Sentinel": verified["classifiers"]["sentinel"]["alone"],
        "gpt-4o-mini judge": verified["judges"]["gpt-4o-mini"]["alone"],
        "ProtectAI DeBERTa": verified["classifiers"]["protectai_deberta_v3_v2"]["alone"],
        "HIVE Stages 1–3": verified["stages_1_3"], "Keyword baseline": verified["keyword_baseline_t0.5"],
    }

    fig, ax = plt.subplots(figsize=(5, 4.8))
    for name, color, style, score in series:
        fpr, tpr, _ = roc_curve(y, score)
        ax.plot(np.clip(fpr, 1e-4, 1), tpr, color=color, ls=style, lw=2, drawstyle="steps-post",
                label=f"{name} ({saved[name]['auc_roc']:.4f})")
    ax.axvline(0.01, color=MUTED, lw=0.8, ls=(0, (2, 2)))
    ax.text(0.0106, 1.02, "1% FPR", color=MUTED, fontsize=8)
    ax.set(xscale="log", xlim=(1e-4, 1), ylim=(0, 1.08), xlabel="False positive rate (log scale)",
           ylabel="True positive rate")
    ax.legend(title="AUC-ROC", fontsize=8, title_fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.45, -0.17))
    save(fig, "roc_curve.png")

    fig, ax = plt.subplots(figsize=(5, 4.8))
    for name, color, style, score in series:
        p, r, _ = precision_recall_curve(y, score)
        ax.plot(r, p, color=color, ls=style, lw=2, drawstyle="steps-post",
                label=f"{name} ({saved[name]['average_precision']:.4f})")
    ax.axhline(y.mean(), color=MUTED, lw=0.8, ls=(0, (2, 2)))
    ax.text(0.01, y.mean() - 0.045, f"Prevalence {y.mean():.3f}", color=MUTED, fontsize=8)
    ax.set(xlim=(0, 1.01), ylim=(0, 1.03), xlabel="Recall", ylabel="Precision")
    ax.legend(title="Average precision", fontsize=8, title_fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.45, -0.17))
    save(fig, "pr_curve.png")


def gate_effect(verified):
    """Final-stage F1 alone and with the local override, one row per final stage."""
    names = {"gpt-4o-mini": "gpt-4o-mini", "llama3_2_3b": "llama3.2:3b", "phi4-mini": "phi4-mini",
             "qwen2_5_3b": "qwen2.5:3b", "sentinel": "Sentinel", "protectai_deberta_v3_v2": "ProtectAI DeBERTa",
             "prompt_guard_2_86m": "Prompt Guard 2 86M"}
    rows = [(names[k], v["alone"]["f1"], v["gated"]["f1"], v["gated_minus_alone"]["delta_f1"])
            for k, v in {**verified["judges"], **verified["classifiers"]}.items()]
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(6.2, 3.1))
    for i, (_, alone, gated, delta) in enumerate(rows):
        ax.plot([alone, gated], [i, i], color="#bdbdbd", lw=2, zorder=1)
        ax.text(max(alone, gated) + 0.008, i, f"{delta:+.4f}".replace("-", "−"), va="center", fontsize=8)
    ys = range(len(rows))
    ax.scatter([r[1] for r in rows], ys, s=55, color=BLUE, edgecolor="white", lw=1.2, zorder=2, label="Final stage alone")
    ax.scatter([r[2] for r in rows], ys, s=55, color=ORANGE, marker="D", edgecolor="white", lw=1.2, zorder=3,
               label="With local override (c ≥ 0.90)")
    ax.set_yticks(list(ys), [r[0] for r in rows], color=INK)
    ax.set(xlabel="F1", xlim=(0.65, 0.97))
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "performance_comparison.png")


def tuner():
    """The recorded threshold trace. An earlier version drew these curves from np.random noise."""
    history = json.loads((RESULTS / "tuner_history.json").read_text())
    trace, shift = np.array(history["threshold_history"]), history["shift_round"]
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    ax.step(range(len(trace)), trace, where="post", color=BLUE, lw=1.6)
    ax.axvline(shift, color=MUTED, lw=1, ls=(0, (3, 2)))
    ax.text(shift, 1.005, "attack ratio 30% → 70%", color=MUTED, fontsize=8, ha="center", va="bottom")
    ax.set(xlabel="Simulated round", ylabel="Active threshold", ylim=(0.45, 1.0), xlim=(0, len(trace)))
    save(fig, "self_tuner_threshold_trace.png")


if __name__ == "__main__":
    metrics = json.loads((RESULTS / "verified_metrics.json").read_text())
    curves(metrics)
    gate_effect(metrics)
    tuner()
