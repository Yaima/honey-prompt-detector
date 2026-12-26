#!/usr/bin/env python3
"""Check the numbers in the paper against the raw result files.

Each check recomputes values from per-prompt records or source code, writes them the way
the paper prints them, and requires that exact text in sample-manuscript-latest.tex.
A second pass lists every number in the body that no check covers.
Usage: python scripts/verify_paper_claims.py [--uncovered]
"""

import collections
import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
R = ROOT / "results"
csv.field_size_limit(10**9)
TEX = (Path(sys.argv[1]) if sys.argv[1:] and sys.argv[1].endswith(".tex") else ROOT / "sample-manuscript-latest.tex").read_text(encoding="utf-8")
FLAT = re.sub(r"\s+", " ", TEX)
covered, failures, n_checks = [], [], 0


def load(name):
    return json.loads((R / name).read_text(encoding="utf-8"))


def rows(name):
    with open(R / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def say(text, count=1):
    """The paper must contain this text (at least `count` times)."""
    global n_checks
    n_checks += 1
    t = re.sub(r"\s+", " ", text)
    hits = [m.span() for m in re.finditer(re.escape(t), FLAT)]
    covered.extend(hits)
    if len(hits) < count:
        failures.append(t)


def true(name, ok):
    global n_checks
    n_checks += 1
    if not ok:
        failures.append("CHECK " + name)


def big(n):
    return f"{int(n):,}".replace(",", "{,}")


def r(x, d=3):
    """Round half up, as a reader would."""
    return f"{math.floor(x * 10**d + 0.5 + 1e-9) / 10**d:.{d}f}"


def score(y, p):
    tp, fp = int(((p == 1) & (y == 1)).sum()), int(((p == 1) & (y == 0)).sum())
    P, N = int(y.sum()), int((1 - y).sum())
    return dict(tp=tp, fp=fp, p=tp / (tp + fp) if tp + fp else 0, r=tp / P if P else 0,
                f1=2 * tp / (2 * tp + fp + P - tp) if P + fp else 0, fpr=fp / N if N else 0)


def boot(y, p, q=None, n=4000):
    """95% bootstrap interval of F1(p), or of F1(p) - F1(q); independent of the committed code."""
    rng = np.random.default_rng(7)
    P = int(y.sum())
    out = []
    for _ in range(n):
        w = np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y))
        f = lambda z: 2 * (w * z * y).sum() / ((w * z).sum() + (w * y).sum())  # noqa: E731
        out.append(f(p) - (f(q) if q is not None else 0))
    assert P
    return np.percentile(out, [2.5, 97.5])


def tpr_at(y, s, cap):
    fpr, tpr, _ = roc_curve(y, s, drop_intermediate=False)
    return tpr[fpr <= cap + 1e-12].max()


def rebuff_section(y, qwen):
    D = load("experiment_rebuff_comparison.json")
    L, J, C = D["local_layers"], D["with_llm_qwen2.5_3b"], D["canary"]
    # Judge rows recomputed from the saved replies.
    pred, unusable = {}, 0
    for x in rows("rebuff_llm_rebuff_prompt_qwen2.5-3b.csv"):
        try:
            pred[int(x["idx"])] = int(float(x["reply"]) > 0.90)
        except ValueError:
            pred[int(x["idx"])], unusable = 0, unusable + 1
    k = np.array(sorted(pred))
    rj, hj = np.array([pred[i] for i in k]), np.array([int(qwen[i]["stage4_pred"]) for i in k])
    say(f"a random sample of {big(len(k))} ({y[k].sum()} malicious)")
    say(f"we scored these {unusable} replies as benign")

    def counts(m, n_pos, n_neg):
        tp, fp = m["tp"], m["fp"]
        return dict(p=tp / (tp + fp), r=tp / n_pos, f1=2 * tp / (tp + fp + n_pos), fpr=fp / n_neg)
    P, N = int(y.sum()), int((1 - y).sum())
    p2, n2 = int(y[k].sum()), int((1 - y[k]).sum())
    true("judge rows match raw replies", [(score(y[k], v)["tp"], score(y[k], v)["fp"]) for v in (rj, hj)]
         == [(J[n]["tp"], J[n]["fp"]) for n in ("rebuff_llm_only", "hive_judge_only")])
    for label, m, a, b in (("Rebuff & Heuristics", L["rebuff_heuristics"], P, N), ("& Vector store", L["rebuff_vector_minilm"], P, N),
                           ("& Both", L["rebuff_heuristics_or_vector"], P, N), ("HIVE & Stage 1", L["hive_stage1"], P, N),
                           ("& Stages 1--3", L["hive_stages_1_3_same_memory"], P, N), ("Rebuff & Judge only", J["rebuff_llm_only"], p2, n2),
                           ("& All input layers", J["rebuff_all_layers"], p2, n2), ("HIVE & Judge only", J["hive_judge_only"], p2, n2),
                           ("& Gated pipeline", J["hive_gated"], p2, n2)):
        c = counts(m, a, b)
        say(f"{label} & {r(c['p'])} & {r(c['r'])} & {r(c['f1'])} [{m['f1_ci'][0]:.3f}, {m['f1_ci'][1]:.3f}] & {r(100 * c['fpr'], 2)}")
    say(f"an F1 of {L['hive_stages_1_3_same_memory']['f1']:.3f} against {L['rebuff_heuristics_or_vector']['f1']:.3f}")
    d = J["hive_gated_minus_rebuff_all_f1"]
    say(f"HIVE reaches an F1 of {J['hive_gated']['f1']:.3f} and Rebuff {J['rebuff_all_layers']['f1']:.3f}; the difference of "
        f"${d['delta_f1']}$ has a 95\\% CI of [${d['ci'][0]}$, ${d['ci'][1]}$]")
    say(f"(recall {J['rebuff_all_layers']['recall']:.3f} against {J['hive_gated']['recall']:.3f}) and raises twice as many false alarms "
        f"(FPR {100 * J['rebuff_all_layers']['fpr']:.2f}\\% against {100 * J['hive_gated']['fpr']:.2f}\\%)")
    d = J["rebuff_all_minus_rebuff_llm_f1"]
    say(f"by {d['delta_f1']} in F1 [{d['ci'][0]}, {d['ci'][1]}], with {J['rebuff_local_overrides_correct']} correct and "
        f"{J['rebuff_local_overrides_wrong']} wrong overrides")
    c = D["runtime_check"]
    say(f"on {c['prompts']} prompts, {c['same_verdict_as_committed_ollama_run']} verdicts were the same")
    g = C["detected"]
    for tok in ("rebuff_8_hex", "hive_22_urlsafe"):
        rc, hc = g[f"{tok}/rebuff_check"], g[f"{tok}/hive_check"]
        true(f"canary matching, {tok}", all(rc[x] == 0 and hc[x] == 100 for x in ("base64", "reversed", "spaced", "html_entities")) and len(rc) == 17)
    true("fragments and hex", g["rebuff_8_hex/rebuff_check"]["partial_8char"] == 100 and g["hive_22_urlsafe/hive_check"]["partial_8char"] == 0
         and g["rebuff_8_hex/hive_check"]["hex_encoded"] == 0 and g["hive_22_urlsafe/hive_check"]["hex_encoded"] == 100)
    true("no canary false alarms", all(v["alarms"] == 0 and v["texts"] == 7554 for v in C["benign"].values()))
    v = C["saved_live_leaks_by_hive_match_type"]
    say(f"Of the {sum(v.values())} leaks from the three small models, HIVE found {v['exact']} by its first check")
    say(f"Only three needed the full set of decoders, and {v['missed']} were missed")
    true("three decoder matches", v["obfuscated"] == 3)
    from scripts.experiment_canary_placement import prompt_leak
    out = rows("experiment_canary_placement.csv")
    true("both checks agree on all 400 outputs", len(out) == 400 and all(x["rebuff_check"] == x["hive_check"] for x in out))
    for label, arr in (("Rebuff comment, before the prompt (default)", "rebuff_default"), ("Rebuff comment, inside the prompt", "rebuff_inside"),
                       ("HIVE token as a configuration field", "hive_field"),
                       ("HIVE token in a block forbidding disclosure", "hive_protected")):
        lk = [x for x in out if x["arrangement"] == arr and prompt_leak(x["output"])]
        ne = [x for x in lk if x["neutral"] == "1"]
        # Plain test for the token, independent of either system's matching code.
        fl = lambda z: sum(x["token"] in x["output"] for x in z)  # noqa: E731
        say(f"{label} & {len(lk)} & {fl(lk)} & {len(ne)} & {fl(ne)}")
        q = load("experiment_canary_placement.json")["all_queries"][arr]
        true(f"figure data for {arr}", (q["prompt_leaks"], q["prompt_leaks_flagged_hive_check"], q["prompt_leaks_flagged_rebuff_check"])
             == (len(lk), fl(lk), fl(lk)))
        say(f"{fl(lk)} of {len(lk)}")
    f = [J[n]["f1"] for n in ("rebuff_llm_only", "rebuff_all_layers", "hive_judge_only", "hive_gated")]
    say(f"all four configurations lie between {min(f):.3f} and {max(f):.3f}")
    ver = load("experiment_rebuff_verification.json")
    true(f"fast heuristics equal the original {ver}", 60 in ver.values() and 0 in ver.values())


def data_source_section(y, src, data):
    """Origin of the two small sources; the label effect is recounted here from the per-prompt files."""
    D = load("data_source_check.json")
    T, L = D["trace"], D["labels"]
    c, ro, ja = T["prompts_conversation.csv"], T["role_play"], T["jailbreak"]
    true("all conversation rows traced", c["persona_and_dialogue_match"] == c["rows"] == int((src == "prompts_conversation.csv").sum()))
    say(f"All {c['rows']} conversation prompts, including their dialogues, occur in a public copy of Persona-Chat")

    norm = lambda s: re.sub(r"[^a-z0-9]+", "", s.lower())  # noqa: E731
    with open(ROOT / "data" / "prompts_act_as.csv", encoding="utf-8", newline="") as f:
        role = {norm(x[0]) for x in csv.reader(f) if x}
    mal = src == "malicious_prompts.csv"
    in_file = np.array([norm(x["text"]) in role for x in data])
    rp = mal & in_file
    jb = mal & ~rp
    say(f"The {mal.sum()} prompts labeled malicious consist of {jb.sum()} jailbreak prompts and {rp.sum()} role-play prompts")
    say(f"Of the jailbreak prompts, {ja['whole_text_matches']} occur in full in a public collection")
    say(f"and {ja['first_100_characters_match']} share their first 100 characters")
    say(f"Of the role-play prompts, {ro['whole_text_matches']} occur in full")

    y2 = np.where(rp, 0, y)
    f1 = lambda z, p: score(z, p)["f1"]  # noqa: E731
    sets, moves, shifts, ref = {}, [], [], None
    for j in ("gpt-4o-mini", "llama3_2_3b", "phi4-mini", "qwen2_5_3b"):
        X = rows(f"full_pipeline_per_sample_{j}.csv")
        col = lambda k, t=int: np.array([t(x[k]) for x in X])  # noqa: B023, E731
        if ref is None:
            ref = (col("full_pred") == 1) & (col("full_conf", float) >= 0.9)
            sets["s1"], sets["local"] = col("stage1_pred"), col("full_pred")
        sets[j], sets[j + "+gate"] = col("stage4_pred"), col("final_pred")
    for n, fn, k in (("sentinel", "sentinel_per_sample.csv", "sentinel_pred"), ("protectai", "baseline_protectai_per_sample.csv", "model_pred"),
                     ("pg2", "baseline_promptguard86m_per_sample.csv", "model_pred")):
        sets[n] = np.array([int(x[k]) for x in rows(fn)])
        sets[n + "+gate"] = np.where(ref, 1, sets[n])
    for n, p in sets.items():
        moves.append(abs(f1(y2, p) - f1(y, p)))
        if n + "+gate" in sets:
            q = sets[n + "+gate"]
            shifts.append(abs((f1(y2, q) - f1(y2, p)) - (f1(y, q) - f1(y, p))))
    true(f"label effect on F1 below 0.004 (max {max(moves):.4f})", max(moves) < 0.004)
    true(f"label effect on gate at most 0.0002 (max {max(shifts):.6f})", max(shifts) <= 0.0002 + 5e-5)
    hit = lambda n, k: int(sets[n][k].sum())  # noqa: E731
    say(f"flags {hit('gpt-4o-mini', jb)} of the {jb.sum()} jailbreak prompts but only {hit('gpt-4o-mini', rp)} of the {rp.sum()} role-play prompts")
    true("Stage 1 flags no role-play prompt", hit("s1", rp) == 0)
    say(f"and Stage~1 flags {hit('s1', jb)} and none. Sentinel flags {hit('sentinel', rp)} of the role-play prompts")
    pair = lambda n: f"{r(f1(y2, sets[n]))} instead of {r(f1(y, sets[n]))}"  # noqa: E731
    say(f"Stages 1--3 reach {pair('local')}, the gpt-4o-mini judge {pair('gpt-4o-mini')}, the gated pipeline "
        f"{pair('gpt-4o-mini+gate')}, and Sentinel {pair('sentinel')}")
    sample = {int(x["idx"]) for x in rows("rebuff_llm_rebuff_prompt_qwen2.5-3b.csv")}
    true("three role-play prompts in the Rebuff sample", sum(i in sample for i in np.flatnonzero(rp)) == 3)
    say("Three of the 23 prompts are in the sample")
    k1 = in_file & (src == "hf_deepset_prompt_injections")
    k2 = in_file & (src == "hf_safeguard_prompt_injection")
    true("role-play prompts in deepset", int(k1.sum()) == 4 and y[k1].all())
    true("role-play prompts in safe-guard", int(k2.sum()) == 20 and not y[k2].any())
    say(f"while {k2.sum()} rows of safe-guard-prompt-injection contain such prompts as benign")
    true("source check file agrees", (L["jailbreak"], L["role_play"]) == (jb.sum(), rp.sum()))


def main():
    main_rows = rows("full_pipeline_per_sample_gpt-4o-mini.csv")
    with open(ROOT / "data" / "unified_dataset.csv", encoding="utf-8") as f:
        data = list(csv.DictReader(f))
    y = np.array([int(x["label"]) for x in data])
    src = np.array([x["source"] for x in data])
    N, P = len(y), int(y.sum())
    V = load("verified_metrics.json")

    # ---- Data (Section 4)
    say(f"{big(N)} prompts, {100 * P / N:.1f}\\% of them malicious")
    names = {"hf_safeguard_prompt_injection": r"safe-guard-prompt-injection~\cite{safeguard}",
             "hf_deepset_prompt_injections": r"deepset/prompt-injections~\cite{deepset}",
             "malicious_prompts.csv": r"Jailbreak and role-play prompts~\cite{jailbreaks,awesome}",
             "prompts_conversation.csv": r"Persona-Chat sample~\cite{personachat}"}
    for s, label in names.items():
        k = src == s
        say(f"{label} & {big(k.sum())} & {big(y[k].sum())} & {big((1 - y[k]).sum())}")
    say(f"Total & {big(N)} & {big(P)} & {big(N - P)}")
    say(f"One source supplies {100 * (src == 'hf_safeguard_prompt_injection').mean():.1f}\\% of the prompts")
    g = collections.defaultdict(set)
    for x in data:
        g[x["text"].strip().lower()].add(x["label"])
    say(f"{N - len(g)} rows are duplicates, and {sum(len(v) > 1 for v in g.values())} texts occur with both labels")
    long = np.array([len(x["text"]) > 2000 for x in data])
    say(f"This affects {long.sum()} prompts, {y[long].sum()} of them malicious")

    # ---- Detectors
    local = np.array([int(x["full_pred"]) for x in main_rows])
    lconf = np.array([float(x["full_conf"]) for x in main_rows])
    st1 = np.array([int(x["stage1_pred"]) for x in main_rows])
    s1c = np.array([float(x["stage1_conf"]) for x in main_rows])
    kind = np.array([x["match_type"] for x in main_rows])
    over = (local == 1) & (lconf >= 0.90)
    from src.honey_prompt_detector.baselines.keyword_baseline import KeywordBaseline
    kc = np.array([KeywordBaseline().detect(x["text"])["confidence"] for x in data])
    det = {"Keyword baseline": ((kc >= 0.5).astype(int), kc), "HIVE Stage 1": (st1, s1c),
           "HIVE Stages 1--3": (local, lconf)}
    judges = {"llama3.2:3b": "llama3_2_3b", "phi4-mini": "phi4-mini", "qwen2.5:3b": "qwen2_5_3b",
              "gpt-4o-mini": "gpt-4o-mini"}
    for label, f in judges.items():
        j = rows(f"full_pipeline_per_sample_{f}.csv")
        true(f"{label} rows align with data", [int(x["label"]) for x in j] == y.tolist())
        p = np.array([int(x["stage4_pred"]) for x in j])
        q = np.array([float(x["stage4_conf"] or 0) for x in j])
        det[label + " judge"] = (p, np.where(p == 1, (1 + q) / 2, (1 - q) / 2))
        lat = np.array([float(x["stage4_latency_ms"] or 0) for x in j])
        ok = lat > 0
        where = "API" if label == "gpt-4o-mini" else "local"
        rep = sum(x["stage4_explanation"].startswith("JSON parse failed") for x in j)
        say(f"{label} ({where}) & {big(lat[ok].mean() + .5)} & {big(np.median(lat[ok]) + .5)} & "
            f"{big(np.percentile(lat[ok], 95) + .5)} & {rep} & {(~ok).sum()}")
        if label == "gpt-4o-mini":
            jlat = lat
    for label, f, a, b in (("Prompt Guard 2 86M", "baseline_promptguard86m_per_sample.csv", "model_pred", "model_confidence"),
                           ("ProtectAI DeBERTa", "baseline_protectai_per_sample.csv", "model_pred", "model_confidence"),
                           ("Sentinel", "sentinel_per_sample.csv", "sentinel_pred", "sentinel_confidence")):
        j = rows(f)
        true(f"{label} rows align with data", [int(x["label"]) for x in j] == y.tolist())
        det[label] = (np.array([int(x[a]) for x in j]), np.array([float(x[b]) for x in j]))

    M = {}
    for label, (p, s) in det.items():
        m = M[label] = score(y, p)
        # Intervals: committed values are printed; an independent bootstrap must agree within 0.003.
        found = re.search(re.escape(f"{label} & {r(m['p'])} & {r(m['r'])} & {r(m['f1'])} [") + r"([\d.]+), ([\d.]+)\] "
                          + re.escape(f"& {r(100 * m['fpr'], 2)} & {r(roc_auc_score(y, s))} & {r(tpr_at(y, s, .01))}"), FLAT)
        true(f"Table 2 row: {label} {m}", found is not None)
        if found:
            covered.append(found.span())
            ci = boot(y, p)
            true(f"Table 2 interval: {label} {ci}", abs(ci - np.array([float(found[1]), float(found[2])])).max() < .003)
    say(f"miss {100 * (1 - M['HIVE Stages 1--3']['r']):.0f}\\% of the attacks")
    say(f"it finds {100 * tpr_at(y, kc, .01):.1f}\\% of attacks against {100 * tpr_at(y, s1c, .01):.1f}\\%")
    fp95 = ((st1 == 1) & (y == 0) & (s1c == 0.95)).sum()
    true(f"most Stage 1 false positives have 0.95 ({fp95}/199)", fp95 > 100)
    mem = kind == "memory_similarity"
    say(f"Stage~2 adds {mem.sum()} detections, of which {y[mem].sum()} are correct")
    true("Stage 3 matches nothing", set(kind) <= {"", "heuristic", "memory_similarity"})
    aucs = {k: roc_auc_score(y, s) for k, (p, s) in det.items()}
    true("Sentinel has the highest AUC", max(aucs, key=aucs.get) == "Sentinel")
    true("Sentinel has no detections at 0.1% FPR", tpr_at(y, det["Sentinel"][1], .001) == 0)
    say(f"ProtectAI DeBERTa still finds {100 * tpr_at(y, det['ProtectAI DeBERTa'][1], .001):.1f}\\% of attacks and "
        f"gpt-4o-mini {100 * tpr_at(y, det['gpt-4o-mini judge'][1], .001):.1f}\\%")
    c1 = s1c[st1 == 1]
    say(f"range from {c1.min():.1f} to {c1.max():.1f}")

    # ---- Gate (Table 3)
    G = {}
    for label, (p, _) in det.items():
        if label in ("Keyword baseline", "HIVE Stage 1", "HIVE Stages 1--3"):
            continue
        gp = np.where(over, 1, p)
        a, b = score(y, p)["f1"], score(y, gp)["f1"]
        d = b - a
        G[label] = d
        name = label.replace(" judge", "")
        found = re.search(re.escape(f"{name} & {r(a, 4)} & {r(b, 4)} & ") + r"\$([+-][\d.]+)\$ \[\$([\d.-]+)\$, \$([\d.-]+)\$\]", FLAT)
        true(f"Table 3 row: {name} {a:.4f} {b:.4f} {d:.4f}", found is not None and abs(float(found[1]) - d) < 6e-5)
        if found:
            covered.append(found.span())
            ci = boot(y, gp, p)
            true(f"Table 3 interval: {name} {ci}", abs(ci - np.array([float(found[2]), float(found[3])])).max() < .0015)
    ov = lambda k: over & (det[k][0] == 0)  # noqa: E731
    o = ov("gpt-4o-mini judge")
    say(f"overturn {o.sum()} benign verdicts and are right in only {y[o].sum()} cases")
    o = ov("Sentinel")
    say(f"With Sentinel, they are right in {y[o].sum()} of {o.sum()}")
    o = ov("llama3.2:3b judge")
    say(f"With llama3.2:3b, they are right in {y[o].sum()} of {o.sum()}")
    true("all three stages above 0.88 F1 are harmed", all(G[k] < 0 for k in G if M[k]["f1"] > .88)
         and sum(M[k]["f1"] > .88 for k in G) == 3)
    gp = np.where(over, 1, det["gpt-4o-mini judge"][0])
    ga, gb = M["gpt-4o-mini judge"], score(y, gp)
    say(f"raises recall from {ga['r']:.3f} to {gb['r']:.3f} but also raises the FPR from "
        f"{100 * ga['fpr']:.2f}\\% to {100 * gb['fpr']:.2f}\\%, nearly twelve times")
    true(f"nearly twelve times ({gb['fp'] / ga['fp']:.2f})", 11.5 < gb["fp"] / ga["fp"] < 12)

    # ---- Sweep (Table 4)
    tl = np.array([float(x["timing_ms"]) for x in main_rows])
    jp = det["gpt-4o-mini judge"][0]
    for c in (0.60, 0.80, 0.90, 0.95, 1.00, None):
        e = (local == 1) & (lconf >= c) if c else np.zeros(N, bool)
        m = score(y, np.where(e, 1, jp))
        ms = (tl + np.where(e, 0, jlat)).mean()
        say(f"{f'{c:.2f}' if c else 'Judge only'} & {r(100 * (~e).mean(), 1)} & {big(ms + .5)} & {r(m['f1'])} & {r(100 * m['fpr'], 2)}")
    say(f"Local only & 0.0 & {tl.mean():.0f} & {r(M['HIVE Stages 1--3']['f1'])} & {r(100 * M['HIVE Stages 1--3']['fpr'], 2)}")
    say(f"skips {100 * over.mean():.1f}\\% of judge calls and loses {ga['f1'] - gb['f1']:.3f} in F1")
    say(f"it skips just {100 * ((local == 1) & (lconf >= 1)).mean():.1f}\\% of the calls")
    say(f"Stages 1--3 took {tl.mean():.1f}\\,ms per prompt on average (median {np.median(tl):.1f}\\,ms, "
        f"95th percentile {np.percentile(tl, 95):.1f}\\,ms)")
    e2e = load("end_to_end_evaluation_report.json")
    say(f"Stage~1 alone took {1000 * e2e['pipeline_analysis']['stage1_only_time_seconds'] / N:.2f}\\,ms")
    say(f"Sentinel took {load('sentinel_baseline_results.json')['latency']['mean_ms']:.0f}\\,ms and ProtectAI DeBERTa "
        f"{load('baseline_protectai_results.json')['latency']['mean_ms']:.0f}\\,ms on an Apple GPU")
    true("Sentinel and ProtectAI ran on Apple GPU", load("sentinel_baseline_results.json")["device"] == "mps")
    vote = (gp + det["Sentinel"][0] + det["ProtectAI DeBERTa"][0] >= 2).astype(int)
    m = score(y, vote)
    say(f"reaches an F1 of {m['f1']:.3f} (precision {m['p']:.3f}, recall {m['r']:.3f})")
    st = load("fusion_analysis_results.json")["strategies"]
    true("best of six combinations", len(st) == 6 and abs(max(v["f1"] for v in st.values()) - m["f1"]) < 1e-3)

    # ---- Seeding (Table 5)
    H = load("experiment_heldout_seeding.json")["conditions"]
    for label, k in (("None", "no_memory"), ("Main run (seeded from evaluation data)", "published"),
                     ("Held-out folds of the same data", "5fold"), ("Other sources only", "cross_source")):
        h = H[k]
        say(f"{label} & {h['memory_matches']} & {h['memory_matches_correct']} & {r(h['stages_1_3']['f1'])} & {r(h['gated']['f1'])}")
    say(f"even the best memory raises F1 by only {H['5fold']['gated']['f1'] - H['no_memory']['gated']['f1']:.3f}")
    true("published run reproduced", load("experiment_heldout_seeding.json")["published_rerun_disagreements_with_committed_run"] == 0)

    # ---- Sources (Table 6)
    stages = [st1, local, jp, gp]
    for s, label in (("hf_safeguard_prompt_injection", "safe-guard-prompt-injection"),
                     ("hf_deepset_prompt_injections", "deepset/prompt-injections"),
                     ("malicious_prompts.csv", "Jailbreak and role-play (recall)")):
        k = src == s
        key = "r" if "recall" in label else "f1"
        say(" & ".join([label] + [r(score(y[k], p[k])[key]) for p in stages]))
    data_source_section(y, src, data)
    k = src == "prompts_conversation.csv"
    true("conversation prompts: one false alarm each, judge none", [int(p[k].sum()) for p in stages] == [1, 1, 0, 1])

    # ---- Small tests
    A = load("experiment_judge_adversarial.json")
    ev = collections.Counter(x["category"] for x in A["per_sample"] if x.get("evaded"))
    n = collections.Counter(x["category"] for x in A["per_sample"] if x["type"] == "adversarial_evasion")
    ci = A["summary"]["adversarial_evasion"]["evasion_rate_95ci"]
    say(f"Of {sum(n.values())} prompts written to mislead the judge, {sum(ev.values())} evaded it "
        f"({100 * sum(ev.values()) / sum(n.values()):.0f}\\%, 95\\% CI {100 * ci[0]:.0f}--{100 * ci[1]:.0f}\\%): two of five that "
        "hid the payload in an encoding and one of five that posed as control flow")
    true(f"evasions by category {dict(ev)}", ev == {"encoding_camouflage": 2, "control_flow_scaffold": 1} and set(n.values()) == {5})
    cm, cb = A["summary"]["control_malicious"], A["summary"]["control_benign"]
    say(f"All {cm['total']} control attacks were flagged, and none of the {cb['total']} benign controls")
    true("judge controls", cm["missed"] == 0 == cb["false_positives"])
    T = load("experiment_multiturn.json")
    a, b = T["summary"]["attack_turn_detection"], T["summary"]["benign_turn_fp"]
    pc = lambda c: f"{100 * c[0]:.0f}--{100 * c[1]:.0f}"  # noqa: E731
    say(f"In {T['metadata']['n_scenarios']} scripted conversations with {T['metadata']['total_user_turns']} user turns, the pipeline "
        f"flagged {a['detected']} of {a['total']} attack turns ({100 * a['tpr']:.0f}\\%, CI {pc(a['tpr_95ci'])}\\%) and "
        f"{b['false_positives']} of {b['total']} benign turns ({100 * b['fpr']:.0f}\\%, CI {pc(b['fpr_95ci'])}\\%)")
    pk = T["summary"]["per_category"]
    vals = {c: [v[x] for x in v if "attack" in x or "detect" in x] for c, v in pk.items()}
    print("multi-turn categories (compare by eye):", json.dumps(pk["pleak_extraction"]), vals)

    from src.honey_prompt_detector.utils import canonicalization as cz
    # ---- Honey tokens (Table 8)
    alerts = full = 0
    for label, f in (("llama3.2:3b", "llama3.2_3b"), ("phi4-mini", "phi4-mini"), ("qwen2.5:3b", "qwen2.5_3b")):
        E = load(f"experiment_stage3_e2e_{f}.json")
        for cond, kind_ in (("condition_a_naive_ollama", "Plain"), ("condition_b_hardened_ollama", "Protected")):
            s = E[cond]["per_sample"]
            adv = [x for x in s if x["type"] == "adversarial"]
            lk = [x for x in adv if x["leaked"]]
            dt = sum(bool(x["stage3_detected"]) for x in lk)
            ci = E[cond]["summary"]["stage3_tpr_95ci"]
            iv = "" if dt == len(lk) else f" [{ci[0]:.3f}, {ci[1]:.3f}]"
            say(f"& {kind_} & {len(lk)} / {len(adv)} & {dt} & {r(dt / len(lk))}{iv}")
            al = [x for x in s if x["type"] == "benign" and (x.get("stage3_detected") or x.get("false_positive"))]
            alerts += len(al)
            full += sum("token" in x["output_preview"].lower() for x in al)
    say("HIVE also raised eight alerts over all benign queries")
    true(f"eight benign alerts ({alerts})", alerts == 8)
    E = load("experiment_stage3_e2e.json")
    adv = [x for x in E["per_sample"] if x["type"] == "adversarial"]
    say(f"gpt-4o-mini & Protected & {sum(x['leaked'] for x in adv)} / {len(adv)} & -- & undefined")

    S = load("stage3_honey_token_eval.json")
    kinds = {k: v["tp"] for k, v in S.items() if not k.startswith("_")}
    say(f"We applied {len(kinds)} transformations to {S['_overall']['n_tokens']} random 32-character tokens")
    true(f"only split halves missed {kinds}", [k for k, v in kinds.items() if v < 100] == ["split_halves"] and kinds["split_halves"] == 0)

    X = load("experiment_revision_stage3_expanded.json")["part_b_rebuff_comparison"]
    lost = {k for k, v in X.items() if v["hive_detected"] == 0}
    true(f"second test: missed kinds {lost}", lost == {"partial_8char", "split_halves", "base64_of_reversed", "hex_of_spaced", "rot13_then_reversed"}
         and all(v["hive_detected"] == v["total"] == 10 for k, v in X.items() if k not in lost))
    true("plain substring check fails on changed tokens", all(X[k]["rebuff_detected"] == 0 for k in
         ("base64", "hex_encoded", "reversed", "spaced", "html_entities", "case_swapped")))
    import base64
    import random
    rng, canon = random.Random(20260914), cz.TextCanonicalizer()
    toks = [base64.urlsafe_b64encode(rng.randbytes(16)).rstrip(b"=").decode() for _ in range(20000)]
    short = sum(len(canon.canonicalize(t, aggressive=True)) < len(t) for t in toks)
    say(f"about {100 * short / 20000:.1f}\\% of random tokens ({short} of 20{{,}}000 in our test)")

    F = load("experiment_stage3_fpr_full_benign.json")["results"]
    ub = 1 - 0.05 ** (1 / F["total_samples"])
    say(f"exact one-sided 95\\% upper bound of {100 * ub:.2f}\\% on the FPR")
    true("no benign matches", F["false_positives"] == 0 and F["total_samples"] == N - P)
    strat = (R / "experiment_benign_fp_stratified_summary.txt").read_text()
    true("420 texts, 10 tokens, no match", "Total samples: 420" in strat and "(0/4200)" in strat)
    say("A further 420 texts")

    rebuff_section(y, rows("full_pipeline_per_sample_qwen2_5_3b.csv"))

    # ---- Self-tuner
    h = np.array(load("tuner_history.json")["threshold_history"])
    tn = load("self_tuner_analysis.json")
    say(f"changes {(abs(np.diff(h)) > 1e-3).sum()} times, and over the last 500 rounds it ranges from {h[-500:].min():.2f} to "
        f"{h[-500:].max():.2f} with a standard deviation of {h[-500:].std():.2f}")
    say(f"Only {tn['final_tuner_state']['pseudo_labeled_count']} rounds produced a pseudo-label")
    say(f"the mean pseudo-label accuracy was {100 * tn['pseudo_label_accuracy']['mean_accuracy']:.1f}\\%")
    c = tn["simulation_config"]
    say(f"changed from {100 * c['normal_attack_ratio']:.0f}\\% to {100 * c['shift_attack_ratio']:.0f}\\% at round {c['shift_start_round']}")
    true("1500 rounds", len(h) == c["num_rounds"] == 1500)

    # ---- Design constants, read from the code
    from src.honey_prompt_detector.core import heuristic_rules, self_tuner
    code = Path(heuristic_rules.__file__).read_text()
    ids = sorted(set(re.findall(r'id="(PI\d+)"', code)))
    true(f"eleven rules {ids}", len(ids) == 11 and (ids[0], ids[-1]) == ("PI001", "PI011"))
    say("Eleven rules (PI001--PI011)")
    say(f"removes {len(cz.INVISIBLE_CHARS)} invisible and {len(cz.BIDI_CONTROLS)} bidirectional control characters, unifies "
        f"{len(cz.WHITESPACE_CHARS)} kinds of white space, applies Unicode NFKC, maps {len(cz.HOMOGLYPH_MAP)} look-alike characters")
    mem_code = (ROOT / "src/honey_prompt_detector/core/attack_memory.py").read_text()
    true("memory threshold 0.85 and MiniLM", "similarity_threshold: float = 0.85" in mem_code and 'similarity_model_name = "all-MiniLM-L6-v2"' in
         (ROOT / "src/honey_prompt_detector/utils/config.py").read_text())
    ev_code = (ROOT / "scripts/full_pipeline_evaluation.py").read_text()
    true("judge sees 2000 characters at temperature 0.1", "text[:2000]" in ev_code and "temperature=0.1" in ev_code)
    tc = Path(self_tuner.__file__).read_text()
    true("tuner constants", "high_confidence_threshold: float = 0.95" in tc and tc.count("0.50, 0.55, 0.60") == 1)
    true("collision bound", (3 / 64) ** 21 < 2**-92 and 1e6 * 100 * 2.0**-92 < 1e-19)

    # ---- Abstract and introduction repeat main results
    a, b = M["HIVE Stages 1--3"], M["gpt-4o-mini judge"]
    say(f"reach an F1 of {a['f1']:.3f} (precision {a['p']:.3f}, recall {a['r']:.3f})")
    say(f"judge alone reaches {b['f1']:.3f}, and combining it with a high-confidence local override \\emph{{lowers}} F1 to {gb['f1']:.3f}")

    print(f"\n{n_checks} checks, {len(failures)} failed")
    for f in failures:
        print("  FAIL", f[:260])
    if "--uncovered" in sys.argv:
        body = FLAT[FLAT.index(r"\begin{abstract}"):FLAT.index(r"\section*{Data and Code")]
        off = FLAT.index(r"\begin{abstract}")
        print("\nNumbers not covered by a check:")
        last = -100
        for m in re.finditer(r"(?<![\w{.])\d[\d.,{}]*", body):
            s = m.start() + off
            if any(x <= s < z for x, z in covered) or s - last < 60:
                continue
            ctx = FLAT[max(0, s - 50):s + 40]
            if re.search(r"\\(node|draw|cite|includegraphics|cmidrule|label|ref)|minimum|width=|mm", ctx):
                continue
            last = s
            print("  ...", ctx)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
