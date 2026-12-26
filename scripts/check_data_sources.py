#!/usr/bin/env python3
"""Trace the two local CSV sources and measure the effect of their labels.

Part 1 (offline) splits the 69 rows of malicious_prompts.csv in the dataset into jailbreak and
role-play prompts and rescores every detector with the role-play prompts labelled benign.
Part 2 (--trace, needs network) compares the local prompts with public collections by text,
ignoring case, white space and punctuation. A match shows that the texts are the same. It does
not show which copy was downloaded.
Writes results/data_source_check.json. No detector or LLM is run.
Usage: python scripts/check_data_sources.py [--trace]
"""

import csv
import hashlib
import io
import json
import re
import sys
import urllib.request

import numpy as np

from recompute_paper_metrics import GATE, JUDGES, RESULTS, ROOT, gate, metrics, paired_f1_delta, read_csv

csv.field_size_limit(10**9)
OUT = RESULTS / "data_source_check.json"
HF = "https://huggingface.co/datasets/"
PERSONA = HF + "golabji/persona/resolve/main/personality.csv"
ACT_AS = HF + "fka/awesome-chatgpt-prompts/resolve/main/prompts.csv"
JAILBREAK = HF + "rubend18/ChatGPT-Jailbreak-Prompts/resolve/main/dataset.csv"


def norm(s):
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())


def local(name):
    with open(ROOT / "data" / name, encoding="utf-8", newline="") as f:
        return [r for r in csv.reader(f) if r]


def split_rows():
    data = read_csv(ROOT / "data" / "unified_dataset.csv")
    role = {norm(r[0]) for r in local("prompts_act_as.csv")}
    jail = {norm(r[0]) for r in local("prompts_jailbreak.csv")}
    keys = [norm(r["text"]) for r in data]
    mal = np.array([r["source"] == "malicious_prompts.csv" for r in data])
    is_role = mal & np.array([k in role for k in keys])
    is_jail = mal & np.array([k in jail for k in keys])
    assert not (is_role & is_jail).any() and ((is_role | is_jail) == mal).all()
    return data, keys, role, is_role, is_jail


def labels():
    data, keys, role, is_role, is_jail = split_rows()
    y = np.array([int(r["label"]) for r in data])
    y2 = np.where(is_role, 0, y)
    pub = [r for r, k in zip(data, keys) if k in role and r["source"].startswith("hf_")]
    preds, st1 = {}, None
    for j in JUDGES:
        rows = read_csv(RESULTS / f"full_pipeline_per_sample_{j}.csv")
        loc, conf, judge = (np.array([f(r[c]) for r in rows]) for f, c in ((int, "full_pred"), (float, "full_conf"), (int, "stage4_pred")))
        if j == "gpt-4o-mini":
            st1, ref = np.array([int(r["stage1_pred"]) for r in rows]), (loc, conf)
        preds[j] = (judge, gate(loc, conf, judge, GATE))
    for name, f, c in (("sentinel", "sentinel_per_sample.csv", "sentinel_pred"),
                       ("protectai_deberta_v3_v2", "baseline_protectai_per_sample.csv", "model_pred"),
                       ("prompt_guard_2_86m", "baseline_promptguard86m_per_sample.csv", "model_pred")):
        p = np.array([int(r[c]) for r in read_csv(RESULTS / f)])
        preds[name] = (p, gate(*ref, p, GATE))

    def row(p):
        return {"flagged_role_play": int(p[is_role].sum()), "flagged_jailbreak": int(p[is_jail].sum()),
                "f1_as_labelled": metrics(y, p)["f1"], "f1_role_play_benign": metrics(y2, p)["f1"]}
    out = {"stage1": row(st1), "stages_1_3": row(ref[0])}
    for name, (p, g) in preds.items():
        out[name] = {"alone": row(p), "gated": row(g), "gated_minus_alone_as_labelled": paired_f1_delta(y, g, p),
                     "gated_minus_alone_role_play_benign": paired_f1_delta(y2, g, p)}
    idx = {int(r["idx"]) for r in read_csv(RESULTS / "rebuff_llm_rebuff_prompt_qwen2.5-3b.csv")}
    return {"rows": int((is_role | is_jail).sum()), "jailbreak": int(is_jail.sum()), "role_play": int(is_role.sum()),
            "role_play_file_in_public_sources": {f"{s} label {v}": sum(r["source"] == s and r["label"] == v for r in pub)
                                                 for s, v in sorted({(r["source"], r["label"]) for r in pub})},
            "malicious_after_relabel": int(y2.sum()),
            "role_play_rows_in_rebuff_judge_sample": sum(i in idx for i in np.flatnonzero(is_role)), "detectors": out}


def fetch(url):
    raw = urllib.request.urlopen(url, timeout=120).read()
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8")))), hashlib.sha256(raw).hexdigest()


def trace():
    data, keys, _, is_role, is_jail = split_rows()
    role, jail = ([k for k, m in zip(keys, mask) if m] for mask in (is_role, is_jail))
    out = {}
    pub, sha = fetch(PERSONA)
    pairs = {(norm(r["Persona"]), norm(r["chat"])) for r in pub}
    conv = local("prompts_conversation.csv")
    out["prompts_conversation.csv"] = {"compared_with": PERSONA, "sha256": sha, "public_rows": len(pub), "rows": len(conv),
                                       "persona_and_dialogue_match": sum((norm(r[0]), norm(r[1])) in pairs for r in conv)}
    for name, mine, url, col in (("role_play", role, ACT_AS, "prompt"), ("jailbreak", jail, JAILBREAK, "Prompt")):
        pub, sha = fetch(url)
        texts = [norm(r[col]) for r in pub]
        out[name] = {"compared_with": url, "sha256": sha, "public_rows": len(pub), "rows": len(mine),
                     "whole_text_matches": sum(t in set(texts) for t in mine),
                     "first_100_characters_match": sum(any(t[:100] == p[:100] for p in texts) for t in mine)}
    return out


if __name__ == "__main__":
    old = json.loads(OUT.read_text()) if OUT.exists() else {}
    res = {"labels": labels(), "trace": trace() if "--trace" in sys.argv else old.get("trace")}
    OUT.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1))
