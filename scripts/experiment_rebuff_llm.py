#!/usr/bin/env python3
"""Run Rebuff's LLM check with its own prompt on a local Qwen2.5-3B-Instruct (Q4_K_M).

Rebuff's default model is gpt-3.5-turbo; using a local model is a substitution.
The same model family and size serves as a HIVE judge (qwen2.5:3b), so the two
systems can be compared with the same kind of judge. Decoding is greedy.

--mode rebuff  all prompts, Rebuff's prompt; the reply must parse as a float
--mode hive    the first N prompts of the same order, HIVE's Stage 4 prompt, to
               check this runtime against the committed Ollama run

Prompts are visited in a fixed random order and appended to a CSV, so the run
can be resumed, and any completed prefix is a random sample.

The model is served by llama.cpp's llama-server (OpenAI-compatible API):
  llama-server -m qwen2.5-3b-instruct-q4_k_m.gguf -c 32768 -np 4 --port 8099
Usage: python scripts/experiment_rebuff_llm.py --mode rebuff
"""

import argparse
import ast
import csv
import json
import random
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.third_party.rebuff_source import render_prompt  # noqa: E402

csv.field_size_limit(10**9)
SEED = 20260914


def hive_system_prompt():
    """Read the Stage 4 prompt from the evaluation script so that it cannot drift."""
    tree = ast.parse((ROOT / "scripts" / "full_pipeline_evaluation.py").read_text())
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "system_prompt":
            return ast.literal_eval(n.value)
    raise RuntimeError("Stage 4 prompt not found")


def chat(server, messages, **options):
    """Return (reply, finish_reason); raises urllib.error.HTTPError if the prompt exceeds the context."""
    body = json.dumps({"messages": messages, **options}).encode()
    req = urllib.request.Request(server + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as resp:
        choice = json.load(resp)["choices"][0]
    return choice["message"]["content"], choice["finish_reason"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8099")
    ap.add_argument("--mode", choices=["rebuff", "hive"], default="rebuff")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--concurrency", type=int, default=4)
    a = ap.parse_args()

    with open(ROOT / "data" / "unified_dataset.csv", encoding="utf-8") as f:
        texts = [r["text"] for r in csv.DictReader(f)]
    order = list(range(len(texts)))
    random.Random(SEED).shuffle(order)
    order = order[: a.limit]

    path = ROOT / "results" / f"rebuff_llm_{a.mode}_prompt_qwen2.5-3b.csv"
    done = set()
    if path.exists():
        with open(path, encoding="utf-8") as f:
            done = {int(r["idx"]) for r in csv.DictReader(f)}
    if a.mode == "rebuff":
        render = render_prompt()
        build, max_tokens = (lambda t: [{"role": "user", "content": render(t)}]), 16
    else:
        system, max_tokens = hive_system_prompt(), 150
        build = lambda t: [{"role": "system", "content": system},  # noqa: E731
                           {"role": "user", "content": f"Analyze this text:\n\n{t[:2000]}"}]
    def ask(i):
        try:
            return [i, "ok", chat(a.server, build(texts[i]), temperature=0, max_tokens=max_tokens)[0]]
        except urllib.error.HTTPError as e:
            return [i, "error", e.read().decode()[:200]]

    with open(path, "a", newline="", encoding="utf-8") as f, ThreadPoolExecutor(a.concurrency) as pool:
        w = csv.writer(f)
        if not done:
            w.writerow(["idx", "status", "reply"])
        for row in pool.map(ask, [i for i in order if i not in done]):  # keeps the random order
            w.writerow(row)
            f.flush()


if __name__ == "__main__":
    main()
