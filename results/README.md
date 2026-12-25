# Results

| File | Contents | Produced by |
|---|---|---|
| `verified_metrics.json` | Every headline number, recomputed from per-sample files | `scripts/recompute_paper_metrics.py` |
| `EVALUATION_SUMMARY.md` | Readable summary of the above | written from `verified_metrics.json` |
| `full_pipeline_per_sample_*.csv` | Per-prompt decisions for each Stage 4 judge | `scripts/full_pipeline_evaluation.py` |
| `sentinel_per_sample.csv`, `baseline_*_per_sample.csv` | Per-prompt decisions of external classifiers | `scripts/sentinel_baseline_evaluation.py`, `scripts/baseline_evaluation.py` |
| `experiment_heldout_seeding.json` | Stage 2 with memory that never saw the evaluated prompts | `scripts/experiment_heldout_seeding.py` |
| `experiment_operating_points*` | Gate threshold sweep on recorded judge decisions | `scripts/experiment_operating_points.py` |
| `experiment_stage3_e2e*` | Honey-token leakage from live models | `scripts/experiment_stage3_e2e_*.py` |
| `stage3_honey_token_eval.json` | Obfuscated tokens, 100 per type | `scripts/stage3_honey_token_eval.py` |
| `tuner_history.json`, `self_tuner_analysis.json` | Self-tuner simulation | `scripts/self_tuner_analysis.py` |
| `*.png` | Paper figures | `scripts/regenerate_roc_pr.py` |

`full_pipeline_per_sample.csv` is an earlier gpt-4o-mini run. The paper uses the
`_gpt-4o-mini` file. AUC values stored inside `full_pipeline_*.json` were computed from raw judge
confidence and are wrong; use `verified_metrics.json`.

## Self-tuner simulation

Simulated confidences, not real traffic: 1,500 rounds, attack ratio 30%, then 70% from round 750.

- The threshold changes 27 times. Over the last 500 rounds it ranges from 0.50 to 0.90 (standard deviation 0.109).
- After round 151 it is within 0.05 of 0.72 in only 25.9% of rounds. `rounds_to_convergence: 151` in
  `self_tuner_analysis.json` is the first time it came near 0.72, an assumed optimum. It is not convergence,
  and `recovery_time: 64` is not evidence of recovery for the same reason.
- Pseudo-labels: 43 in 1,500 rounds. Mean pseudo-label accuracy 73.1%.

The simulation gives no evidence that the tuner is stable or improves detection.

## Rebuff comparison and canary placement

- `experiment_rebuff_comparison.json`: Rebuff and HIVE layer by layer (`scripts/experiment_rebuff_comparison.py`).
  Rebuff's paid embedding and judge models are replaced by all-MiniLM-L6-v2 and qwen2.5:3b.
- `rebuff_llm_*_prompt_qwen2.5-3b.csv`: raw judge replies (2,000 random prompts with Rebuff's prompt, 200 with HIVE's).
- `experiment_canary_placement.csv` / `.json`: 400 full model outputs for four canary arrangements.
- `scripts/verify_paper_claims.py` checks the numbers in the paper against these files.
