# Results

| File | Contents | Produced by |
|---|---|---|
| `verified_metrics.json` | Every headline number, recomputed from per-sample files | `scripts/recompute_paper_metrics.py` |
| `data_source_check.json` | Origin of the two local CSV sources; effect of labelling 23 role-play prompts benign | `scripts/check_data_sources.py` |
| `EVALUATION_SUMMARY.md` | Readable summary of the above | written from `verified_metrics.json` |
| `full_pipeline_per_sample_*.csv` | Per-prompt decisions for each Stage 4 judge | `scripts/full_pipeline_evaluation.py` |
| `sentinel_per_sample.csv`, `baseline_*_per_sample.csv` | Per-prompt decisions of external classifiers | `scripts/sentinel_baseline_evaluation.py`, `scripts/baseline_evaluation.py` |
| `experiment_heldout_seeding.json` | Stage 2 with memory that never saw the evaluated prompts | `scripts/experiment_heldout_seeding.py` |
| `experiment_operating_points*` | Gate threshold sweep on recorded judge decisions | `scripts/experiment_operating_points.py` |
| `experiment_stage3_e2e*` | Honey-token leakage from live models | `scripts/experiment_stage3_e2e_*.py` |
| `stage3_honey_token_eval.json` | Obfuscated tokens, 100 per type | `scripts/stage3_honey_token_eval.py` |
| `tuner_history.json`, `self_tuner_analysis.json` | Self-tuner simulation | `scripts/self_tuner_analysis.py` |
| `*.png` | Paper figures | `scripts/regenerate_roc_pr.py` |
| `experiment_stage3_fpr_full_benign.json`, `experiment_benign_fp_stratified_summary.txt` | False alarms of token matching on benign text | script of the same name |
| `experiment_revision_stage3_expanded.json` | Transformed and combined token encodings | `scripts/experiment_revision_stage3_expanded.py` |
| `experiment_judge_adversarial*` | 30 attacks aimed at the judge | `scripts/experiment_judge_adversarial.py` |
| `experiment_multiturn*` | 10 multi-turn scenarios | `scripts/experiment_multiturn.py` |
| `fusion_analysis_results.json` | Combining HIVE with Sentinel | `scripts/fusion_analysis.py` |

`full_pipeline_per_sample.csv` is an earlier gpt-4o-mini run. The paper uses the
`_gpt-4o-mini` file. AUC values stored inside `full_pipeline_*.json` were computed from raw judge
confidence and are wrong; use `verified_metrics.json`.

Development records that the paper does not use: `baseline_comparison.json`, `experiment_gated_thresholds*`,
`experiment_obfuscation_with_rot13.json`, `experiment_revision_cmin_sweep.json`, `full_evaluation_report.json`,
`mismatches.csv`, `pipeline_improvement_analysis.json`, `test_simulated_leaks_postfix_summary.txt`, and
`paper_results_summary.txt`. The last one summarizes 70 demo prompts, for which no per-prompt records were kept.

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
