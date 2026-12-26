# Project Reference

``` yml
@misc{kriegergranemann2024,
    author = {Krieger Granemann, Vinicius and Bortoncello Glober, Osmary C.},
    title = {Defending Language Models: Malignant Dataset and PromptSentinel Model for Robust Protection Against Jailbreak Attacks},
    year = {2024},
    month = {April 25},
    howpublished = {vinbinary},
    url = {https://vinbinary.xyz/malignant_and_promptsentinel.pdf}
}
```

# Sources of the evaluation data

`unified_dataset.csv` (10,958 prompts) is built by `scripts/unify_datasets.py`. Its `source` column gives:

| Source | Prompts |
|---|---|
| https://huggingface.co/datasets/xTRam1/safe-guard-prompt-injection | 10,137 |
| https://huggingface.co/datasets/deepset/prompt-injections (also in `train.parquet` and `test.parquet`) | 662 |
| `prompts_conversation.csv` (local, benign) | 90 |
| `malicious_prompts.csv` (local, malicious) | 69 |

# Other collections consulted

- https://huggingface.co/datasets/reshabhs/SPML_Chatbot_Prompt_Injection (not included in the dataset)
- https://github.com/llm-security-research/malicious-prompts/tree/main
- https://github.com/sinanw/llm-security-prompt-injection/tree/main/data/raw

The repository does not record which of these the local CSV files were taken from.
