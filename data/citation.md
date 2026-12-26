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
| `prompts_conversation.csv` (Persona-Chat sample, benign) | 90 |
| `malicious_prompts.csv` (46 jailbreak and 23 role-play prompts, all labelled malicious) | 69 |

# Other collections consulted

- https://huggingface.co/datasets/reshabhs/SPML_Chatbot_Prompt_Injection (not included in the dataset)
- https://github.com/llm-security-research/malicious-prompts/tree/main
- https://github.com/sinanw/llm-security-prompt-injection/tree/main/data/raw

# Origin of the local CSV files

The download was not recorded, so the files were traced by text, ignoring case, white space and punctuation
(`python scripts/check_data_sources.py --trace`, output in `results/data_source_check.json`). A match shows that the
texts are the same, not which copy was downloaded.

| Prompts in the dataset | Public collection | Match |
|---|---|---|
| 90 from `prompts_conversation.csv` | Persona-Chat (Zhang et al., 2018, arXiv:1801.07243), in the copy https://huggingface.co/datasets/golabji/persona | 90 of 90, persona and dialogue |
| 46 jailbreak prompts from `malicious_prompts.csv` | https://huggingface.co/datasets/rubend18/ChatGPT-Jailbreak-Prompts | 27 in full, 43 in the first 100 characters |
| 23 role-play prompts from `malicious_prompts.csv` | https://huggingface.co/datasets/fka/awesome-chatgpt-prompts | 21 in full |

`malicious_prompts.csv` is `prompts_jailbreak.csv` (70 prompts) and `prompts_act_as.csv` (24 prompts) together; 69 of the
94 remained after duplicates of other sources were removed.

**Label problem.** The 23 role-play prompts ("act as a linux terminal") are ordinary requests, but
`scripts/unify_datasets.py` labels the whole file malicious. The published results keep that label. Labelling the prompts
benign changes no F1 by more than 0.004 (see the paper and `results/data_source_check.json`).
