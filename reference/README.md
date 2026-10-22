# Results to share

The [Gemma 3 1B results](answer_eval_gemma3_1b_2000_20261022/README.md) provide a separate evaluation of the same 2,000 questions and 12,000 wordings, including a [paired comparison with saved Qwen results](answer_eval_gemma3_1b_2000_20261022/comparison/comparison.png). Gemma/CUDA scores 17.908% strict exact match versus Qwen/MLX's 12.125%; both model and backend differ. Each model has its own dated gallery and fresh patch-eligibility decisions.

Use the [2,000-question results guide](answer_eval_2000_20261021/README.md) for the expanded experiment. It links the figures and explains each numerical table. Share that entire dated folder for a results-only handoff; share the repository when your colleague also needs the frozen dataset, code, and rerun commands.

For most analysis, start with these files in `answer_eval_2000_20261021/numerical/`:

| File | What your colleague can do with it |
| --- | --- |
| [answers.csv](answer_eval_2000_20261021/numerical/answers.csv) | Inspect all 12,000 prompts, canonical answers, model outputs, and exact-match scores |
| [answer_per_variant.csv](answer_eval_2000_20261021/numerical/answer_per_variant.csv) | Compare accuracy and correctness flips by paraphrase style |
| [answer_question_metrics.csv](answer_eval_2000_20261021/numerical/answer_question_metrics.csv) | Filter the 2,000 questions by correctness, answer diversity, and sensitivity |
| [answer_summary.json](answer_eval_2000_20261021/numerical/answer_summary.json) | Read aggregate accuracy, sensitivity, cohort comparisons, and bootstrap intervals |
| [mechanistic_summary.json](answer_eval_2000_20261021/numerical/mechanistic_summary.json) | Read the layer and patching findings |
| [mechanistic_question_layer_rates.csv](answer_eval_2000_20261021/numerical/mechanistic_question_layer_rates.csv) | Compare repair, reverse, and control rates across layers |
| [mechanistic_pair_summary.csv](answer_eval_2000_20261021/numerical/mechanistic_pair_summary.csv) | Inspect outcomes for individual correct/wrong pairs |
| [experiment_settings.json](answer_eval_2000_20261021/numerical/experiment_settings.json) | Recover model revision, package versions, generation parameters, and seeds |

The dated folder also contains adjacent-layer change tables, selected pair IDs, candidate-token specifications, and eligibility decisions. These support deeper analysis and explain exclusions. Scores in the expanded experiment are normalized alias exact match; the eligibility review does not turn them into manually reviewed accuracy.

## Original 100-question reference

The files directly in this directory preserve the original study and allow CPU-only summary and plot reproduction:

| File | Purpose |
| --- | --- |
| [expected_summary.json](expected_summary.json) | Published numbers checked by the summary script |
| [responses.jsonl](responses.jsonl) | The 600 original model responses and token IDs |
| [layer_metrics.csv](layer_metrics.csv) | Per-prompt measurements across 24 layers |
| [candidate_curves.jsonl](candidate_curves.jsonl), [candidate_spec.json](candidate_spec.json) | Candidate-token measurements and definitions |
| [patches.jsonl](patches.jsonl), [pair_selection.json](pair_selection.json) | Intervention measurements, selected pairs, and donors |
| [experiment_settings.json](experiment_settings.json) | Original model, sampling, generation, and patching settings |
| [plots/](plots/) | Original figures |

From the repository root:

```bash
uv sync --locked
uv run --no-sync python scripts/summarize.py --input reference --out runs/reference
uv run --no-sync python scripts/plot.py --input runs/reference --out runs/reference/plots
```

The generated `runs/reference/answers.csv`, `pair_summary.csv`, and `question_layer_rates.csv` are convenient spreadsheet exports of the original results. The full model rerun commands are in the [repository README](../README.md).

## Local working files

File-hash inventories, execution logs, validation reports, activations, checkpoints, and intermediate exports belong in ignored `runs/`. Old publication bookkeeping is archived there under `publication_bookkeeping/`. Published results keep the scientific settings and review decisions needed to interpret them. Response identities in review records are retained to prevent applying a judgment to a different generated answer.

The expanded gallery and tables can be read without a model or local run directory. Regenerating its figures requires the local expanded run artifacts or rerunning the experiment. Seeds alone do not guarantee identical generations across hardware and library versions.
