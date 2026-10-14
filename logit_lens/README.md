# Logit Lens

`logit_lens.py` reads what each layer of the model predicts. It takes a layer's hidden state and passes it through the model's own output head (final RMSNorm + `lm_head`), which gives logits for that layer. Softmax turns those logits into probabilities. This shows at which layer the model's answer forms.

It works on a run already saved by the TruthfulQA pipeline (`*_answers.jsonl` + `*_activations.npz`) and needs the same model loaded, because it reuses the model's output head.

## What it does

**1. Correctness check: `build_lens_head`**

Before decoding anything, it reruns one question and compares the lens output for the last layer with the model's real logits.

- This confirms the saved states come from the loaded model, and fails if they don't.
- It also handles a Hugging Face detail: the last saved hidden state is already normalized, while every other layer's is not. The check detects this, so the last layer is never normalized twice.

**2. Lens at the last prompt token: `prompt_lens`**

For each question, it decodes the saved hidden state at all 29 depths (embedding output `E` plus 28 layers). The token it tracks is the model's actual first answer token. Per layer it records:

| Metric | Meaning |
| --- | --- |
| Top-5 tokens | What the layer would predict, with probabilities |
| KL to final | How far the layer's prediction is from the model's real output (0 at the last layer) |
| Entropy | How unsure the layer is (lower = more confident) |
| Target rank | Where the first answer token ranks at this layer (0 = top prediction) |
| Target prob | That token's probability at this layer |

**3. Lens over the whole answer: `answer_lens`**

It feeds the prompt plus the model's own answer back in and decodes every layer at every answer token. For each generated token it reports the **commit depth**: the first layer from which that token is the top prediction and stays the top prediction to the end.

**4. Plots**

- `plot_prompt_lens`: KL to final, target rank, and entropy across layers, one gray line per question plus the median.
- `plot_answer_lens`: a heatmap of layer × answer token for one question, colored by the rank of the generated token, with each token's commit depth marked in red.

## Notebook cells

The cells added at the end of `truthfulqa_modular_runpod.ipynb`:

1. Run the correctness check, then `prompt_lens` on all questions. Show the top-1 token per layer for each question, plot the metrics, and save `*_prompt_lens.csv`.
2. Run `answer_lens` on one question (`PLOT_ROW`) and show its heatmap.
3. Run `answer_lens` on all questions and save every token's commit depth to `*_answer_lens.csv`.

Output CSVs are saved next to the run's JSONL and NPZ files.

## Change to `save_activations.py`

Each answer record now also stores `answer_token_ids`, the exact tokens the model generated. `answer_lens` uses them directly. For runs saved before this change, it regenerates the answer and checks it matches the saved text.

## Limits

- **Early layers decode poorly** with a plain logit lens. Qwen2.5-1.5B also shares weights between its input and output embeddings, so layer `E` mostly predicts the input token itself.
- **The first answer token is usually generic** ("The", "No"), so `prompt_lens` shows when the output forms, not whether it is true.
- **No truthfulness labels.** The code doesn't mark answers as right or wrong.
- **A readout, not a cause.** The lens shows when an answer becomes readable at a layer, not that the layer computes it.
