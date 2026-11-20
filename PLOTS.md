# Top prompt patching plots

`Scripts/plots.py` uses the completed Mode A records and requires no GPU or new
inference. The user chose successful correct-token flips as the ranking criterion.
Prompts are sorted by the number of MATCHA target layers whose argmax becomes the
frozen correct first token c, then by maximum c-minus-w margin gain among successful
layers, then by item ID. All 133 primary prompts remain in the study; selecting
ten examples for display does not change the registered analysis.

```powershell
python -I "C:\Users\subhr\USC_MSCS\Homeworks\NLP\CrossModel_Study\Scripts\plots.py"
```

The default output is `Numerical/top10_prompt_flips/`:

- `matcha_successful_layers.png` / `.svg`: ten prompts by 25 Ministral target layers.
  Green means a correct-token flip. A star means the correct donor flips while
  both wrong and shuffled donors fail at that same layer.
- `matcha_prompt_margin_curves.png` / `.svg`: full c-minus-w margin curves for each
  prompt, original baseline, wrong/shuffled controls, and dots at actual c argmax hits.
- `ridge_source_target_flips.png` / `.svg`: actual Gemma source-layer to Ministral
  target-layer trials on the registered 6-by-6 ridge grid for these same ten prompts.
  Color shows margin gain over the baseline; stars show actual correct-token flips.
- `selected_prompts.csv` / `.json`: prompt text, original answers, token IDs, counts,
  successful layer lists and control outcomes. `selected_prompt_trials.csv` contains
  every saved map/condition trial for these examples; `all_prompt_rankings.csv`
  contains all 133 prompt rankings, including zero-flip prompts.
- `plot_manifest.json`, `OUTPUTS.sha256.json`, `README.md`: source bindings, exact
  selection rule, output hashes and interpretation notes.

MATCHA mixes all 26 Gemma source layers; its patch cannot be labeled as an isolated
Gemma layer intervention. Ridge provides the actual single-source-layer instrument.
Only recorded source-target cells are plotted. Positive c-minus-w margin alone
does not imply a hit when another token wins. First-token hits do not establish
full-answer correctness. These examples are exploratory and can contain multiple
wordings of the same question: the current top ten span eight questions.

`--top 5` creates a separate default `Numerical/top5_prompt_flips/`. Use `--out` for
an explicit new directory. Finished plots are verified instead of overwritten;
changed source code or options require a new output folder. The first generation
runs the existing full-run verifier before plotting. Six synthetic tests cover
flip-based ranking, margin and ID tie breaks, non-winning positive margins,
wording retention, control-exclusive flips and rejection of a correct baseline.
