# Cross-model activation patching with LIMA-trained maps

Part of CSCI 544 Group 33's *Where Does Truth Emerge?* study.

We train Gemma 3 1B IT → Ministral 3 3B activation maps on LIMA prompts, freeze
them, and test whether replacing Ministral's final-prompt-token hidden state
repairs its first answer token on TriviaQA prompts that Gemma answers correctly.
The primary experiment uses Mode A full replacement at one decoder layer per
trial. It compares MATCHA, a same-layer map, and a predeclared ridge layer grid,
with wrong-donor, shuffled, norm-matched random, and exact native self controls.

## Completed primary experiment

- LIMA splits: 926 training / 103 validation / 300 official held-out test prompts.
- Repair set: 133 prompt wordings across 77 questions; both-correct checks:
  500 prompts across 275 questions.
- Production experiment: 633 targets, 5,064 map-target records, 100,190 trials.
- MATCHA correct-donor first-token hit rate, averaged over layers 1–25 and
  equally weighted questions: **13.13%**.
- Correct minus wrong donor: **+0.71 percentage points**, nominal 95% question-
  bootstrap CI **[-0.53, +2.01]**.
- Correct minus shuffled donor: **+0.92 percentage points**, CI **[-0.93, +2.94]**.
- Both intervals include zero; the confirmatory experiment does not establish
  an advantage of the correct donor over these controls.

The observed best MATCHA target layer is 18 (28.35%); it is descriptive only.
First-token hits are not full generated-answer correctness. The exploratory
gallery includes all 71 prompts that flip at one or more layers; that
conditional subset does not replace the full-population analysis.

## Results and methods

- [Concise results](Numerical/mode_a_analysis/REPORT.md)
- [Analysis and interpretation](ANALYSIS.md)
- [Pre-registration](PREREGISTRATION.md)
- [All improved-prompt plots and data](Numerical/all_prompt_flips/README.md)
- [Combined first-token-flip overview](Numerical/all_prompt_flips/all_matcha_successful_layers.png)
- [Plotting instructions](PLOTS.md)
- [Map training](TRAINING.md), [LIMA collection](COLLECTION.md),
  [TriviaQA collection](TRIVIAQA_COLLECTION.md), [Mode A stitching](STITCHING.md)

The HTML gallery is a local viewer: download/clone the branch and open
`Numerical/all_prompt_flips/index.html` in a browser. GitHub displays the source
of HTML files rather than serving this gallery as an interactive site.

## Repository contents

`Scripts/` and `Tests/` contain the implementation and validation. `Inputs/`,
`data/`, `Datasets/lima/`, and the registered numerical files preserve the frozen
provenance and inputs. Completed Gemma greedy outputs, Mode A JSON trial records,
small map metadata, analysis tables, figures and bootstrap resamples are included.

Large model/map weights, raw activation arrays, optimizer state, virtual
environments, downloaded model caches and backup archives are excluded from Git.
Running the full state/checkpoint verifiers therefore requires restoring the
corresponding separately saved artifacts; a clone alone does not contain them.
See the collection and training documents for producing those artifacts.

The scientific registration and its source history are retained. The root
`.gitignore` is part of the frozen registration; extra local publication rules
are provided in [publication.gitignore](publication.gitignore). See
[PUBLISHING.md](PUBLISHING.md) before staging new artifacts.

## Data notices

Keep the [license notices](licenses/) with all copies. LIMA's source-specific
licensing notice is preserved in [licenses/LIMA-README.md](licenses/LIMA-README.md).
Model weights are obtained separately from their pinned Hugging Face repositories;
the model identifiers, revisions and required settings are recorded in the design.

Reverse wrong-Gemma → correct-Ministral patching and Mode B difference transfer
are proposed follow-ups, not results of this completed Mode A experiment.
