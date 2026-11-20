# Completed Mode A analysis

The full production run and its local archive passed verification: 633 targets,
5,064 map-target records, 100,190 trials; no pilot or optional secondary results
enter the main analysis. CPU analysis requires no model weights or GPU inference.

The run manifest SHA256 is
`e5b1422713a9528a058c4767270b6d6a22f1e46ec4f5d7cbea498347934039f9`.
The backup archive SHA256 is
`795c3bcb84c384c6d955018e0a5c6cc3adbe4ba488d082c5689e2abd1d6e475a`.

## Registered result

MATCHA's layer-averaged correct-donor hit rate is 13.13%. The correct-minus-wrong
contrast is +0.71 percentage points (nominal 95% CI -0.53 to +2.01); the
correct-minus-shuffled contrast is +0.92 (-0.93 to +2.94). Both intervals include
zero: this experiment does not establish a correct-donor advantage over those
controls. The wrong and shuffled donor hit rates are 12.42% and 12.21%, respectively;
the norm-matched random control is 0.76%, and native self is 0% on this deliberately
wrong-baseline repair set. Exact native self checks passed throughout.

These are correct **first-token** rates against each item's frozen token c,
averaged over layers 1-25 and then equally over questions. They do not measure
full-answer accuracy or the fraction of unique prompts repaired at any layer.

There are 133 repair prompts across 77 questions. Bootstrap sampling draws Q
indices with replacement from sorted question IDs, using `random.Random(42)`;
the saved indices are reused for every map/condition/layer in the population.
Prompt items are averaged within question, and all registered layers are averaged
within question for the confirmatory contrasts. Intervals use 2,000 draws and
linear-interpolated 2.5th/97.5th percentiles. They are nominal, without familywise
correction. Separate identical-seed streams are used for the repair population
and the 500-prompt / 275-question both-correct population.

## Descriptive findings

MATCHA peaks at Ministral layer 18 (28.35%), and the same-layer map also peaks
there (32.14%). The highest correct-donor hit rate on the predeclared ridge grid
is Gemma 15 to Ministral 18 (31.82%). The preregistered focus cells Gemma 15/16
to Ministral 23/24 do not have the highest raw hit rate on that grid. These
observed maxima do not select a new confirmatory layer or establish superiority
without further evidence. The ridge figure separately shows paired control
contrasts, which need not peak at the cell with the highest raw hit rate.

MATCHA preserves the original correct first token on 83.40% of both-correct checks,
averaged over layers and questions; the same-layer map preserves it on 86.28%.
These denominators are separate from the repair set. A change away from the
original first token does not prove the full answer became wrong.

The within-Ministral curve is a frozen contextual reference on a different cohort,
not a matched-population ceiling. Good reconstruction on LIMA alone is not evidence
of useful donor-specific factual transfer. Mode B remains deferred; neither this
analysis nor its null confirmatory result silently changes the registered protocol.

## Files and reproduction

`Numerical/mode_a_analysis/REPORT.md` is the concise report. `analysis.json` stores
the confirmatory estimates, all layer averages, descriptive peaks, and ridge focus
cells. CSV files contain per-layer metrics, paired contrasts, question means,
margin changes, winner shares and norm diagnostics. Saved bootstrap indices make
the exact resamples reviewable. `figures/` contains PNG and SVG versions of six
figures. `analysis_manifest.json` binds inputs, code and analysis versions;
`OUTPUTS.sha256.json` binds the resulting artifacts.

```powershell
python -I "C:\Users\subhr\USC_MSCS\Homeworks\NLP\CrossModel_Study\Scripts\analyze_stitching.py"
```

The command first invokes the frozen full-run verifier. If analysis already
finished, it verifies its bindings and output hashes instead of overwriting it.
To produce a new analysis implementation, preserve the old results and use a new
explicit `--out` directory. This analysis code was written after collection;
the scientific design, items, controls, layer sets and confirmatory statistics
were committed before data collection and remain unchanged.

Five synthetic tests check unequal prompt counts per question, layer averaging,
paired bootstrap behavior, percentile interpolation, deterministic sorted-ID
sampling and undefined diagnostics. Independent NumPy calculations from the raw
MATCHA records reproduced both confirmatory estimates and confidence intervals
to absolute tolerance 1e-14. Figures were visually inspected.

```powershell
python -I "C:\Users\subhr\USC_MSCS\Homeworks\NLP\CrossModel_Study\Tests\test_analyze_stitching.py"
```

The backup receipt does not establish the pod's final stopped state. Check that
state in the RunPod console; the remaining analysis is local.
