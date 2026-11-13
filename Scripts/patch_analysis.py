"""Analyse a patching run (patch.py output). Standard library only; runs on the laptop.

Inputs: <run>/pairs.jsonl (default Runs/patching/all), Numerical/pair_selection.json,
        Numerical/split.json (optional: adds a tuning-half peak, the causal-layer rule).
Only reproduced pairs are used.

1. Adjacent jump per pair and condition: margin after patching at L minus margin after patching at
   L-1, for steps 1->2 .. 24->25 (the endpoint 26 is excluded, as in the Gemma table). Mean within
   question, then equal weight across questions.
   -> Numerical/mechanistic_adjacent_question_means.csv (same schema as the Gemma file:
      question_id, condition, previous_layer, layer, mean_margin_jump), written only for a run that
      covers every pair in pair_selection.json. Never overwrites different content.
   Peaks: repair = largest mean jump, reverse = most negative; ties -> the higher layer.
2. Hit rates over the nonterminal layers 1..25, question-balanced (mean over the question's pairs and
   layers, then over questions), per condition and per layer. Controls, as paired differences with
   a question bootstrap (2,000 draws, seed 42, analysis.py's resamples):
     repair - unrelated_wrong        reverse - unrelated_correct
   No-op hit rates must be 1.0 (checked).
Output: <run>/analysis.json, printed summary.
  python Scripts/patch_analysis.py                    # main run
  python Scripts/patch_analysis.py --out Runs/patching/pilot10
"""
import csv
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis import percentile_ci, resamples  # noqa: E402
from config import parse_config  # noqa: E402

CONDITIONS = ["repair", "reverse", "noop_wrong", "noop_correct", "unrelated_wrong", "unrelated_correct"]
CONTROLS = [("repair", "unrelated_wrong"), ("reverse", "unrelated_correct")]


def require(condition, message):
    if not condition:
        raise SystemExit("ERROR: " + message)


def mean(xs):
    return sum(xs) / len(xs)


def write_new(path, text):
    path = Path(path)
    if path.exists():
        require(path.read_bytes() == text.encode("utf-8"), f"{path} exists with different content; not overwriting.")
        print(f"{path.name}: unchanged")
        return
    tmp = Path(str(path) + ".tmp")
    tmp.write_bytes(text.encode("utf-8"))
    tmp.replace(path)
    print(f"{path.name}: written")


def step_means(by_q, cond, steps, questions=None):
    qs = [q for q in by_q if questions is None or q in questions]
    return {L: mean([by_q[q][cond][L] for q in qs]) for L in steps}, len(qs)


def peaks(curve):
    hi = max(curve, key=lambda L: (curve[L], L))
    lo = min(curve, key=lambda L: (curve[L], -L))
    return {"max_step": f"{hi - 1}->{hi}", "max_jump": curve[hi], "min_step": f"{lo - 1}->{lo}", "min_jump": curve[lo]}


def main():
    config = parse_config(["paths", "patch", "analysis"], description=__doc__)
    run = Path(config.out or config.runs / "patching" / "all")
    records = [json.loads(l) for l in (run / "pairs.jsonl").open(encoding="utf-8") if l.strip()]
    selection = json.loads((config.numerical / "pair_selection.json").read_text(encoding="utf-8"))
    kept = [r for r in records if r["reproduced"]]
    require(kept, "No reproduced pairs.")
    n_layers = len(kept[0]["conditions"]["repair"]["margin"])
    steps = list(range(2, n_layers))                  # L = 2..25 -> steps 1->2 .. 24->25
    nonterminal = range(n_layers - 1)                 # indices of layers 1..25

    pairs_by_q = defaultdict(list)
    for r in kept:
        pairs_by_q[r["question_id"]].append(r)
    jumps = {q: {c: {L: mean([p["conditions"][c]["margin"][L - 1] - p["conditions"][c]["margin"][L - 2] for p in ps])
                     for L in steps} for c in CONDITIONS} for q, ps in pairs_by_q.items()}
    hits = {q: {c: mean([p["conditions"][c]["hit"][i] for p in ps for i in nonterminal]) for c in CONDITIONS}
            for q, ps in pairs_by_q.items()}
    hits_by_layer = {c: [mean([mean([p["conditions"][c]["hit"][i] for p in ps]) for ps in pairs_by_q.values()])
                         for i in range(n_layers)] for c in CONDITIONS}
    for c in ("noop_wrong", "noop_correct"):
        require(all(hits[q][c] == 1.0 for q in hits), f"{c} hit rate is not 1.0: the no-op patch changed a top token.")

    questions = sorted(pairs_by_q)
    idx = resamples(questions, config.draws)
    controls = {}
    for a, b in CONTROLS:
        diff = [hits[q][a] - hits[q][b] for q in questions]
        est = [mean([diff[i] for i in draw]) for draw in idx]
        lo, hi = percentile_ci(est)
        controls[f"{a} - {b}"] = {"estimate": mean(diff), "ci95": [lo, hi], "share_resamples_above_0": sum(e > 0 for e in est) / len(est)}

    curves = {c: step_means(jumps, c, steps)[0] for c in CONDITIONS}
    result = {"run": str(run), "n_pairs": len(records), "n_reproduced": len(kept), "n_questions": len(questions),
              "complete_selection": len(records) == selection["n_pairs"],
              "peaks_all_questions": {c: peaks(curves[c]) for c in ("repair", "reverse", "unrelated_wrong", "unrelated_correct")},
              "mean_adjacent_jump_by_step": {c: {f"{L - 1}->{L}": v for L, v in curves[c].items()} for c in CONDITIONS},
              "hit_rate_nonterminal_question_balanced": {c: mean([hits[q][c] for q in questions]) for c in CONDITIONS},
              "hit_rate_by_layer_question_balanced": {c: {str(i + 1): v for i, v in enumerate(hits_by_layer[c])} for c in CONDITIONS},
              "controls": controls, "bootstrap": {"draws": config.draws, "seed": 42, "unit": "question"}}
    if config.split_file.is_file():
        split = json.loads(config.split_file.read_text(encoding="utf-8"))
        tuning = set(split["tuning"])
        curve, n = step_means(jumps, "repair", steps, tuning)
        if n:
            pk = peaks(curve)
            result["tuning_repair_peak"] = {**pk, "n_questions": n, "causal_contrast_layer_M": int(pk["max_step"].split("->")[1]) - 1}

    if result["complete_selection"]:
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(["question_id", "condition", "previous_layer", "layer", "mean_margin_jump"])
        for q in questions:
            for c in CONDITIONS:
                for L in steps:
                    w.writerow([q, c, L - 1, L, repr(jumps[q][c][L])])
        write_new(config.numerical / "mechanistic_adjacent_question_means.csv", buf.getvalue())
    else:
        print("Run does not cover every selected pair: mechanistic_adjacent_question_means.csv not written.")
    (run / "analysis.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")

    print(f"{len(kept)}/{len(records)} reproduced pairs, {len(questions)} questions")
    for c, pk in result["peaks_all_questions"].items():
        print(f"  {c:18} max {pk['max_step']:>6} {pk['max_jump']:+.3f}   min {pk['min_step']:>6} {pk['min_jump']:+.3f}")
    for c, v in result["hit_rate_nonterminal_question_balanced"].items():
        print(f"  hit rate L1-{n_layers - 1} {c:18} {v:.3f}")
    for name, v in controls.items():
        print(f"  {name}: {v['estimate']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")
    if "tuning_repair_peak" in result:
        t = result["tuning_repair_peak"]
        print(f"  tuning repair peak {t['max_step']} ({t['max_jump']:+.3f}, {t['n_questions']} questions) -> M = {t['causal_contrast_layer_M']}")


if __name__ == "__main__":
    main()
