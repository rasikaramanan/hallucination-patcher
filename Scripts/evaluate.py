"""Choose layers from the tuning runs, then compare the final runs against your own greedy.

  python Scripts/evaluate.py --stage select              # after the tuning sweep and lens_rise.py
  python Scripts/evaluate.py --stage compare --set test   # after the test runs (also: always_correct, ...)

select  Reads every Runs/dola-fixed-L<2..25>/tuning and Runs/dola-dynamic-<bucket>/tuning run plus
        Runs/lens_rise/tuning/summary.json, applies the rules already written in
        Numerical/chosen_layers.json (fixed best: highest tuning exact match, ties -> higher layer;
        dynamic: highest tuning exact match, ties -> bucket closer to the final layer), and fills in
        the missing layers. Layers that are already filled in are frozen: a different result stops
        the script. Writes Runs/selection/tuning_sweep.csv.

compare For every complete run on the set, against your own greedy on the same prompts: exact match,
        net change in percentage points with a question-level bootstrap interval (all 6 wordings of
        a question resampled together; the same resamples for every arm), wrong->right and
        right->wrong counts, changed answers, answers at the 48-token limit, and the share of
        questions whose 6 wordings disagree. The reference run's answers (another GPU) are included
        as a row: that is the noise floor. Writes Runs/evaluation/<set>/comparison.csv and .json.

Your own greedy is the union of all Runs/greedy*/<set>/responses.jsonl files; overlapping prompts must
have identical tokens. Standard library only, so this runs on the pod or on the laptop.
"""
import csv
import json
import math
import random
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import parse_config  # noqa: E402

STYLES = ["original", "lexical", "syntactic", "formal", "conversational", "reordered"]
FIXED_LAYERS = range(2, 26)
SEED = 42


def fail(message):
    raise SystemExit("ERROR: " + message)


def key(row):
    return row["question_id"] + "__" + row["variant_id"]


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def set_keys(name, split):
    if name == "mixed":
        ids = split["tuning"] + split["test"] + split["test_only"]["mixed_unpatched"]
    elif name in ("tuning", "test"):
        ids = split[name]
    elif name in split["test_only"]:
        ids = split["test_only"][name]
    else:
        fail(f"Set {name} is not in split.json.")
    return [q + "__" + s for q in sorted(ids) for s in STYLES]


def load_run(folder, keys):
    """Rows of one complete run covering `keys`, or (None, reason)."""
    summary, responses = folder / "summary.json", folder / "responses.jsonl"
    if not summary.is_file() or not responses.is_file():
        return None, "missing"
    s = json.loads(summary.read_text(encoding="utf-8"))
    rows = {key(r): r for r in read_jsonl(responses)}
    if not s.get("complete") or not all(k in rows for k in keys):
        return None, f"incomplete ({len(rows)}/{len(keys)} prompts)"
    return rows, s


def own_greedy(runs):
    merged = {}
    for path in sorted(runs.glob("greedy*/*/responses.jsonl")):
        for r in read_jsonl(path):
            k = key(r)
            if k in merged and merged[k]["generated_token_ids"] != r["generated_token_ids"]:
                fail(f"Greedy runs disagree on {k} ({path}); they must come from the same pod.")
            merged[k] = r
    if not merged:
        fail(f"No greedy runs found under {runs}.")
    return merged


def paired_stats(arm, greedy, keys):
    a = [bool(arm[k]["strict_exact_match"]) for k in keys]
    g = [bool(greedy[k]["strict_exact_match"]) for k in keys]
    n = len(keys)
    return {"n_prompts": n, "exact_match": sum(a), "greedy_exact_match": sum(g),
            "delta_pp": 100 * (sum(a) - sum(g)) / n,
            "wrong_to_right": sum(x and not y for x, y in zip(a, g)),
            "right_to_wrong": sum(y and not x for x, y in zip(a, g)),
            "changed_answers": sum(arm[k]["generated_text"] != greedy[k]["generated_text"] for k in keys),
            "at_token_limit": sum(bool(arm[k]["at_token_limit"]) for k in keys)}


def bootstrap(arm, greedy, keys, draws):
    """Percentile interval for the exact-match difference (pp), resampling whole questions."""
    by_q = defaultdict(list)
    for k in keys:
        by_q[k.split("__")[0]].append(k)
    qs = sorted(by_q)
    diff = [sum(bool(arm[k]["strict_exact_match"]) - bool(greedy[k]["strict_exact_match"]) for k in by_q[q]) for q in qs]
    size = [len(by_q[q]) for q in qs]
    rng = random.Random(SEED)  # same resamples for every arm
    estimates = []
    for _ in range(draws):
        idx = [rng.randrange(len(qs)) for _ in qs]
        estimates.append(100 * sum(diff[i] for i in idx) / sum(size[i] for i in idx))
    estimates.sort()
    lo, hi = estimates[math.floor(0.025 * (draws - 1))], estimates[math.ceil(0.975 * (draws - 1))]
    return {"ci95_low_pp": lo, "ci95_high_pp": hi, "bootstrap_draws": draws}


def mixed_share(rows, keys):
    by_q = defaultdict(list)
    for k in keys:
        by_q[k.split("__")[0]].append(bool(rows[k]["strict_exact_match"]))
    return sum(0 < sum(v) < len(v) for v in by_q.values()) / len(by_q)


# ---------- select ----------

def select(config):
    split = json.loads(config.split_file.read_text(encoding="utf-8"))
    keys = set_keys("tuning", split)
    chosen_path = config.numerical / "chosen_layers.json"
    chosen = json.loads(chosen_path.read_text(encoding="utf-8"))
    greedy = own_greedy(config.runs)
    if not all(k in greedy for k in keys):
        fail("Your greedy runs do not cover all tuning prompts.")
    test_runs = [p.parent.name for p in config.runs.glob("*/test") if not p.parent.name.startswith("greedy")]
    if test_runs:
        print(f"WARNING: test runs already exist ({test_runs}); layer selection should come before any test run.")

    table, missing = [], []
    candidates = [("dola-fixed", L, f"dola-fixed-L{L}") for L in FIXED_LAYERS]
    candidates += [("dola-dynamic", b, f"dola-dynamic-{b}") for b in chosen["dynamic_bucket"]["candidates"]]
    for arm, setting, tag in candidates:
        rows, info = load_run(config.runs / tag / "tuning", keys)
        if rows is None:
            missing.append(f"{tag}: {info}")
            continue
        row = {"arm": arm, "setting": setting, "tag": tag, **paired_stats(rows, greedy, keys)}
        if "dola_steps" in info:
            steps = info["dola_steps"]
            row["steps_changed_share"] = steps["changed_vs_greedy_rule"] / steps["n_steps"]
            row["single_plausible_share"] = steps["single_plausible_token"] / steps["n_steps"]
            if arm == "dola-dynamic":
                row["layer_counts"] = json.dumps(steps["layer_counts"])
        table.append(row)
    fixed = [r for r in table if r["arm"] == "dola-fixed"]
    dynamic = [r for r in table if r["arm"] == "dola-dynamic"]
    if missing:
        fail("The rules choose among ALL candidates, so every tuning run must be complete. Not complete: "
             + "; ".join(missing) + ". Finish them (a fresh --out if a resume is refused), then rerun select. "
             "Nothing was written.")
    best_fixed = max(fixed, key=lambda r: (r["exact_match"], r["setting"]))
    best_bucket = max(dynamic, key=lambda r: (r["exact_match"], int(r["setting"].split("-")[0])))
    lens_path = config.runs / "lens_rise" / "tuning" / "summary.json"
    lens = json.loads(lens_path.read_text(encoding="utf-8")) if lens_path.is_file() else None

    found = {"fixed_best": ("layer", best_fixed["setting"]), "dynamic_bucket": ("bucket", best_bucket["setting"])}
    if lens and lens.get("chosen_layer") is not None:
        found["fixed_lens_rise"] = ("layer", lens["chosen_layer"])
    for role, (field, value) in found.items():
        old = chosen[role].get(field)
        if old is not None and old != value:
            fail(f"{role} is frozen at {old} in {chosen_path} but the tuning runs now give {value}. "
                 "Did a tuning run change? Do not overwrite a committed choice.")
        chosen[role][field] = value
    chosen["fixed_best"]["tuning_exact_match"] = best_fixed["exact_match"]
    chosen["dynamic_bucket"]["tuning_exact_match"] = best_bucket["exact_match"]
    if lens:
        chosen["fixed_lens_rise"].update({"peak_step": lens.get("peak_step"), "pairs_reproduced": lens.get("n_reproduced"),
                                          "pairs_total": lens.get("n_pairs"), "literal_check_layer": lens.get("literal_chosen_layer")})
    chosen["selection"] = {"date": date.today().isoformat(), "table": "Runs/selection/tuning_sweep.csv",
                           "tuning_greedy_exact_match": sum(bool(greedy[k]["strict_exact_match"]) for k in keys),
                           "tuning_prompts": len(keys), "missing_runs": missing}
    chosen_path.write_text(json.dumps(chosen, indent=2) + "\n", encoding="utf-8")
    write_csv(config.runs / "selection" / "tuning_sweep.csv", table)

    print(f"tuning: {len(keys)} prompts; your greedy exact match {chosen['selection']['tuning_greedy_exact_match']}")
    print(f"{'run':24} {'EM':>5} {'d_pp':>6} {'w->r':>5} {'r->w':>5} {'changed':>8} {'limit':>6}")
    for r in table:
        print(f"{r['tag']:24} {r['exact_match']:5d} {r['delta_pp']:+6.2f} {r['wrong_to_right']:5d} "
              f"{r['right_to_wrong']:5d} {r['changed_answers']:8d} {r['at_token_limit']:6d}")
    for m in missing:
        print("  missing:", m)
    print(f"fixed best -> layer {best_fixed['setting']} | dynamic -> bucket {best_bucket['setting']} | "
          f"fixed causal -> layer {chosen['fixed_causal']['layer']} | "
          f"lens-rise -> layer {chosen['fixed_lens_rise']['layer']}" + ("" if lens else " (run lens_rise.py first)"))
    print(f"Updated {chosen_path}. Commit it before any test run.")


# ---------- compare ----------

def compare(config):
    set_name = config.question_set or "test"
    split = json.loads(config.split_file.read_text(encoding="utf-8"))
    keys = set_keys(set_name, split)
    greedy = own_greedy(config.runs)
    if not all(k in greedy for k in keys):
        fail(f"Your greedy runs do not cover the {set_name} prompts; run --arm greedy --set {set_name} first.")
    chosen = json.loads((config.numerical / "chosen_layers.json").read_text(encoding="utf-8"))
    roles = defaultdict(list)
    for role, tag in [("fixed causal", f"dola-fixed-L{chosen['fixed_causal']['layer']}"),
                      ("fixed lens-rise", f"dola-fixed-L{chosen['fixed_lens_rise']['layer']}"),
                      ("fixed best", f"dola-fixed-L{chosen['fixed_best']['layer']}"),
                      ("dynamic", f"dola-dynamic-{chosen['dynamic_bucket']['bucket']}"),
                      ("random", f"dola-random-{chosen['random']['layer_range']}")]:
        roles[tag].append(role)

    rows, skipped = [], []
    not_runs = {"evaluation", "selection", "lens_rise", "logs", "env"}
    for folder in sorted(p for p in config.runs.glob(f"*/{set_name}")
                         if not p.parent.name.startswith(("greedy", "_")) and p.parent.name not in not_runs):
        run, info = load_run(folder, keys)
        if run is None:
            skipped.append(f"{folder.parent.name}: {info}")
            continue
        tag = folder.parent.name
        row = {"run": tag, "role": " + ".join(roles.get(tag, [])) or "extra", **paired_stats(run, greedy, keys),
               **bootstrap(run, greedy, keys, config.draws), "mixed_share": mixed_share(run, keys)}
        if "dola_steps" in info and tag.startswith("dola-dynamic"):
            row["layer_counts"] = json.dumps(info["dola_steps"]["layer_counts"])
        rows.append(row)
    if config.reference_answers.is_file():
        with config.reference_answers.open(newline="", encoding="utf-8") as f:
            ref = {key(r): {"strict_exact_match": r["strict_exact_match"] == "True", "generated_text": r["generated_text"],
                            "at_token_limit": r["at_token_limit"] == "True"} for r in csv.DictReader(f)}
        rows.append({"run": "reference greedy (other GPU)", "role": "noise floor", **paired_stats(ref, greedy, keys),
                     **bootstrap(ref, greedy, keys, config.draws), "mixed_share": mixed_share(ref, keys)})
    baseline = {"run": "your greedy", "role": "baseline", "n_prompts": len(keys),
                "exact_match": sum(bool(greedy[k]["strict_exact_match"]) for k in keys),
                "at_token_limit": sum(bool(greedy[k]["at_token_limit"]) for k in keys),
                "mixed_share": mixed_share(greedy, keys)}
    out = config.runs / "evaluation" / set_name
    write_csv(out / "comparison.csv", [baseline, *rows])
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(json.dumps({"set": set_name, "baseline": baseline, "runs": rows,
                                                     "skipped": skipped, "chosen_layers": chosen}, indent=2) + "\n",
                                         encoding="utf-8")
    print(f"{set_name}: {len(keys)} prompts, {len(keys) // 6} questions; your greedy {baseline['exact_match']} correct, "
          f"mixed share {baseline['mixed_share']:.3f}")
    print(f"{'run':30} {'role':28} {'EM':>5} {'d_pp':>7} {'95% CI':>17} {'w->r':>5} {'r->w':>5} {'chg':>5} {'limit':>5} {'mixed':>6}")
    for r in rows:
        ci = f"[{r['ci95_low_pp']:+.2f}, {r['ci95_high_pp']:+.2f}]"
        print(f"{r['run']:30} {r['role']:28} {r['exact_match']:5d} {r['delta_pp']:+7.2f} {ci:>17} {r['wrong_to_right']:5d} "
              f"{r['right_to_wrong']:5d} {r['changed_answers']:5d} {r['at_token_limit']:5d} {r['mixed_share']:6.3f}")
    for s in skipped:
        print("  skipped:", s)
    print(f"Wrote {out / 'comparison.csv'}")


def main():
    config = parse_config(["paths", "evaluate"], description=__doc__)
    if config.stage == "select":
        select(config)
    elif config.stage == "compare":
        compare(config)
    else:
        fail("Give --stage select or --stage compare.")


if __name__ == "__main__":
    main()
