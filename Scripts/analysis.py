"""Post-test analysis: paired comparisons between arms, and whether layers explain DoLa's fixes.

Part A. Paired arm-vs-arm differences (test and always_correct)
  For every pair of arms: exact-match difference in percentage points on the same prompts, with a
  question-level bootstrap interval (all 6 wordings resampled together; identical resamples for every
  comparison), the share of resamples in which the first arm is ahead, and discordant prompt counts.
  The comparisons named in the plan are marked primary: causal vs random, causal vs lens-rise,
  causal vs best, causal vs dynamic, lens-rise vs random.

Part B. Layer analysis on the test half (arms with one layer per question: fixed 9, 15, 24, random)
  B1 question level  Split test questions by whether the question's peak step (L-1 -> L) lies after the
                     arm's layer M (L > M), for the lens-rise peak (Runs/lens_rise/test/per_question.json)
                     and the patching repair peak (Numerical/mechanistic_adjacent_question_means.csv).
                     Per group: fix rate of greedy-wrong prompts, break rate of greedy-right prompts,
                     net change; difference between groups with a bootstrap interval.
  B2 pair level      DoLa's choice between the pair's two tokens follows exactly from the logit lens:
                     score(c) - score(w) = margin_26 - margin_M (the log-softmax normalizers cancel), and a
                     token is plausible only if its final logit is within ln(alpha) of the top token's.
                     So in a pair's wrong run DoLa can prefer the correct token only if
                     margin_26 >= ln(alpha) and margin_26 > margin_M; in the correct run it can prefer the
                     wrong token only if margin_26 <= -ln(alpha) and margin_26 < margin_M.
                     For pairs without a shared prefix this is checked against DoLa's actual first token
                     (an exact consistency test), then related to whole-answer fixes and breaks.

Inputs are the downloaded Runs/ and Numerical/ files; standard library only.
  python Scripts/analysis.py
Output: Runs/analysis/paired_<set>.csv, layer_questions.csv, layer_pairs.csv, analysis.json
"""
import csv
import itertools
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import parse_config  # noqa: E402

STYLES = ["original", "lexical", "syntactic", "formal", "conversational", "reordered"]
SEED = 42
PRIMARY = [("fixed causal", "random"), ("fixed causal", "fixed lens-rise"), ("fixed causal", "fixed best"),
           ("fixed causal", "dynamic"), ("fixed lens-rise", "random")]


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
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def set_keys(name, split):
    ids = split[name] if name in ("tuning", "test") else split["test_only"][name]
    return [q + "__" + s for q in sorted(ids) for s in STYLES]


def load_run(runs, tag, set_name, keys):
    path = runs / tag / set_name / "responses.jsonl"
    if not path.is_file():
        fail(f"Missing {path}")
    rows = {key(r): r for r in read_jsonl(path)}
    if not all(k in rows for k in keys):
        fail(f"{path} does not cover the {set_name} set.")
    return rows


def own_greedy(runs):
    merged = {}
    for path in sorted(runs.glob("greedy*/*/responses.jsonl")):
        for r in read_jsonl(path):
            if key(r) in merged and merged[key(r)]["generated_token_ids"] != r["generated_token_ids"]:
                fail(f"Greedy runs disagree on {key(r)}.")
            merged[key(r)] = r
    return merged


def percentile_ci(values):
    values = sorted(values)
    n = len(values)
    return values[math.floor(0.025 * (n - 1))], values[math.ceil(0.975 * (n - 1))]


def resamples(questions, draws):
    rng = random.Random(SEED)
    return [[rng.randrange(len(questions)) for _ in questions] for _ in range(draws)]


# ---------- Part A ----------

def paired(arms, keys, draws):
    qs = sorted({k.split("__")[0] for k in keys})
    by_q = defaultdict(list)
    for k in keys:
        by_q[k.split("__")[0]].append(k)
    idx = resamples(qs, draws)
    rows = []
    for a, b in itertools.combinations(arms, 2):
        if (b, a) in PRIMARY:
            a, b = b, a
        A, B = arms[a], arms[b]
        d = [sum(bool(A[k]["strict_exact_match"]) - bool(B[k]["strict_exact_match"]) for k in by_q[q]) for q in qs]
        size = [len(by_q[q]) for q in qs]
        est = [100 * sum(d[i] for i in s) / sum(size[i] for i in s) for s in idx]
        lo, hi = percentile_ci(est)
        rows.append({"arm_a": a, "arm_b": b, "primary": (a, b) in PRIMARY,
                     "a_correct": sum(bool(A[k]["strict_exact_match"]) for k in keys),
                     "b_correct": sum(bool(B[k]["strict_exact_match"]) for k in keys),
                     "diff_pp": 100 * sum(d) / len(keys), "ci95_low_pp": lo, "ci95_high_pp": hi,
                     "share_resamples_a_ahead": sum(e > 0 for e in est) / draws,
                     "a_right_b_wrong": sum(bool(A[k]["strict_exact_match"]) and not bool(B[k]["strict_exact_match"]) for k in keys),
                     "a_wrong_b_right": sum(bool(B[k]["strict_exact_match"]) and not bool(A[k]["strict_exact_match"]) for k in keys)})
    rows.sort(key=lambda r: (not r["primary"], r["arm_a"], r["arm_b"]))
    return rows


# ---------- Part B ----------

def patch_peaks(path, questions):
    best = {}
    with Path(path).open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["condition"] == "repair" and r["question_id"] in questions:
                q, L, v = r["question_id"], int(r["layer"]), float(r["mean_margin_jump"])
                if q not in best or (v, L) > best[q]:
                    best[q] = (v, L)
    return {q: L for q, (v, L) in best.items()}


def arm_layers(rows, keys, fixed):
    """Layer M per question; for the random arm, read from the run and check it is constant per question."""
    if fixed is not None:
        return {k.split("__")[0]: fixed for k in keys}
    layers = defaultdict(set)
    for k in keys:
        layers[k.split("__")[0]].add(rows[k]["steps"][0]["layer"])
    if any(len(v) != 1 for v in layers.values()):
        fail("Random arm used more than one layer within a question.")
    return {q: v.pop() for q, v in layers.items()}


def outcome_counts(arm, greedy, ks):
    wrong = [k for k in ks if not greedy[k]["strict_exact_match"]]
    right = [k for k in ks if greedy[k]["strict_exact_match"]]
    fixed = sum(bool(arm[k]["strict_exact_match"]) for k in wrong)
    broken = sum(not arm[k]["strict_exact_match"] for k in right)
    return len(wrong), fixed, len(right), broken


def group_stats(arm, greedy, by_q, group):
    ks = [k for q in group for k in by_q[q]]
    nw, f, nr, b = outcome_counts(arm, greedy, ks)
    return {"questions": len(group), "greedy_wrong": nw, "fixed": f, "fix_rate": f / nw if nw else None,
            "greedy_right": nr, "broken": b, "break_rate": b / nr if nr else None,
            "net_pp": 100 * (f - b) / len(ks) if ks else None}


def group_difference(arm, greedy, by_q, after, before, draws):
    """Bootstrap the difference in net change (pp) between the 'after' and 'before' groups,
    resampling questions within each group."""
    if len(after) < 5 or len(before) < 5:
        return None, None
    def net(qs):
        ks = [k for q in qs for k in by_q[q]]
        _, f, _, b = outcome_counts(arm, greedy, ks)
        return 100 * (f - b) / len(ks)
    rng = random.Random(SEED)
    est = [net([rng.choice(after) for _ in after]) - net([rng.choice(before) for _ in before]) for _ in range(draws)]
    return percentile_ci(est)


def layer_questions(arms_m, greedy, keys, lens_peak, patch_peak, draws):
    by_q = defaultdict(list)
    for k in keys:
        by_q[k.split("__")[0]].append(k)
    rows = []
    for role, (arm, layer_of) in arms_m.items():
        for signal, peak in (("lens-rise peak", lens_peak), ("patching peak", patch_peak)):
            qs = sorted(q for q in by_q if q in peak)
            after = [q for q in qs if peak[q] > layer_of[q]]
            before = [q for q in qs if peak[q] <= layer_of[q]]
            ga, gb = group_stats(arm, greedy, by_q, after), group_stats(arm, greedy, by_q, before)
            lo, hi = group_difference(arm, greedy, by_q, after, before, draws)
            rows.append({"arm": role, "signal": signal, "questions_with_peak": len(qs),
                         **{f"after_{k}": v for k, v in ga.items()}, **{f"before_{k}": v for k, v in gb.items()},
                         "net_after_minus_before_pp": (ga["net_pp"] - gb["net_pp"]) if ga["net_pp"] is not None and gb["net_pp"] is not None else None,
                         "ci95_low_pp": lo, "ci95_high_pp": hi})
    return rows


def layer_pairs(arms_m, greedy, pairs, alpha):
    """Pair-level prediction from lens margins (exact for the first divergent token), and its link to outcomes."""
    log_alpha = math.log(alpha)
    rows, checks = [], {}
    for role, (arm, layer_of) in arms_m.items():
        exact = {"wrong_run": defaultdict(int), "correct_run": defaultdict(int)}
        per_prompt = {"wrong_run": defaultdict(list), "correct_run": defaultdict(list)}
        for p in pairs:
            M = layer_of[p["question_id"]]
            c, w = p["correct_token_id"], p["wrong_token_id"]
            mw = p["margin_wrong_run"]       # margin = logit(c) - logit(w), index L-1 = layer L
            mc = p["margin_correct_run"]
            can_fix = mw[-1] >= log_alpha and mw[-1] - mw[M - 1] > 0        # c plausible and favoured by the contrast
            can_break = -mc[-1] >= log_alpha and mc[-1] - mc[M - 1] < 0     # w plausible and favoured by the contrast
            per_prompt["wrong_run"][p["wrong_key"]].append(can_fix)
            per_prompt["correct_run"][p["correct_key"]].append(can_break)
            if p["shared_prefix_len"] == 0:      # same context as DoLa's first step: check its first token
                for run, k, predicted, target, other in (("wrong_run", p["wrong_key"], can_fix, c, w),
                                                         ("correct_run", p["correct_key"], can_break, w, c)):
                    first = arm[k]["generated_token_ids"][0]
                    picked = "target" if first == target else "kept" if first == other else "third"
                    exact[run][f"{'predicted' if predicted else 'not_predicted'}_{picked}"] += 1
        checks[role] = {run: dict(v) for run, v in exact.items()}
        for run, outcome in (("wrong_run", "fixed"), ("correct_run", "broken")):
            groups = {True: [0, 0], False: [0, 0]}
            for k, preds in per_prompt[run].items():
                greedy_ok = bool(greedy[k]["strict_exact_match"])
                if (run == "wrong_run") == greedy_ok:
                    continue                 # keep prompts whose own-greedy label matches the pair's role
                predicted = sum(preds) / len(preds) >= 0.5
                happened = bool(arm[k]["strict_exact_match"]) if run == "wrong_run" else not arm[k]["strict_exact_match"]
                groups[predicted][0] += 1
                groups[predicted][1] += happened
            for predicted, (n, hits) in groups.items():
                rows.append({"arm": role, "run": run, "lens_predicts_" + ("fix" if run == "wrong_run" else "break"): predicted,
                             "prompts": n, outcome: hits, "rate": hits / n if n else None})
    return rows, checks


def main():
    config = parse_config(["paths", "analysis"], description=__doc__)
    split = json.loads(config.split_file.read_text(encoding="utf-8"))
    chosen = json.loads((config.numerical / "chosen_layers.json").read_text(encoding="utf-8"))
    tags = {"fixed causal": f"dola-fixed-L{chosen['fixed_causal']['layer']}",
            "fixed lens-rise": f"dola-fixed-L{chosen['fixed_lens_rise']['layer']}",
            "fixed best": f"dola-fixed-L{chosen['fixed_best']['layer']}",
            "dynamic": f"dola-dynamic-{chosen['dynamic_bucket']['bucket']}",
            "random": f"dola-random-{chosen['random']['layer_range']}"}
    greedy = own_greedy(config.runs)
    out = config.runs / "analysis"
    result = {"tags": tags}

    print("A. Paired differences between arms (positive = first arm better)")
    for set_name in ("test", "always_correct"):
        keys = set_keys(set_name, split)
        arms = {"greedy": {k: greedy[k] for k in keys}}
        arms.update({role: load_run(config.runs, tag, set_name, keys) for role, tag in tags.items()})
        rows = paired(arms, keys, config.draws)
        write_csv(out / f"paired_{set_name}.csv", rows)
        result[f"paired_{set_name}"] = rows
        print(f"\n  {set_name} ({len(keys)} prompts, {len(keys) // 6} questions)")
        print(f"  {'':2}{'arm A':16} {'arm B':16} {'A':>4} {'B':>4} {'A-B pp':>7} {'95% CI':>17} {'P(A>B)':>7} {'A>B':>4} {'B>A':>4}")
        for r in rows:
            if r["arm_b"] == "greedy" or r["arm_a"] == "greedy":
                continue
            ci = f"[{r['ci95_low_pp']:+.2f}, {r['ci95_high_pp']:+.2f}]"
            print(f"  {'*' if r['primary'] else ' ':2}{r['arm_a']:16} {r['arm_b']:16} {r['a_correct']:4d} {r['b_correct']:4d} "
                  f"{r['diff_pp']:+7.2f} {ci:>17} {r['share_resamples_a_ahead']:7.3f} {r['a_right_b_wrong']:4d} {r['a_wrong_b_right']:4d}")
    print("  * = primary comparison")

    keys = set_keys("test", split)
    test_q = {k.split("__")[0] for k in keys}
    lens_pq = json.loads((config.runs / "lens_rise" / "test" / "per_question.json").read_text(encoding="utf-8"))
    lens_peak = {q: v["peak_layer"] for q, v in lens_pq.items() if q in test_q}
    patch_peak = patch_peaks(config.numerical / "mechanistic_adjacent_question_means.csv", test_q)
    arms_m = {}
    for role, fixed in (("fixed best", chosen["fixed_best"]["layer"]), ("fixed causal", chosen["fixed_causal"]["layer"]),
                        ("fixed lens-rise", chosen["fixed_lens_rise"]["layer"]), ("random", None)):
        rows = load_run(config.runs, tags[role], "test", keys)
        arms_m[role] = (rows, arm_layers(rows, keys, fixed))

    print("\nB1. Questions whose peak step lies after the arm's layer M vs not (test)")
    qrows = layer_questions(arms_m, greedy, keys, lens_peak, patch_peak, config.draws)
    write_csv(out / "layer_questions.csv", qrows)
    result["layer_questions"] = qrows
    print(f"  {'arm':16} {'signal':15} {'after: q':>8} {'fix':>9} {'break':>9} {'net':>7} | {'before: q':>9} {'fix':>9} {'break':>9} {'net':>7} | {'diff':>6} {'95% CI':>17}")
    for r in qrows:
        def cell(prefix):
            if not r[f"{prefix}_questions"]:
                return f"{0:>8} {'-':>9} {'-':>9} {'-':>7}"
            fr = f"{r[f'{prefix}_fixed']}/{r[f'{prefix}_greedy_wrong']}"
            br = f"{r[f'{prefix}_broken']}/{r[f'{prefix}_greedy_right']}"
            return f"{r[f'{prefix}_questions']:>8} {fr:>9} {br:>9} {r[f'{prefix}_net_pp']:+7.2f}"
        diff = "" if r["net_after_minus_before_pp"] is None else f"{r['net_after_minus_before_pp']:+6.2f}"
        ci = "" if r["ci95_low_pp"] is None else f"[{r['ci95_low_pp']:+.2f}, {r['ci95_high_pp']:+.2f}]"
        print(f"  {r['arm']:16} {r['signal']:15} {cell('after')} | {cell('before'):>9} | {diff:>6} {ci:>17}")

    pairs = [p for p in read_jsonl(config.runs / "lens_rise" / "test" / "pairs.jsonl") if p["reproduced"]]
    alpha = 0.1
    prows, checks = layer_pairs(arms_m, greedy, pairs, alpha)
    write_csv(out / "layer_pairs.csv", prows)
    result["layer_pairs"], result["first_token_checks"] = prows, checks
    print(f"\nB2. Pair-level lens prediction ({len(pairs)} reproduced test pairs; alpha {alpha})")
    print("  First-token consistency (pairs without a shared prefix). 'target' = DoLa picked the token the")
    print("  contrast could favour (c in the wrong run, w in the correct run); 'kept' = picked greedy's token.")
    print("  Must be 0 (up to float rounding): 'not_predicted_target' (DoLa picked a token the lens rules out)")
    print("  and 'predicted_kept' (DoLa kept greedy's token although the lens says the other one outscores it).")
    for role, runs in checks.items():
        for run, counts in runs.items():
            print(f"    {role:16} {run:12} {dict(sorted(counts.items()))}")
    print("  Whole-answer outcomes by lens prediction (prompts whose own-greedy label matches the pair role):")
    for r in prows:
        flag = [k for k in r if k.startswith("lens_predicts_")][0]
        what = "fixed" if "fixed" in r else "broken"
        rate = "-" if r["rate"] is None else f"{r['rate']:.3f}"
        print(f"    {r['arm']:16} {r['run']:12} {flag}={str(r[flag]):5} prompts {r['prompts']:4d} {what} {r[what]:4d} rate {rate}")
    (out / "analysis.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
