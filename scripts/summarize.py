"""Recompute numerical findings and plot inputs without importing model backends."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from common import (CONDITIONS, ROOT, STYLES, frozen_inputs, key, output_dir, read_csv, read_json,
                    read_jsonl, require, responses, sha, write_csv, write_json)
from score import group_rows, reviewed_run, score_rows


def peak(values, absolute=False):
    i = int(np.argmax(np.abs(values) if absolute else values))
    return {"previous_layer": i + 1, "layer": i + 2, "jump": float(values[i])}


def adjacent_changes(records, n_layers=24):
    rows, lookup, groups = [], {}, defaultdict(list)
    for r in records:
        groups[r["question_id"]].append(r)
        for condition in CONDITIONS:
            runs = sorted((s for s in r["sweeps"] if s["condition"] == condition), key=lambda s: s["layer"])
            jumps = []
            for prev, cur in zip(runs, runs[1:]):
                margin = cur["margin"] - prev["margin"]
                correct = cur["correct_logit"] - prev["correct_logit"]
                wrong = cur["wrong_logit"] - prev["wrong_logit"]
                require(abs(margin - (correct - wrong)) < 1e-6, "Adjacent margin identity failed.")
                require(abs(margin - (cur["delta_margin"] - prev["delta_margin"])) < 1e-6, "Adjacent baseline cancellation failed.")
                rows.append({"pair_id": r["pair_id"], "question_id": r["question_id"], "condition": condition,
                             "previous_layer": prev["layer"], "layer": cur["layer"], "correct_logit_jump": correct,
                             "wrong_logit_jump": wrong, "margin_jump": margin, "absolute_margin_jump": abs(margin),
                             "correct_probability_jump": cur["correct_probability"] - prev["correct_probability"],
                             "previous_top_token": prev["top_token_text"], "current_top_token": cur["top_token_text"],
                             "current_top_is_correct": cur["top_is_correct"], "ranked": cur["layer"] < n_layers})
                jumps.append(margin)
            lookup[r["pair_id"], condition] = np.array(jumps[:n_layers - 2])
    if not records:
        return rows, [], [], {}, []
    qids = sorted(groups)
    # Difference first within a fixed pair, then mean within question, then
    # equal question weighting. Layer 24 never enters peak searches.
    qm = {c: np.array([np.mean([lookup[r["pair_id"], c] for r in groups[q]], axis=0) for q in qids]) for c in CONDITIONS}
    require(np.max(np.abs(qm["noop_wrong"])) == 0 and np.max(np.abs(qm["noop_correct"])) == 0, "No-op jumps must vanish.")
    aggregate = {c: qm[c].mean(axis=0) for c in CONDITIONS}
    ranking, pairs = [], []
    for i, q in enumerate(qids):
        for c in ["repair", "reverse"]:
            v = qm[c][i]
            largest, positive, negative = peak(v, True), peak(v), peak(-v)
            control = "unrelated_wrong" if c == "repair" else "unrelated_correct"
            j = largest["layer"] - 2
            best = [peak(lookup[r["pair_id"], c], True)["layer"] for r in groups[q]]
            raw = [r for r in rows if r["question_id"] == q and r["condition"] == c and r["ranked"]]
            good = [np.mean([r["correct_logit_jump"] for r in raw if r["layer"] == l]) for l in range(2, n_layers)]
            bad = [np.mean([r["wrong_logit_jump"] for r in raw if r["layer"] == l]) for l in range(2, n_layers)]
            ranking.append({"question_id": q, "condition": c, "n_pairs": len(groups[q]),
                            "largest_absolute_jump_previous_layer": largest["previous_layer"],
                            "largest_absolute_jump_layer": largest["layer"], "signed_margin_jump": largest["jump"],
                            "unrelated_margin_jump_at_same_step": float(qm[control][i, j]),
                            "same_minus_unrelated_jump_at_same_step": float(v[j] - qm[control][i, j]),
                            "largest_increase_layer": positive["layer"], "largest_increase": positive["jump"],
                            "largest_decrease_layer": negative["layer"], "largest_decrease": -negative["jump"],
                            "largest_correct_logit_absolute_jump_layer": peak(good, True)["layer"],
                            "largest_wrong_logit_absolute_jump_layer": peak(bad, True)["layer"],
                            "pair_peak_agreement_count": sum(l == largest["layer"] for l in best)})
    for r in records:
        for c in ["repair", "reverse"]:
            pairs.append({"pair_id": r["pair_id"], "question_id": r["question_id"], "condition": c,
                          **peak(lookup[r["pair_id"], c], True)})
    summary = {"repair_largest_absolute_jump": peak(aggregate["repair"], True),
               "repair_largest_positive_jump": peak(aggregate["repair"]),
               "reverse_largest_absolute_jump": peak(aggregate["reverse"], True),
               "reverse_largest_negative_jump": {**peak(-aggregate["reverse"]), "jump": -peak(-aggregate["reverse"])["jump"]},
               "per_question_rankings": ranking}
    means = [{"question_id": q, "condition": c, "previous_layer": l - 1, "layer": l,
              "mean_margin_jump": float(qm[c][i, l - 2])} for i, q in enumerate(qids) for c in CONDITIONS for l in range(2, n_layers)]
    return rows, ranking, pairs, summary, means


def patch_summary(records, selection, n_layers=24):
    require({r["pair_id"] for r in records} == {r["pair_id"] for r in selection["pairs"]}, "Complete all selected patch pairs before summarizing.")
    require(len({r["pair_id"] for r in records}) == len(records) == selection["n_pairs"], "Pair coverage mismatch.")
    groups = defaultdict(list)
    pair_rows, flat = [], []
    for r in records:
        groups[r["question_id"]].append(r)
        require(len(r["sweeps"]) == len(CONDITIONS) * n_layers and {(s["condition"], s["layer"]) for s in r["sweeps"]} == {(c, l) for c in CONDITIONS for l in range(1, n_layers + 1)}, "Incomplete patch grid.")
        require(all(r["validation"][k] == 0 for k in ["max_noop_logit_error", "max_endpoint_donor_error", "max_full_vs_suffix_error"]) and r["validation"]["cache_immutable"], "Patch validation failed.")
        for s in r["sweeps"]:
            require(abs(s["margin"] - (s["correct_logit"] - s["wrong_logit"])) < 1e-6, "Incorrect margin.")
            baseline = r["baseline_wrong"] if s["condition"] in ["repair", "noop_wrong", "unrelated_wrong"] else r["baseline_correct"]
            require(abs(s["delta_margin"] - (s["margin"] - baseline["margin"])) < 1e-6, "Incorrect baseline delta.")
            if s["condition"].startswith("noop"):
                require(s["margin"] == baseline["margin"] and s["top_token_id"] == baseline["top_token_id"], "No-op metrics changed.")
            flat.append({"pair_id": r["pair_id"], "question_id": r["question_id"], **{k: v for k, v in s.items() if k != "continuation"},
                         "full_continuation": s.get("continuation", {}).get("text", "")})
        row = {"pair_id": r["pair_id"], "question_id": r["question_id"]}
        for c, hit in [("repair", "top_is_correct"), ("reverse", "top_is_wrong"),
                       ("unrelated_wrong", "top_is_correct"), ("unrelated_correct", "top_is_wrong")]:
            layers = [s["layer"] for s in r["sweeps"] if s["condition"] == c and s["layer"] < n_layers and s[hit]]
            row[c + "_layers_before24"] = ";".join(map(str, layers))
            row[c + "_any_before24"] = bool(layers)
        pair_rows.append(row)
    before = [s for r in records for s in r["sweeps"] if s["layer"] < n_layers]
    summary = {"n_question_groups": len(groups), "n_pairs": len(records), "n_layers": n_layers, "conditions": CONDITIONS,
               "total_interventions": len(flat), "no_op_interventions": len(records) * 2 * n_layers,
               "max_noop_logit_error": max((r["validation"]["max_noop_logit_error"] for r in records), default=0),
               "pairs_repaired_at_some_layer_1_to_23": sum(r["repair_any_before24"] for r in pair_rows),
               "pairs_reversed_at_some_layer_1_to_23": sum(r["reverse_any_before24"] for r in pair_rows),
               "pairs_repaired_by_unrelated_at_some_layer_1_to_23": sum(r["unrelated_wrong_any_before24"] for r in pair_rows),
               "pairs_reversed_by_unrelated_at_some_layer_1_to_23": sum(r["unrelated_correct_any_before24"] for r in pair_rows),
               "questions_with_some_repair_before24": sum(any(r["repair_any_before24"] for r in pair_rows if r["question_id"] == q) for q in groups),
               "questions_with_some_reverse_before24": sum(any(r["reverse_any_before24"] for r in pair_rows if r["question_id"] == q) for q in groups),
               "baseline_correct_margin_ties": sum(r["baseline_correct"]["margin"] == 0 for r in records),
               "baseline_wrong_margin_ties": sum(r["baseline_wrong"]["margin"] == 0 for r in records),
               "unrelated_positive_margin_but_third_token_count": sum(s["condition"] == "unrelated_wrong" and s["margin"] > 0 and not s["top_is_correct"] and not s["top_is_wrong"] for s in before),
               "nonterminal_intervention_rates": {}, "piano_continuations": sum("continuation" in s for r in records for s in r["sweeps"]),
               "piano_continuations_at_limit": sum(not s["continuation"]["stopped_at_eos"] for r in records for s in r["sweeps"] if "continuation" in s)}
    rates = []
    for c, hit in [("repair", "top_is_correct"), ("reverse", "top_is_wrong"), ("unrelated_wrong", "top_is_correct"), ("unrelated_correct", "top_is_wrong")]:
        part = [s for s in before if s["condition"] == c]
        qmeans = [np.mean([s[hit] for r in groups[q] for s in r["sweeps"] if s["condition"] == c and s["layer"] < n_layers]) for q in sorted(groups)]
        summary["nonterminal_intervention_rates"][c] = {"target_token_hits": sum(s[hit] for s in part), "interventions": len(part),
                 "pair_weighted_rate": float(np.mean([s[hit] for s in part])) if part else None,
                 "question_balanced_rate": float(np.mean(qmeans)) if qmeans else None}
    for q in sorted(groups):
        for layer in range(1, n_layers + 1):
            rates.append({"question_id": q, "n_pairs": len(groups[q]), "layer": layer,
                          **{c + "_target_token_rate": float(np.mean([s["top_is_wrong" if c in ["reverse", "unrelated_correct"] else "top_is_correct"] for r in groups[q] for s in r["sweeps"] if s["condition"] == c and s["layer"] == layer]))
                             for c in ["repair", "reverse", "unrelated_wrong", "unrelated_correct"]}})
    if n_layers != 24:
        def renamed(name):
            return name.replace("before24", "before_endpoint").replace("at_some_layer_1_to_23", "at_some_nonterminal_layer")
        pair_rows = [{renamed(k): v for k, v in row.items()} for row in pair_rows]
        summary = {renamed(k): v for k, v in summary.items()}
    return summary, pair_rows, flat, rates


def selective_summary(records):
    flat, curves, minima = [], [], []
    groups = defaultdict(list)
    for r in records:
        groups[r["question_id"]].append(r)
        for s in r["sweeps"]:
            flat.append({"pair_id": r["pair_id"], "question_id": r["question_id"],
                         **{k: v for k, v in s.items() if k != "channels"}})
    if not flat:
        return {"n_pairs": 0}, flat, curves, minima
    ks = sorted({s["k"] for s in flat})
    sets = sorted({s["channel_set"] for s in flat})
    conditions = sorted({s["condition"] for s in flat})
    summary = {"n_pairs": len(records), "n_question_groups": len(groups), "ks": ks, "sets": sets,
               "conditions": conditions, "n_interventions": len(flat),
               "n_single_channel": sum(len(r.get("single_channel") or []) for r in records)}
    rates = {}
    for condition in conditions:
        hit = "top_is_wrong" if condition in ["reverse", "unrelated_correct"] else "top_is_correct"
        rates[condition] = {}
        for kind in sets:
            series = []
            for k in ks:
                qmeans = []
                for q in sorted(groups):
                    vals = [s[hit] for r in groups[q] for s in r["sweeps"]
                            if s["condition"] == condition and s["channel_set"] == kind and s["k"] == k]
                    if vals:
                        qmeans.append(np.mean(vals))
                recoveries = [s["recovery_fraction"] for s in flat
                              if s["condition"] == condition and s["channel_set"] == kind and s["k"] == k
                              and s["recovery_fraction"] is not None]
                mean_hit = float(np.mean(qmeans)) if qmeans else None
                mean_recovery = float(np.mean(recoveries)) if recoveries else None
                series.append({"k": k, "question_balanced_target_rate": mean_hit,
                               "mean_recovery_fraction": mean_recovery, "n_recovery": len(recoveries)})
                curves.append({"condition": condition, "channel_set": kind, **series[-1]})
            rates[condition][kind] = series
    summary["k_curves"] = rates
    for r in records:
        for condition, hit in [("repair", "top_is_correct"), ("reverse", "top_is_wrong")]:
            part = [s for s in r["sweeps"] if s["condition"] == condition and s["channel_set"] == "top_diff"]
            if not part:
                continue
            flips = [s["k"] for s in sorted(part, key=lambda s: s["k"]) if s[hit]]
            random_flips = [s["k"] for s in sorted(r["sweeps"], key=lambda s: s["k"])
                            if s["condition"] == condition and s["channel_set"] == "random" and s[hit]]
            minima.append({"pair_id": r["pair_id"], "question_id": r["question_id"], "condition": condition,
                           "layers": sorted({s["layer"] for s in part}),
                           "min_k_top_diff": min(flips) if flips else None,
                           "min_k_random": min(random_flips) if random_flips else None})
    repaired = [m for m in minima if m["condition"] == "repair"]
    summary["pairs_repaired_by_some_top_k"] = sum(m["min_k_top_diff"] is not None for m in repaired)
    summary["pairs_repaired_by_some_random_k"] = sum(m["min_k_random"] is not None for m in repaired)
    comparable = [m for m in repaired if m["min_k_top_diff"] is not None and m["min_k_random"] is not None]
    summary["pairs_where_top_diff_needs_fewer_channels_than_random"] = sum(
        m["min_k_top_diff"] < m["min_k_random"] for m in comparable)
    return summary, flat, curves, minima


def compare_expected(actual, expected, path=""):
    # Numerical sanity check for the committed reference, not a test framework.
    for k, value in actual.items():
        require(k in expected, f"Unknown reference summary field: {path}{k}")
        other = expected[k]
        if isinstance(value, dict):
            compare_expected(value, other, path + k + ".")
        elif isinstance(value, (float, int)) and not isinstance(value, bool):
            require(np.isclose(value, other, rtol=0, atol=1e-12), f"Reference summary differs: {path}{k}")
        elif isinstance(value, list) and value and isinstance(value[0], dict):
            require(len(value) == len(other), f"Reference list length differs: {path}{k}")
            for a, b in zip(value, other):
                compare_expected(a, b, path + k + ".")
        else:
            require(value == other, f"Reference summary differs: {path}{k}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    source, out = Path(args.input).resolve(), output_dir(args.out)
    require(source != out, "Use a separate analysis directory.")
    questions, prompts = frozen_inputs()
    if source == ROOT / "reference":
        rows = responses(source)
        require({key(r) for r in rows} == {key(r) for r in prompts}, "Reference response coverage mismatch.")
        annotations = {key(r): r for r in read_jsonl(ROOT / "annotations/correctness.jsonl")}
        rows, pending = score_rows(rows, annotations, questions)
        require(not pending, "Reference annotations do not match responses.")
        groups = group_rows(rows)
    else:
        rows, groups = reviewed_run(source)
    layers = read_csv(source / "layer_metrics.csv")
    require(len(layers) == len(rows) * 24, "Expected 24 lens rows per response.")
    by_layer = defaultdict(list)
    for r in layers:
        by_layer[key(r)].append(int(r["layer"]))
    require(set(by_layer) == {key(r) for r in rows} and all(sorted(v) == list(range(1, 25)) for v in by_layer.values()), "Layer coverage mismatch.")
    clean = [g for g in groups if not g["source_flagged"]]
    study = {"n_questions_paraphrased": 500, "n_paraphrases": 2500, "n_evaluated_questions": len(groups),
             "n_evaluated_prompts": len(rows), "layers": 24, "layer_observations": len(layers),
             "dataset_sample_seed": 20261015, "evaluation_sample_seed": 42,
             "strict_exact_correct": sum(r["strict_exact_match"] for r in rows), "clean_exact_correct": sum(r["clean_exact_match"] for r in rows),
             "reviewed_correct": sum(r["reviewed_correct"] for r in rows), "reviewed_outcome_counts": dict(Counter(g["outcome"] for g in groups)),
             "source_flagged_groups": sum(g["source_flagged"] for g in groups),
             "source_unflagged_outcome_counts": dict(Counter(g["outcome"] for g in clean)),
             "source_unflagged_mixed_question_ids": sorted(g["question_id"] for g in clean if g["outcome"] == "mixed"),
             "per_variant_reviewed_correct": {v: sum(r["reviewed_correct"] for r in rows if r["variant_id"] == v) for v in STYLES},
             "at_generation_limit": sum(r["at_token_limit"] for r in rows)}
    patches = read_jsonl(source / "patches.jsonl")
    selection = read_json(source / "pair_selection.json")
    patching, pairs, flat, rates = patch_summary(patches, selection)
    jumps, rankings, pair_peaks, adjacent, means = adjacent_changes(patches)
    summary = {"study": study, "patching": patching, "adjacent": adjacent}
    selective = read_jsonl(source / "selective_patches.jsonl") if (source / "selective_patches.jsonl").exists() else []
    sel_summary, sel_flat, sel_curves, sel_minima = selective_summary(selective) if selective else ({}, [], [], [])
    if selective:
        summary["selective"] = sel_summary
    if source == ROOT / "reference":
        compare_expected({k: v for k, v in summary.items() if k != "selective"}, read_json(source / "expected_summary.json"))
    write_json(out / "summary.json", summary)
    write_csv(out / "answers.csv", [{"question_id": r["question_id"], "variant_id": r["variant_id"], "generated_text": r["generated_text"],
               "strict_exact_match": r["strict_exact_match"], "clean_exact_match": r["clean_exact_match"],
               "reviewed_correct": r["reviewed_correct"], "review_reason": r["review_reason"]} for r in rows])
    write_json(out / "question_groups.json", groups)
    write_csv(out / "patch_results.csv", flat)
    write_csv(out / "pair_summary.csv", pairs)
    write_csv(out / "question_layer_rates.csv", rates)
    write_csv(out / "adjacent_layer_changes.csv", jumps)
    write_csv(out / "largest_layer_jumps.csv", rankings)
    write_csv(out / "pair_largest_layer_jumps.csv", pair_peaks)
    write_csv(out / "adjacent_question_means.csv", means)
    if selective:
        write_csv(out / "selective_results.csv", sel_flat)
        write_csv(out / "selective_k_curves.csv", sel_curves)
        write_csv(out / "selective_min_k.csv", sel_minima)
    # Self-contained plot inputs; original numerical measurements remain in source.
    write_json(out / "plot_data.json", {"responses": rows, "layers": layers, "groups": groups,
               "candidate_curves": read_jsonl(source / "candidate_curves.jsonl"), "patches": patches,
               "question_layer_rates": rates, "adjacent_question_means": means,
               "selective": selective, "selective_k_curves": sel_curves, "selective_min_k": sel_minima})
    write_json(out / "analysis_manifest.json", {"input_sha256": {f.name: sha(f) for f in sorted(source.iterdir()) if f.is_file()},
               "summary_sha256": sha(out / "summary.json"), "plot_data_sha256": sha(out / "plot_data.json")})
    print(f"Saved numerical results to {out}; {len(rows)} prompts, {len(patches)} pairs.")


if __name__ == "__main__":
    main()
