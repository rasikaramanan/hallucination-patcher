"""Render organized study, patching, and adjacent-layer PNGs without a model."""
import argparse
from collections import Counter, defaultdict
import os
from pathlib import Path
import textwrap
from common import ROOT, STYLES, key, output_dir, read_json, require, sha

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGURE_CONTEXT = ""
GREEN, RED = "#168163", "#c24743"
DISPLAY = {"repair": "Correct donor → originally wrong run", "reverse": "Wrong donor → originally correct run",
           "unrelated_wrong": "Different-question donor → originally wrong run", "unrelated_correct": "Different-question donor → originally correct run"}


def layer_count(data):
    return int(data.get("architecture", {}).get("num_hidden_layers") or
               max((int(r["layer"]) for r in data.get("layers", [])), default=24))


def layer_ticks(last, start=1, penultimate=False):
    return sorted({start, last, *range(4, last + 1, 4), *([last - 1] if penultimate else [])})


def save(fig, out, name, dpi):
    if FIGURE_CONTEXT:
        title = fig._suptitle.get_text() if fig._suptitle else ""
        fig.suptitle(FIGURE_CONTEXT + "\n" + title, fontsize=12)
    path = out / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def study_plots(data, summary, questions, out, correctness_field="reviewed_correct", correctness_label="Reviewed"):
    n_layers = layer_count(data)
    rows, groups = data["responses"], data["groups"]
    by_q, layers = defaultdict(list), defaultdict(list)
    for r in rows:
        by_q[r["question_id"]].append(r)
    for r in data["layers"]:
        layers[key(r)].append(r)
    for part in by_q.values():
        part.sort(key=lambda r: STYLES.index(r["variant_id"]))
    for part in layers.values():
        part.sort(key=lambda r: int(r["layer"]))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    counts = Counter(g["correct_of_6"] for g in groups)
    axes[0].bar(range(7), [counts[i] for i in range(7)], color=["#ae4a47"] + ["#d49d36"] * 5 + ["#23856a"])
    axes[0].set(xlabel="Correct versions out of six", ylabel="Question groups", xticks=range(7), title=f"Paraphrase sensitivity: fixed {len(groups)}-question sample")
    axes[1].bar(STYLES, [summary["study"]["per_variant_" + correctness_field][s] for s in STYLES], color="#3973a5")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].set(ylabel=f"Correct answers / {len(groups)}", title=f"{correctness_label} answer correctness by prompt version", ylim=(0, len(groups)))
    save(fig, out, "overview/correctness_overview.png", 180)
    def alias_available(qid):
        return bool(layers[key(by_q[qid][0])][0]["best_single_token_alias_logprob"] != "")
    candidates = sorted((g for g in groups if g["outcome"] == "mixed" and not g["source_flagged"] and not g.get("mechanistic_exclusion")),
                        key=lambda g: (-alias_available(g["question_id"]), abs(g["correct_of_6"] - 3), g["question_id"]))[:6]
    fig, axes = plt.subplots(3, 2, figsize=(13, 11), constrained_layout=True)
    for ax, g in zip(axes.flat, candidates):
        qid = g["question_id"]
        use_alias = alias_available(qid)
        for r in by_q[qid]:
            field = "best_single_token_alias_logprob" if use_alias else "canonical_first_token_logprob"
            y = [float(l[field]) for l in layers[key(r)]]
            ax.plot(range(1, n_layers + 1), y, color="#23856a" if r[correctness_field] else "#ae4a47", alpha=.75,
                    linestyle="-" if r["variant_id"] == "original" else "--",
                    label=r["variant_id"] + (" ✓" if r[correctness_field] else " ×"))
        for layer in sorted({int(r["layer"]) for r in data["layers"] if r["block_type"] == "full_attention"}):
            ax.axvline(layer, color="0.8", lw=.6, zorder=0)
        ax.set(title=f"{qid} · {questions[qid]['answer']['value']} · {g['correct_of_6']}/6 correct",
               xlabel="Layer (vertical lines: full attention)",
               ylabel="Best single-token alias log P" if use_alias else "Canonical first-token log P (proxy)",
               xticks=layer_ticks(n_layers))
        ax.legend(fontsize=7, ncol=2)
    for ax in list(axes.flat)[len(candidates):]:
        ax.axis("off")
    fig.suptitle("Pre-answer logit-lens trajectories: green = correct output, red = incorrect\nDescriptive readouts; not causal localization", fontsize=14)
    save(fig, out, "logit_lens/mixed_layer_trajectories.png", 180)


def competing_plot(data, prompts, out):
    n_layers = layer_count(data)
    cases = [("bb_6860", "Piano", "trumpet"), ("dpql_608", "Milton Friedman", "John Maynard Keynes"), ("jp_3598", "Lake Nicaragua", "Lake Titicaca")]
    fig, axes = plt.subplots(3, 2, figsize=(14, 13), constrained_layout=True)
    for i, (qid, good, bad) in enumerate(cases):
        for j, variant in enumerate(["original", "formal"]):
            ax = axes[i, j]
            mode = "conditional" if qid == "jp_3598" else "prompt"
            matches = [r for r in data["candidate_curves"] if r["question_id"] == qid and r["variant_id"] == variant and r["context_kind"] == mode]
            if not matches:
                ax.text(.5, .5, f"{qid} / {variant}\nNo eligible {mode} candidate comparison", ha="center", va="center")
                ax.axis("off")
                continue
            r = matches[0]
            for role, answer, color in [("correct", good, GREEN), ("wrong", bad, RED)]:
                options = [c for c in r["curves"] if c["role"] == role]
                if not options:
                    continue
                c = next((c for c in options if c["surface"].strip() == answer), options[0])
                answer = c["surface"].strip()
                ax.plot(range(1, n_layers + 1), [np.exp(l["logprob"]) for l in c["layers"]], color=color, lw=2,
                        label=f"{answer} → {c['token_text']!r}")
            ax.set_yscale("log")
            ax.set_ylim(1e-10, 1)
            ax.set_xticks(layer_ticks(n_layers))
            ax.set_xlabel("Layer")
            ax.set_ylabel("Vocabulary probability (log scale)")
            ax.set_title(textwrap.fill(prompts[qid + "__" + variant], 62), fontsize=9, pad=30)
            ax.text(.5, 1.025, f"{variant} · output: {r['generated_text'].strip()}", ha="center", va="bottom", transform=ax.transAxes, fontsize=9, weight="bold")
            ax.text(.03, .04, "Shared prefix: " + repr(r["shared_prefix"]), transform=ax.transAxes, fontsize=8, color="0.35")
            ax.legend(loc="lower right", fontsize=8, framealpha=.95)
            ax.grid(axis="y", alpha=.15)
    fig.suptitle("Competing answer tokens across layers · original vs formal paraphrase\nGreen = correct candidate; red = wrong candidate · conditional token probabilities, not full-answer probabilities", fontsize=13)
    save(fig, out, "comparison_overview.png", 180)


def patch_plots(data, out, heatmap_page_size=None):
    n_layers = layer_count(data)
    records = sorted(data["patches"], key=lambda r: r["pair_id"])
    if not records:
        return
    groups = defaultdict(list)
    for r in records:
        groups[r["question_id"]].append(r)
    qids = sorted(groups)
    matrix = {}
    for c in DISPLAY:
        hit = "top_is_wrong" if c in ["reverse", "unrelated_correct"] else "top_is_correct"
        matrix[c] = np.array([[np.mean([s[hit] for r in groups[q] for s in r["sweeps"] if s["condition"] == c and s["layer"] == l]) for l in range(1, n_layers + 1)] for q in qids])
    page_size = heatmap_page_size or len(qids)
    for offset in range(0, len(qids), page_size):
        page_ids = qids[offset:offset + page_size]
        fig, axes = plt.subplots(2, 2, figsize=(16, 12 if heatmap_page_size is None else max(9, len(page_ids) * .36)), constrained_layout=True)
        titles = {"repair": "Correct donor → incorrect target: correct token selected", "reverse": "Incorrect donor → correct target: wrong token selected",
                  "unrelated_wrong": "Unrelated donor → incorrect target: correct token selected", "unrelated_correct": "Unrelated donor → correct target: wrong token selected"}
        for ax, c in zip(axes.flat, matrix):
            im = ax.imshow(matrix[c][offset:offset + page_size], aspect="auto", vmin=0, vmax=1, cmap="viridis", interpolation="nearest")
            ax.set(yticks=range(len(page_ids)), yticklabels=[f"{q} ({len(groups[q])} pairs)" for q in page_ids],
                   xticks=[n - 1 for n in layer_ticks(n_layers, penultimate=True)], xticklabels=layer_ticks(n_layers, penultimate=True), xlabel="Patched layer", title=titles[c])
            ax.axvline(n_layers - 1.5, color="white", ls="--", lw=1.5)
        fig.colorbar(im, ax=axes.ravel().tolist(), label="Fraction of pairs selecting target token", shrink=.65)
        page_note = f" · page {offset // page_size + 1}/{(len(qids) + page_size - 1) // page_size}" if len(qids) > page_size else ""
        fig.suptitle(f"Causal residual patching · study total: {len(records)} pairs / {len(qids)} questions{page_note}\nLayer {n_layers} copies donor readout; interpret layers 1–{n_layers - 1}" if heatmap_page_size else f"Causal residual patching · {len(records)} pairs / {len(qids)} questions\nLayer {n_layers} copies donor readout; interpret layers 1–{n_layers - 1}", fontsize=15)
        save(fig, out, "patching_heatmaps.png" if len(qids) <= page_size else f"heatmaps/page_{offset // page_size + 1:02d}.png", 170)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    for ax, conds, title in [(axes[0], ["repair", "unrelated_wrong"], "Repair: correct token selected"), (axes[1], ["reverse", "unrelated_correct"], "Reverse: wrong token selected")]:
        for c, color, ls in zip(conds, [GREEN if conds[0] == "repair" else "#b2182b", "#777"], ["-", "--"]):
            ax.plot(range(1, n_layers + 1), matrix[c].mean(axis=0), color=color, ls=ls, lw=2, label=DISPLAY[c])
        ax.axvspan(n_layers - .5, n_layers + .5, color="0.9")
        ax.set(title=title, xlabel="Patched layer", ylabel="Mean within-question fraction", ylim=(-.02, 1.02), xticks=layer_ticks(n_layers, penultimate=True))
        ax.legend()
        ax.grid(alpha=.15)
    fig.suptitle("Question-balanced rates · shaded endpoint is direct donor-readout replacement")
    save(fig, out, "aggregate_rates.png", 180)
    piano = [r for r in records if r["question_id"] == "bb_6860"]
    if piano:
        fig, axes = plt.subplots(2, 2, figsize=(14, 7), constrained_layout=True)
        for ax, c in zip(axes.flat, DISPLAY):
            values = []
            for r in piano:
                part = sorted((s for s in r["sweeps"] if s["condition"] == c), key=lambda s: s["layer"])
                values.append([1 if s["continuation"]["correct_piano_answer"] else -1 if s["continuation"]["wrong_trumpet_answer"] else 0 for s in part])
            ax.imshow(values, aspect="auto", vmin=-1, vmax=1, cmap="RdYlGn", interpolation="nearest")
            ax.axvline(n_layers - 1.5, color="black", ls="--", lw=1)
            ax.set(title=DISPLAY[c], yticks=range(len(piano)), yticklabels=[r["wrong_variant"] for r in piano], xlabel="Patched layer",
                   xticks=[n - 1 for n in layer_ticks(n_layers, penultimate=True)], xticklabels=layer_ticks(n_layers, penultimate=True))
        fig.suptitle("Piano/trumpet: complete greedy continuations after a one-time patch\nGreen = Piano; red = trumpet; yellow = other answer · row labels identify each incorrect paraphrase")
        save(fig, out, "piano_full_answers.png", 180)


def adjacent_panel(ax, values, control, title, show_control=True):
    # Preserve the framed axes used by the original adjacent-layer figures.
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    layers = np.arange(2, len(values) + 2)
    ax.bar(layers, values, color=[GREEN if v >= 0 else "#bd3344" for v in values], alpha=.85, label="Same-question patch")
    if show_control:
        ax.plot(layers, control, color="#555", ls="--", lw=1.3, marker=".", label="Different-question patch")
    j = int(np.argmax(np.abs(values)))
    ax.scatter([j + 2], [values[j]], s=140, marker="*", color="#e1a112", edgecolor="black", zorder=4)
    ax.set(title=title + f"\nLargest step: {j+1} → {j+2} ({values[j]:+.3f})", xlabel="Patch moved from layer L−1 to layer L",
           ylabel="Change in final correct-minus-wrong score", xticks=layer_ticks(len(values) + 1, start=2))
    ax.axhline(0, color="black", lw=.7)
    ax.grid(axis="y", alpha=.15)
    ax.legend(fontsize=8)


def adjacent_plots(data, prompts, out, heatmap_page_size=None):
    n_layers = layer_count(data)
    records = sorted(data["patches"], key=lambda r: r["pair_id"])
    if not records:
        return
    groups = defaultdict(list)
    for r in records:
        groups[r["question_id"]].append(r)
    qids = sorted(groups)
    means = defaultdict(list)
    for r in data["adjacent_question_means"]:
        means[r["question_id"], r["condition"]].append(r)
    qm = {}
    for c in DISPLAY:
        values = []
        for q in qids:
            part = sorted(means[q, c], key=lambda r: r["layer"])
            require([r["layer"] for r in part] == list(range(2, n_layers)), "Expected every adjacent nonterminal step for each question and condition.")
            values.append([r["mean_margin_jump"] for r in part])
        qm[c] = np.array(values)
        require(np.isfinite(qm[c]).all(), "Nonfinite adjacent-layer means.")
    # summarize.py already computes differences within each fixed pair before
    # averaging within questions. Give each question equal weight here.
    aggregate = {c: qm[c].mean(axis=0) for c in DISPLAY}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
    adjacent_panel(axes[0], aggregate["repair"], aggregate["unrelated_wrong"], "Repair: does the next patch site help more?")
    adjacent_panel(axes[1], aggregate["reverse"], aggregate["unrelated_correct"], "Reverse: does the next patch site hurt more?")
    fig.suptitle("Where does the patching effect change most?\nGreen = shift toward correct; red = shift toward wrong · each question has equal weight", fontsize=13)
    fig.supxlabel(f"Each bar compares TWO separate patched runs. It is not the logit-lens change inside one forward pass. Layer {n_layers} is excluded.", fontsize=9)
    save(fig, out, "adjacent_layer_jumps.png", 180)

    limit = max(np.max(np.abs(qm["repair"])), np.max(np.abs(qm["reverse"])))
    page_size = heatmap_page_size or len(qids)
    for offset in range(0, len(qids), page_size):
        page_ids = qids[offset:offset + page_size]
        fig, axes = plt.subplots(1, 2, figsize=(15, 8 if heatmap_page_size is None else max(8, len(page_ids) * .23)), constrained_layout=True)
        for ax, c, title in zip(axes, ["repair", "reverse"], ["Repair patches", "Reverse patches"]):
            ax.spines["top"].set_visible(True)
            ax.spines["right"].set_visible(True)
            im = ax.imshow(qm[c][offset:offset + page_size], aspect="auto", cmap="RdYlGn", vmin=-limit, vmax=limit, interpolation="nearest")
            ax.set(title=title, yticks=range(len(page_ids)), yticklabels=page_ids, xticks=[n - 2 for n in layer_ticks(n_layers - 1, start=2)],
                   xticklabels=layer_ticks(n_layers - 1, start=2), xlabel="Later patch layer L (compared with L−1)")
            for i in range(len(page_ids)):
                j = int(np.argmax(np.abs(qm[c][offset + i])))
                ax.scatter(j, i, marker="*", s=85, color="#222", edgecolor="white", lw=.6)
        fig.colorbar(im, ax=axes.tolist(), label="Mean adjacent change in final correct-minus-wrong score", shrink=.7)
        page_note = f" · page {offset // page_size + 1}/{(len(qids) + page_size - 1) // page_size}" if len(qids) > page_size else ""
        fig.suptitle("Largest changes by question" + page_note + " · star marks the largest absolute jump in each row\nGreen = toward correct; red = toward wrong; pale yellow ≈ no change", fontsize=13)
        save(fig, out, "adjacent_layer_heatmap.png" if len(qids) <= page_size else f"heatmaps/page_{offset // page_size + 1:02d}.png", 180)

    for i, q in enumerate(qids):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
        adjacent_panel(axes[0], qm["repair"][i], qm["unrelated_wrong"][i], "Repair: correct donor → wrong run", False)
        adjacent_panel(axes[1], qm["reverse"][i], qm["unrelated_correct"][i], "Reverse: wrong donor → correct run", False)
        question = prompts[groups[q][0]["wrong_key"]]
        fig.suptitle(q + " · adjacent patch-site changes\n" + textwrap.fill(question, 130), fontsize=10)
        fig.supxlabel(f"Mean within this question; relevant donors only. Green = toward correct; red = toward wrong. Layer {n_layers} excluded. Control values are in the table and CSV.", fontsize=9)
        save(fig, out / "questions", q + "_adjacent.png", 170)


def selective_plots(data, out):
    records = data.get("selective") or []
    if not records:
        return
    curves = data.get("selective_k_curves") or []
    minima = data.get("selective_min_k") or []
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    styles = {"top_diff": ("-", GREEN), "bottom_diff": (":", "#8a4b08"), "random": ("--", "#777")}
    for ax, condition, title in [(axes[0], "repair", "Repair: correct token selected"),
                                 (axes[1], "reverse", "Reverse: wrong token selected")]:
        for kind, (ls, color) in styles.items():
            part = sorted((r for r in curves if r["condition"] == condition and r["channel_set"] == kind), key=lambda r: r["k"])
            if not part:
                continue
            ax.plot([r["k"] for r in part], [r["question_balanced_target_rate"] for r in part],
                    color=color, ls=ls, lw=2, marker="o", label=kind.replace("_", " "))
        ax.set(title=title, xlabel="Channels copied from donor (k)", ylabel="Question-balanced fraction",
               ylim=(-.02, 1.02), xscale="log")
        ax.grid(alpha=.15)
        ax.legend(fontsize=8)
    fig.suptitle("Selective residual patching · copying k of 1,024 channels at peak layers\n"
                 "top |donor−target| vs least-different vs random coordinates")
    save(fig, out, "k_target_rates.png", 180)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    for ax, condition, title in [(axes[0], "repair", "Repair recovery of whole-layer Δmargin"),
                                 (axes[1], "reverse", "Reverse recovery of whole-layer Δmargin")]:
        for kind, (ls, color) in styles.items():
            part = sorted((r for r in curves if r["condition"] == condition and r["channel_set"] == kind), key=lambda r: r["k"])
            part = [r for r in part if r["mean_recovery_fraction"] is not None]
            if not part:
                continue
            ax.plot([r["k"] for r in part], [r["mean_recovery_fraction"] for r in part],
                    color=color, ls=ls, lw=2, marker="o", label=kind.replace("_", " "))
        ax.axhline(1, color="0.6", lw=.8)
        ax.set(title=title, xlabel="Channels copied from donor (k)", ylabel="Mean Δmargin(k) / Δmargin(all)",
               xscale="log")
        ax.grid(alpha=.15)
        ax.legend(fontsize=8)
    fig.suptitle("How much of the full-layer effect is in the largest residual differences?")
    save(fig, out, "k_recovery.png", 180)

    if minima:
        fig, ax = plt.subplots(figsize=(8.5, 4.6), constrained_layout=True)
        repaired = [m["min_k_top_diff"] for m in minima if m["condition"] == "repair" and m["min_k_top_diff"] is not None]
        random_k = [m["min_k_random"] for m in minima if m["condition"] == "repair" and m["min_k_random"] is not None]
        bins = sorted({1, 8, 32, 128, 512, 1024} | set(repaired) | set(random_k))
        if repaired:
            ax.hist(repaired, bins=[0.5] + [b + 0.5 for b in bins], color=GREEN, alpha=.75, label="top |diff|")
        if random_k:
            ax.hist(random_k, bins=[0.5] + [b + 0.5 for b in bins], color="#777", alpha=.45, label="random")
        ax.set(xlabel="Smallest k that flips the target token", ylabel="Pairs", xscale="log",
               title="Smallest sufficient channel set (repair, peak layers)")
        ax.legend()
        save(fig, out, "min_k_to_flip.png", 180)

    counts = Counter()
    for r in records:
        for row in r.get("rankings") or []:
            if row["condition"] != "repair":
                continue
            for channel in row.get("top16") or []:
                counts[channel] += 1
    if counts:
        top = counts.most_common(24)
        fig, ax = plt.subplots(figsize=(10, 4.4), constrained_layout=True)
        ax.bar([str(i) for i, _ in top], [n for _, n in top], color="#3973a5")
        ax.set(xlabel="Residual channel index", ylabel="Times in top-16 |donor−target| (repair)",
               title="Are the same hidden coordinates informative across pairs?")
        ax.tick_params(axis="x", rotation=60)
        save(fig, out, "shared_top_channels.png", 180)

    scans = [s for r in records for s in r.get("single_channel") or [] if s["condition"] == "repair"]
    if scans:
        fig, ax = plt.subplots(figsize=(7.2, 5.2), constrained_layout=True)
        ax.scatter([s["abs_diff"] for s in scans], [s["delta_margin"] for s in scans], s=18, alpha=.45, c=GREEN)
        ax.axhline(0, color="black", lw=.7)
        ax.set(xlabel="|donor − target| on this channel", ylabel="Δmargin after patching only this channel",
               title="Single-channel repair patches (top-N scan)")
        ax.grid(alpha=.15)
        save(fig, out, "single_channel_scan.png", 180)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    source, out = Path(args.input).resolve(), output_dir(args.out)
    manifest = read_json(source / "analysis_manifest.json")
    require(sha(source / "summary.json") == manifest["summary_sha256"] and sha(source / "plot_data.json") == manifest["plot_data_sha256"], "Analysis changed; rerun summarize.py.")
    data, summary = read_json(source / "plot_data.json"), read_json(source / "summary.json")
    from common import frozen_inputs
    questions, prompt_rows = frozen_inputs()
    prompts = {key(r): r["question"] for r in prompt_rows}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    study_plots(data, summary, questions, out)
    competing_plot(data, prompts, out / "logit_lens")
    patch_plots(data, out / "patching")
    adjacent_plots(data, prompts, out / "adjacent_layers")
    selective_plots(data, out / "selective")
    print(f"Saved PNG plots to {out}")


if __name__ == "__main__":
    main()
