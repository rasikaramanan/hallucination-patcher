"""Figures for the DoLa write-up, from the downloaded Runs/ and Numerical/ files (no GPU).

  python Scripts/plots.py            # needs matplotlib (pinned in requirements.txt)

Writes PNG (200 dpi) and PDF to Runs/figures/:
  fig1_where_support_rises   patching repair jump vs logit-lens gap rise, per step (tuning half)
  fig2_tuning_sweep          exact match by contrast layer, dynamic buckets, greedy reference
  fig3_test_results          change vs own greedy with 95% CIs, test half and harm set
  fig4_lens_predicts_flips   whole-answer fix/break rates by the pair-level lens prediction (test)
  fig5_dynamic_layers        which layer dynamic DoLa picks inside each bucket (tuning)
The numbers behind each figure are in the CSV/JSON files they read.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import parse_config  # noqa: E402

# Reference palette (dataviz skill), light mode; blue/orange validated as a pair.
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#b9b7ae"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 1,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-", "legend.frameon": False,
    "text.color": INK, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round"})


def style(ax, left=True):
    ax.spines["left"].set_visible(left)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / f"{name}.png")


def bar_width(ax, fig, px=24, slots=1):
    """Data-unit width for a bar of `px` screen pixels (at 100 dpi), capped at 80% of a slot."""
    fig.canvas.draw()
    x0, x1 = ax.get_xlim()
    width_px = ax.get_window_extent().width / fig.dpi * 100
    return min(px * (x1 - x0) / width_px, 0.8 / slots)


def fig1(config, chosen, out):
    split = json.loads(config.split_file.read_text(encoding="utf-8"))
    tuning = set(split["tuning"])
    jumps = defaultdict(list)
    with (config.numerical / "mechanistic_adjacent_question_means.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["condition"] == "repair" and r["question_id"] in tuning:
                jumps[int(r["layer"])].append(float(r["mean_margin_jump"]))
    patch = {L: sum(v) / len(v) for L, v in jumps.items()}
    lens_s = json.loads((config.runs / "lens_rise" / "tuning" / "summary.json").read_text(encoding="utf-8"))
    lens = {int(L): v for L, v in lens_s["mean_gap_rise_by_layer"].items()}
    steps = sorted(set(patch) & set(lens))
    test_path = config.runs / "lens_rise" / "test" / "summary.json"
    test_peak = (json.loads(test_path.read_text(encoding="utf-8"))["peak_step"].replace("->", "→")
                 if test_path.is_file() else "n/a")

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True)
    panels = [(axes[0], patch, BLUE, "Activation patching: mean jump in repaired margin per step",
               f"{len(tuning)} tuning questions, repair condition (teammate's patching runs)", chosen["fixed_causal"]["layer"]),
              (axes[1], lens, ORANGE, "Logit lens: mean rise in the correct-vs-wrong gap per step",
               f"{lens_s['n_reproduced']} of {lens_s['n_pairs']} tuning pairs that reproduce on this GPU"
               f" (test half peaks at the same step: {test_peak})",
               chosen["fixed_lens_rise"]["layer"])]
    for ax, data, color, title, sub, M in panels:
        style(ax)
        peak = M + 1
        ax.bar(steps, [data[L] for L in steps], width=0.62, color=[color if L == peak else color + "66" for L in steps],
               linewidth=0)
        ax.axhline(0, color=AXIS, linewidth=1)
        ax.set_title(title, pad=14)
        ax.text(0, 1.02, sub, transform=ax.transAxes, color=INK2, fontsize=8, va="bottom")
        ax.set_ylabel("logits per step")
        right = peak <= steps[-1] - 4
        ax.annotate(f"peak {peak - 1}→{peak}: {data[peak]:+.2f}\ncontrast layer M = {M}", xy=(peak, data[peak]),
                    xytext=(10 if right else -10, -2), textcoords="offset points", ha="left" if right else "right",
                    va="top", color=INK, fontsize=8)
    axes[1].set_xticks(steps[::2])
    axes[1].set_xticklabels([f"{L - 1}→{L}" for L in steps[::2]])
    axes[1].set_xlabel("step between consecutive layers (layer L−1 → L)")
    fig.tight_layout(h_pad=1.6)
    save(fig, out, "fig1_where_support_rises")
    return steps, patch, lens


def fig2(config, chosen, out):
    with (config.runs / "selection" / "tuning_sweep.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    n = int(rows[0]["n_prompts"])
    greedy = 100 * int(rows[0]["greedy_exact_match"]) / n
    fixed = {int(r["setting"]): 100 * int(r["exact_match"]) / n for r in rows if r["arm"] == "dola-fixed"}
    buckets = [(r["setting"], 100 * int(r["exact_match"]) / n) for r in rows if r["arm"] == "dola-dynamic"]
    layers = sorted(fixed)

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    style(ax)
    ax.axhline(greedy, color=INK2, linewidth=1)
    ax.text(layers[-1] + 3.0, greedy + 0.15, f"greedy {greedy:.1f}%", va="bottom", ha="right", color=INK2, fontsize=8)
    for i, (b, em) in enumerate(buckets):
        lo, hi = map(int, b.split("-"))
        ax.plot([lo - 0.3, hi + 0.3], [em, em], color=ORANGE, linewidth=2.5, label="dynamic DoLa (bucket)" if i == 0 else None)
        ax.text((lo + hi) / 2, em - 0.45, b.replace("-", "–"), ha="center", va="top", color=INK2, fontsize=7.5)
    ax.plot(layers, [fixed[L] for L in layers], color=BLUE, linewidth=2, marker="o", markersize=5,
            markerfacecolor=BLUE, markeredgecolor=SURFACE, markeredgewidth=1.5, label="fixed DoLa, contrast layer M")
    marks = [(chosen["fixed_best"]["layer"], "best"), (chosen["fixed_causal"]["layer"], "causal"),
             (chosen["fixed_lens_rise"]["layer"], "lens-rise")]
    for L, name in marks:
        ax.plot([L], [fixed[L]], marker="o", markersize=9, markerfacecolor=BLUE, markeredgecolor=SURFACE, markeredgewidth=2)
        last = L >= layers[-1] - 2          # the late-layer label goes to the right, clear of the 20-25 bucket
        ax.annotate(f"{name} M={L}\n{fixed[L]:.1f}%", xy=(L, fixed[L]), xytext=(9, 3) if last else (0, 9),
                    textcoords="offset points", ha="left" if last else "center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(layers)
    ax.set_xlim(layers[0] - 0.8, layers[-1] + 3.2)
    ax.set_ylim(min(fixed.values()) - 2.2, greedy + 1.6)
    ax.set_xlabel("contrast (premature) layer M")
    ax.set_ylabel("exact match on tuning prompts (%)")
    ax.set_title("Tuning half: every DoLa setting is below greedy", pad=14)
    ax.text(0, 1.02, f"{n} prompts (132 questions × 6 wordings); alpha 0.1, no repetition penalty", transform=ax.transAxes,
            color=INK2, fontsize=8, va="bottom")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    save(fig, out, "fig2_tuning_sweep")


def fig3(config, chosen, out):
    order = [("fixed best", f"fixed best (M={chosen['fixed_best']['layer']})", GRAY),
             ("fixed causal", f"fixed causal (M={chosen['fixed_causal']['layer']})", BLUE),
             ("dynamic", f"dynamic ({chosen['dynamic_bucket']['bucket'].replace('-', '–')})", GRAY),
             ("random", f"random ({chosen['random']['layer_range'].replace('-', '–')})", GRAY),
             ("fixed lens-rise", f"fixed lens-rise (M={chosen['fixed_lens_rise']['layer']})", ORANGE),
             ("noise floor", "noise floor (other GPU's greedy)", AXIS)]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), sharey=True)
    for ax, set_name, title in ((axes[0], "test", "Test half"), (axes[1], "always_correct", "Harm set (always-correct)")):
        comp = json.loads((config.runs / "evaluation" / set_name / "comparison.json").read_text(encoding="utf-8"))
        by_role = {r["role"]: r for r in comp["runs"]}
        style(ax, left=False)
        ax.grid(False)
        ax.grid(True, axis="x")
        ax.axvline(0, color=INK2, linewidth=1)
        for y, (role, label, color) in enumerate(order):
            r = by_role[role]
            ax.plot([r["ci95_low_pp"], r["ci95_high_pp"]], [y, y], color=color, linewidth=2)
            ax.plot([r["delta_pp"]], [y], marker="o", markersize=7, color=color, markeredgecolor=SURFACE, markeredgewidth=2)
            ax.text(1.02, y, f"{r['delta_pp']:+.1f}".replace("-", "−"), transform=ax.get_yaxis_transform(), va="center", ha="left",
                    fontsize=8, color=INK if role in ("fixed causal", "fixed lens-rise") else INK2)
        b = comp["baseline"]
        ax.set_title(title, pad=14)
        ax.text(0, 1.02, f"{b['n_prompts']} prompts; own greedy {b['exact_match']} correct", transform=ax.transAxes,
                color=INK2, fontsize=8, va="bottom")
        ax.set_xlim(-15, 2.5)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([label for _, label, _ in order])
    axes[0].invert_yaxis()
    fig.supxlabel("change in exact match vs own greedy (percentage points, dot = estimate, line = 95% CI)",
                  fontsize=9, color=INK2)
    fig.tight_layout(w_pad=3)
    save(fig, out, "fig3_test_results")


def fig4(config, out):
    analysis = json.loads((config.runs / "analysis" / "analysis.json").read_text(encoding="utf-8"))
    arms = ["fixed best", "fixed causal", "fixed lens-rise", "random"]
    labels = {"fixed best": "best\n(M=9)", "fixed causal": "causal\n(M=15)", "fixed lens-rise": "lens-rise\n(M=24)",
              "random": "random\n(per question)"}
    cells = defaultdict(dict)
    for r in analysis["layer_pairs"]:
        flag = [k for k in r if k.startswith("lens_predicts_")][0]
        cells[(r["arm"], r["run"])][r[flag]] = (r["prompts"], r.get("fixed", r.get("broken")))
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), sharey=True)
    for ax, run, title in ((axes[0], "wrong_run", "Greedy-wrong answers that DoLa fixed"),
                           (axes[1], "correct_run", "Greedy-right answers that DoLa broke")):
        style(ax)
        x = list(range(len(arms)))
        ax.set_xlim(-0.6, len(arms) - 0.4)
        w = bar_width(ax, fig, px=22, slots=2)
        for offset, predicted, color, name in ((-w / 2 - 0.01, True, BLUE, "lens: the contrast can flip this pair"),
                                               (w / 2 + 0.01, False, GRAY, "lens: it cannot")):
            vals = [100 * cells[(a, run)][predicted][1] / cells[(a, run)][predicted][0] for a in arms]
            ax.bar([i + offset for i in x], vals, width=w, color=color, linewidth=0, label=name)
            for i, v in zip(x, vals):
                ax.text(i + offset, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5, color=INK2)
        ax.set_xticks(x)
        ax.set_xticklabels([labels[a] for a in arms])
        ax.set_title(title, pad=8)
        ax.set_ylim(0, 112)
    axes[0].set_ylabel("share of prompts (%)")
    axes[0].legend(loc="upper left", fontsize=7.5, bbox_to_anchor=(0, 1.0))
    fig.text(0.01, -0.03, "Test pairs that reproduce on this GPU; prompts counted when their own-greedy label matches the "
             "pair role. Counts per bar are in Runs/analysis/layer_pairs.csv.", fontsize=7.5, color=INK2)
    fig.tight_layout(w_pad=3)
    save(fig, out, "fig4_lens_predicts_flips")


def fig5(config, chosen, out):
    with (config.runs / "selection" / "tuning_sweep.csv").open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["arm"] == "dola-dynamic"]
    n = int(rows[0]["n_prompts"])
    fig, axes = plt.subplots(1, len(rows), figsize=(7.6, 2.4), sharey=True)
    for ax, r in zip(axes, rows):
        counts = {int(k): v for k, v in json.loads(r["layer_counts"]).items()}
        total = sum(counts.values())
        lo, hi = map(int, r["setting"].split("-"))
        layers = list(range(lo, hi + 1))
        shares = [100 * counts.get(L, 0) / total for L in layers]
        style(ax)
        ax.bar(layers, shares, width=0.6, color=BLUE if r["setting"] == chosen["dynamic_bucket"]["bucket"] else BLUE + "88",
               linewidth=0)
        top = max(range(len(layers)), key=lambda i: shares[i])
        ax.text(layers[top], shares[top] + 2, f"{shares[top]:.0f}%", ha="center", va="bottom", fontsize=7.5, color=INK2)
        ax.set_xticks(layers)
        mark = " (chosen)" if r["setting"] == chosen["dynamic_bucket"]["bucket"] else ""
        ax.set_title(f"bucket {r['setting'].replace('-', '–')}{mark}\n{100 * int(r['exact_match']) / n:.1f}% exact match", fontsize=8.5)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("share of DoLa steps (%)")
    fig.text(0.5, -0.06, "layer picked by maximum Jensen–Shannon divergence from the final layer (tuning half)",
             ha="center", fontsize=8, color=INK2)
    fig.tight_layout(w_pad=1.2)
    save(fig, out, "fig5_dynamic_layers")


def main():
    config = parse_config(["paths"], description=__doc__)
    chosen = json.loads((config.numerical / "chosen_layers.json").read_text(encoding="utf-8"))
    out = config.runs / "figures"
    fig1(config, chosen, out)
    fig2(config, chosen, out)
    fig3(config, chosen, out)
    fig4(config, out)
    fig5(config, chosen, out)


if __name__ == "__main__":
    main()
