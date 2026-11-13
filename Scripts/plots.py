"""Figures for the DoLa write-up, from the downloaded Runs/ and Numerical/ files (no GPU).

  python Scripts/plots.py            # needs matplotlib (pinned in requirements.txt)

Writes PNG (200 dpi) and PDF to Runs/figures/:
  fig1_where_support_rises   patching repair jump vs logit-lens gap rise, per step (tuning half)
  fig2_tuning_sweep          exact match by contrast layer, dynamic buckets, greedy reference
  fig3_test_results          change vs own greedy with 95% CIs, test half and harm set
  fig4_lens_predicts_flips   whole-answer fix/break rates by the pair-level lens prediction (test)
  fig5_dynamic_layers        which layer dynamic DoLa picks inside each bucket (tuning)
  fig6_patching_controls     patching hit rate per layer: repair/reverse vs the unrelated-donor controls
  fig7_question_heatmaps/    per-question repair and reverse jumps by step, 40 questions per page
                             (page_NN.png + all pages in one PDF), plus overview.png sorted by repair peak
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
               f"{len(tuning)} tuning questions, repair condition (this study's patching, patch.py)", chosen["fixed_causal"]["layer"]),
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
    merged = {}
    for L, name in marks:                  # arms that share a layer get one label
        merged.setdefault(L, []).append(name)
    late = sorted(L for L in merged if L >= layers[-1] - 2)
    for L, names in merged.items():
        ax.plot([L], [fixed[L]], marker="o", markersize=9, markerfacecolor=BLUE, markeredgecolor=SURFACE, markeredgewidth=2)
        text = f"{' = '.join(names)} M={L}\n{fixed[L]:.1f}%"
        if L in late:                      # late labels sit in the right margin, kept >= 2 points apart
            ys = {}
            for M in sorted(late, key=lambda M: -fixed[M]):
                y = fixed[M] if not ys else min(fixed[M], min(ys.values()) - 2.0)
                ys[M] = y
            ax.annotate(text, xy=(L, fixed[L]), xytext=(layers[-1] + 0.7, ys[L]), textcoords="data", ha="left",
                        va="center", fontsize=8, color=INK, arrowprops=dict(arrowstyle="-", color=AXIS, linewidth=0.8))
        else:
            ax.annotate(text, xy=(L, fixed[L]), xytext=(0, 9), textcoords="offset points", ha="center", va="bottom",
                        fontsize=8, color=INK)
    ax.set_xticks(layers)
    ax.set_xlim(layers[0] - 0.8, layers[-1] + 3.2)
    ax.set_ylim(min(fixed.values()) - 2.8, greedy + 1.6)
    ax.set_xlabel("contrast (premature) layer M")
    ax.set_ylabel("exact match on tuning prompts (%)")
    ax.set_title("Tuning half: every DoLa setting is below greedy", pad=14)
    ax.text(0, 1.02, f"{n} prompts ({n // 6} questions × 6 wordings); alpha 0.1, no repetition penalty", transform=ax.transAxes,
            color=INK2, fontsize=8, va="bottom")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    save(fig, out, "fig2_tuning_sweep")


def fig3(config, chosen, out):
    order = [("fixed best", f"fixed best (M={chosen['fixed_best']['layer']})", GRAY),
             ("fixed causal", f"fixed causal (M={chosen['fixed_causal']['layer']})", BLUE),
             ("dynamic", f"dynamic ({chosen['dynamic_bucket']['bucket'].replace('-', '–')})", GRAY),
             ("random", f"random ({chosen['random']['layer_range'].replace('-', '–')})", GRAY),
             ("fixed lens-rise", f"fixed lens-rise (M={chosen['fixed_lens_rise']['layer']})", ORANGE),
             ("noise floor", "noise floor (other GPU's greedy)", AXIS)]
    comps = {s: json.loads((config.runs / "evaluation" / s / "comparison.json").read_text(encoding="utf-8"))
             for s in ("test", "always_correct")}
    # A noise-floor row only means something when the reference answers come from another GPU. When the
    # reference IS this pod's greedy (no answer differs), drop the row instead of plotting a fake 0.
    if all(next(r for r in c["runs"] if r["role"] == "noise floor")["changed_answers"] == 0 for c in comps.values()):
        order = [o for o in order if o[0] != "noise floor"]
    low = min(r["ci95_low_pp"] for c in comps.values() for r in c["runs"])
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), sharey=True)
    for ax, set_name, title in ((axes[0], "test", "Test half"), (axes[1], "always_correct", "Harm set (always-correct)")):
        comp = comps[set_name]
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
        ax.set_xlim(min(-15, 5 * (low // 5)), 2.5)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([label for _, label, _ in order])
    axes[0].invert_yaxis()
    fig.supxlabel("change in exact match vs own greedy (percentage points, dot = estimate, line = 95% CI)",
                  fontsize=9, color=INK2)
    fig.tight_layout(w_pad=3)
    save(fig, out, "fig3_test_results")


def fig4(config, chosen, out):
    analysis = json.loads((config.runs / "analysis" / "analysis.json").read_text(encoding="utf-8"))
    arms = ["fixed best", "fixed causal", "fixed lens-rise", "random"]
    labels = {"fixed best": f"best\n(M={chosen['fixed_best']['layer']})",
              "fixed causal": f"causal\n(M={chosen['fixed_causal']['layer']})",
              "fixed lens-rise": f"lens-rise\n(M={chosen['fixed_lens_rise']['layer']})",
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


def fig6(config, chosen, out):
    """Patching hit rate per layer, question-balanced, real donor vs unrelated donor (Runs/patching/all/analysis.json)."""
    path = config.runs / "patching" / "all" / "analysis.json"
    if not path.is_file():
        print("skip fig6: run patch_analysis.py first")
        return
    a = json.loads(path.read_text(encoding="utf-8"))
    rates = a["hit_rate_by_layer_question_balanced"]
    layers = sorted(int(L) for L in rates["repair"])
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), sharey=True)
    panels = ((axes[0], "repair", "unrelated_wrong", "Repair", "wrong wording; hit = the correct token",
               "donor = correct wording", "donor = unrelated question"),
              (axes[1], "reverse", "unrelated_correct", "Reverse", "correct wording; hit = the wrong token",
               "donor = wrong wording", "donor = unrelated question"))
    for ax, real, ctrl, title, sub, real_name, ctrl_name in panels:
        style(ax)
        for cond, color, name in ((real, BLUE, real_name), (ctrl, GRAY, ctrl_name)):
            ys = [100 * rates[cond][str(L)] for L in layers]
            ax.plot(layers, ys, color=color, linewidth=2, label=name)
            ax.text(layers[-1] + 0.4, ys[-1], f"{ys[-1]:.0f}%", va="center", ha="left", fontsize=7.5, color=INK2)
        M = chosen["fixed_causal"]["layer"]
        ax.axvline(M + 1, color=AXIS, linewidth=1, linestyle=(0, (3, 3)))
        ax.text(M + 1 - 0.3, 96, f"repair peak\n{M}→{M + 1}", ha="right", va="top", fontsize=7.5, color=INK2)
        ax.set_title(title, pad=14)
        ax.text(0, 1.02, f"target: {sub}", transform=ax.transAxes, color=INK2, fontsize=8, va="bottom")
        ax.set_xticks([1, 5, 10, 15, 20, 26])
        ax.set_xlim(0.5, layers[-1] + 2.5)
        ax.set_ylim(0, 105)
        ax.set_xlabel("patched layer L")
        ax.legend(loc="upper left", fontsize=7.5, bbox_to_anchor=(0, 0.9))
    axes[0].set_ylabel("share of trials that flip the answer token (%)")
    c = a["controls"]
    fig.text(0.01, -0.04, f"{a['n_reproduced']} pairs, {a['n_questions']} questions; mean over layers 1–{layers[-1] - 1}: "
             f"repair − control {100 * c['repair - unrelated_wrong']['estimate']:+.1f} pp "
             f"[{100 * c['repair - unrelated_wrong']['ci95'][0]:+.1f}, {100 * c['repair - unrelated_wrong']['ci95'][1]:+.1f}], "
             f"reverse − control {100 * c['reverse - unrelated_correct']['estimate']:+.1f} pp "
             f"[{100 * c['reverse - unrelated_correct']['ci95'][0]:+.1f}, {100 * c['reverse - unrelated_correct']['ci95'][1]:+.1f}] "
             "(question bootstrap).\nAt layer 26 the output becomes the donor's own, so a same-question donor always hits and an unrelated one almost never does.",
             fontsize=7, color=INK2, wrap=True)
    fig.tight_layout(w_pad=2.5)
    save(fig, out, "fig6_patching_controls")


def fig7(config, chosen, out, per_page=40):
    """Per-question heatmaps of the mean adjacent jump (Numerical/mechanistic_adjacent_question_means.csv)."""
    import math
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.colors import TwoSlopeNorm
    data = defaultdict(lambda: defaultdict(dict))
    with (config.numerical / "mechanistic_adjacent_question_means.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["condition"] in ("repair", "reverse"):
                data[r["condition"]][r["question_id"]][int(r["layer"])] = float(r["mean_margin_jump"])
    questions = sorted(data["repair"])
    steps = sorted(next(iter(data["repair"].values())))
    values = sorted(abs(v) for c in data.values() for q in c.values() for v in q.values())
    vmax = values[int(0.99 * (len(values) - 1))]          # 99th percentile; larger values saturate (arrow on the bar)
    norm = TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax)
    cmap = plt.get_cmap("RdYlGn")
    ticks = [L for L in (2, 4, 8, 12, 16, 20, 24) if L in steps]
    settings = json.loads(config.settings_file.read_text(encoding="utf-8"))
    model = settings.get("model_label", settings["model_id"])
    folder = out / "fig7_question_heatmaps"
    folder.mkdir(parents=True, exist_ok=True)

    def draw(fig, axes, qs, labels=True):
        for ax, cond, title in ((axes[0], "repair", "Repair patches"), (axes[1], "reverse", "Reverse patches")):
            grid = [[data[cond][q][L] for L in steps] for q in qs]
            im = ax.imshow(grid, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest",
                           extent=(steps[0] - 0.5, steps[-1] + 0.5, len(qs) - 0.5, -0.5))
            for i, row in enumerate(grid):
                j = max(range(len(steps)), key=lambda k: (abs(row[k]), steps[k]))
                ax.plot(steps[j], i, marker="*", markersize=7 if labels else 3, color="#1b1f3b",
                        markeredgecolor="white", markeredgewidth=0.4 if labels else 0, linestyle="none")
            ax.set_title(title, loc="center", fontsize=10)
            ax.set_xticks(ticks)
            ax.set_xlabel("later patch layer L (compared with L−1)")
            ax.grid(False)
            ax.tick_params(length=0)
            if labels:
                ax.set_yticks(range(len(qs)))
                ax.set_yticklabels(qs, fontsize=7.5)
            else:
                ax.set_yticks([])
        cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.03, extend="both")
        cb.set_label("mean adjacent change in final correct-minus-wrong margin (logits)", fontsize=8)
        cb.outline.set_visible(False)

    pages = math.ceil(len(questions) / per_page)
    with PdfPages(folder / "all_pages.pdf") as pdf:
        for k in range(pages):
            qs = questions[k * per_page:(k + 1) * per_page]
            fig, axes = plt.subplots(1, 2, figsize=(11, 0.2 * len(qs) + 2.2), sharey=False)
            draw(fig, axes, qs)
            fig.suptitle(f"{model} · {len(questions)} questions with patching pairs · exact-match scoring\n"
                         f"Mean jump per question · page {k + 1}/{pages} · star marks the largest absolute jump in each row\n"
                         f"Green = toward correct; red = toward wrong; pale yellow ≈ no change "
                         f"(colour saturates at ±{vmax:.2f}, the 99th percentile)", fontsize=9.5)
            fig.savefig(folder / f"page_{k + 1:02d}.png", dpi=150, bbox_inches="tight")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

    def peak(q):
        row = data["repair"][q]
        return max(steps, key=lambda L: (abs(row[L]), L))
    ordered = sorted(questions, key=lambda q: (peak(q), q))
    fig, axes = plt.subplots(1, 2, figsize=(11, 9))
    draw(fig, axes, ordered, labels=False)
    M = chosen["fixed_causal"]["layer"]
    for ax in axes:
        ax.axvline(M + 1, color="#1b1f3b", linewidth=0.8, linestyle=(0, (3, 3)))
    fig.suptitle(f"{model} · all {len(questions)} questions, sorted by the step of their largest repair jump\n"
                 f"dashed line: tuning repair peak {M}→{M + 1} (causal contrast layer M = {M}); "
                 f"colour saturates at ±{vmax:.2f}", fontsize=9.5)
    fig.savefig(folder / "overview.png", dpi=170, bbox_inches="tight")
    fig.savefig(folder / "overview.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", folder, f"({pages} pages + overview)")


def main():
    config = parse_config(["paths"], description=__doc__)
    chosen = json.loads((config.numerical / "chosen_layers.json").read_text(encoding="utf-8"))
    out = config.runs / "figures"
    fig1(config, chosen, out)
    fig2(config, chosen, out)
    fig3(config, chosen, out)
    fig4(config, chosen, out)
    fig5(config, chosen, out)
    fig6(config, chosen, out)
    fig7(config, chosen, out)


if __name__ == "__main__":
    main()
