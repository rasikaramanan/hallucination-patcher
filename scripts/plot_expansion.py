"""Publish a dated plot gallery without replacing the original reference study."""
import argparse
from pathlib import Path
import shutil
import re
from datetime import date

from common import ROOT, STYLES, bind_manifest, key, normalize, read_json, read_jsonl, repo_relative, require, sha, write_csv, write_json
import plot as legacy
from plot import plt, np
from model_profiles import architecture, model_profile

BLUE, GREEN, RED, GOLD = '#3973a5', '#23856a', '#ae4a47', '#d49d36'


def publication_state(out):
    """Keep source bindings for staged exports in the ignored local workspace."""
    path = ROOT / 'runs/publication_bookkeeping' / out.name
    path.mkdir(parents=True, exist_ok=True)
    return path


def publish_answer_tables(source, out):
    for name in ('summary.json', 'question_metrics.json', 'question_metrics.csv', 'per_variant.csv'):
        shutil.copy2(source / 'analysis' / name, out / 'numerical' / ('answer_' + name))
    fields = ('question_id', 'variant_id', 'question', 'canonical_answer', 'generated_text',
              'strict_exact_match', 'clean_exact_match', 'finish_reason', 'at_token_limit')
    write_csv(out / 'numerical/answers.csv', [
        {k: row[k] for k in fields}
        for row in read_jsonl(source / 'analysis/scored_responses.jsonl')])


def publish_mechanistic_tables(run, out):
    for name in ('summary.json', 'pair_summary.csv', 'question_layer_rates.csv', 'largest_layer_jumps.csv',
                 'pair_largest_layer_jumps.csv', 'adjacent_question_means.csv'):
        shutil.copy2(run / 'analysis' / name, out / 'numerical' / ('mechanistic_' + name))
    for name in ('review_notes.json', 'eligibility_decisions.jsonl', 'pair_selection.json',
                 'candidate_spec.json', 'candidate_exclusions.json'):
        shutil.copy2(run / name, out / 'numerical' / name)
    capture = read_json(run / 'capture_manifest.json')
    fields = ('model_id', 'model_revision', 'backend', 'packages', 'dtype', 'parameter_tensor_dtypes',
              'probability_dtype', 'system_prompt', 'enable_thinking', 'temperature', 'generation_seed',
              'max_new_tokens', 'max_prompt_tokens', 'batch_size', 'eos_token_ids', 'execution', 'scope')
    settings = {k: capture[k] for k in fields}
    arch = architecture(capture)
    settings.update(arch)
    settings['model_label'] = model_profile(capture['model_id'])['label']
    settings['hardware'] = capture.get('hardware')
    settings['chat_template_sha256'] = capture.get('chat_template_sha256')
    settings['n_prompts'] = len(capture['prompt_keys'])
    settings['n_questions'] = settings['n_prompts'] // len(STYLES)
    settings['layers'] = arch['num_hidden_layers']
    settings['pair_selection_seed'] = read_json(run / 'pair_selection.json')['seed']
    settings['bootstrap'] = {'seed': 42, 'draws': 2000, 'unit': 'question group'}
    write_json(out / 'numerical/experiment_settings.json', settings)


def save(fig, out, name, model_label):
    path = out / 'plots' / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.get_layout_engine().set(rect=(0, .065, 1, .935))
    fig.text(.99, .003, f'{model_label} · 2,000 TriviaQA questions · normalized alias exact match',
             ha='right', va='bottom', fontsize=8, color='0.35')
    for ext in ('png', 'svg'):
        fig.savefig(path.with_suffix('.' + ext), dpi=180, bbox_inches='tight')
    plt.close(fig)


def answer_plots(source, out):
    model_label = model_profile(read_json(source / 'run_manifest.json')['model_id'])['label']
    bind_manifest(publication_state(out) / 'answer_source_manifest.json', {name: sha(source / 'analysis' / name)
                  for name in ('summary.json', 'question_metrics.json', 'scored_responses.jsonl')})
    summary = read_json(source / 'analysis/summary.json')
    groups = read_json(source / 'analysis/question_metrics.json')
    rows = read_jsonl(source / 'analysis/scored_responses.jsonl')
    n = len(groups)
    matrix = np.array([r['correct'] for r in groups], dtype=float)
    require(matrix.shape == (n, 6) and int(matrix.sum()) == summary['strict_correct'], 'Score totals mismatch')
    rng = np.random.default_rng(42)
    boot = np.concatenate([matrix[rng.integers(n, size=(100, n))].mean(axis=1) for _ in range(20)])
    bounds = np.quantile(boot, [.025, .975], axis=0) * 100
    accuracy = matrix.mean(axis=0) * 100
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    counts = [summary['correct_count_histogram'][str(i)] for i in range(7)]
    bars = axes[0].bar(range(7), counts, color=[RED] + [GOLD] * 5 + [GREEN])
    axes[0].bar_label(bars, padding=3)
    axes[0].set(title='Correctness across all six wordings', xlabel='Exact-match correct versions out of six',
                ylabel='Questions', xticks=range(7), ylim=(0, max(counts) * 1.15))
    bars = axes[1].bar(STYLES, accuracy, color=BLUE)
    axes[1].bar_label(bars, labels=[f'{v:.2f}%' for v in accuracy], padding=3)
    axes[1].set(title='Answer accuracy by wording', ylabel='Exact-match accuracy (%)', ylim=(0, max(16, accuracy.max() * 1.2)))
    axes[1].tick_params(axis='x', rotation=25)
    fig.suptitle(f'{n:,} questions · {6*n:,} prompts · {summary["mixed"]:,} mixed-correctness groups')
    save(fig, out, 'overview/correctness_overview', model_label)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    y = np.arange(6)
    axes[0].errorbar(accuracy, y, xerr=[accuracy - bounds[0], bounds[1] - accuracy],
                     fmt='o', capsize=4, color=BLUE)
    axes[0].set(yticks=y, yticklabels=[s.title() for s in STYLES], xlabel='Exact-match accuracy (%)',
                title='Accuracy with 95% bootstrap intervals', xlim=(0, max(bounds[1]) + 1))
    axes[0].invert_yaxis()
    delta = accuracy[1:] - accuracy[0]
    db = np.quantile((boot[:, 1:] - boot[:, :1]) * 100, [.025, .975], axis=0)
    axes[1].errorbar(delta, np.arange(5), xerr=[delta-db[0], db[1]-delta], fmt='o', capsize=4, color=GREEN)
    axes[1].axvline(0, color='0.6', ls='--')
    axes[1].set(yticks=np.arange(5), yticklabels=[s.title() for s in STYLES[1:]],
                xlabel='Accuracy difference from original (percentage points)', title='Paired differences, same questions')
    axes[1].invert_yaxis()
    fig.suptitle('Resample whole question groups · 2,000 draws · seed 42 · pointwise intervals')
    save(fig, out, 'accuracy/style_accuracy_and_differences', model_label)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    gains = [r['incorrect_to_correct_vs_original'] for r in summary['per_variant'][1:]]
    losses = [r['correct_to_incorrect_vs_original'] for r in summary['per_variant'][1:]]
    y = np.arange(5)
    axes[0].barh(y-.18, gains, height=.35, color=GREEN, label='Incorrect → correct')
    axes[0].barh(y+.18, -np.array(losses), height=.35, color=RED, label='Correct → incorrect')
    for i, (g, l) in enumerate(zip(gains, losses)):
        axes[0].text(g+1, i-.18, str(g), va='center', fontsize=9)
        axes[0].text(-l-1, i+.18, str(l), va='center', ha='right', fontsize=9)
    axes[0].axvline(0, color='0.4', lw=.8)
    axes[0].set(yticks=y, yticklabels=STYLES[1:], xlabel=f'Question pairs per style (out of {n:,})',
                title='Correctness flips relative to original', xlim=(-max(losses)-22, max(gains)+22), ylim=(-1, 4.6))
    axes[0].legend(loc='lower right', fontsize=8)
    original = matrix[:, 0].astype(bool)
    paraphrases = matrix[:, 1:].astype(bool)
    transitions = np.array([[np.sum(~original[:, None] & ~paraphrases), np.sum(~original[:, None] & paraphrases)],
                            [np.sum(original[:, None] & ~paraphrases), np.sum(original[:, None] & paraphrases)]])
    im = axes[1].imshow(transitions / (5*n) * 100, cmap='Blues', vmin=0, vmax=100)
    for i in range(2):
        for j in range(2):
            v = transitions[i, j]
            axes[1].text(j, i, f'{v:,}\n{v/(5*n):.2%} of all pairs', ha='center', va='center',
                         color='white' if v/(5*n) > .5 else 'black')
    axes[1].set(xticks=[0, 1], xticklabels=['Incorrect', 'Correct'], yticks=[0, 1], yticklabels=['Incorrect', 'Correct'],
                xlabel='Paraphrased answer', ylabel='Original answer', title=f'All {5*n:,} original–paraphrase pairs')
    save(fig, out, 'sensitivity/correctness_transitions', model_label)

    by_key = {key(r): normalize(r['generated_text']) for r in rows}
    changes = [sum(by_key[g['question_id']+'__'+s] != by_key[g['question_id']+'__original'] for g in groups) for s in STYLES[1:]]
    flips = np.array(gains) + losses
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    x = np.arange(5)
    for values, shift, color, label in [(np.array(changes)/n*100, -.18, BLUE, 'Normalized answer string changes'),
                                       (flips/n*100, .18, GOLD, 'Exact-match correctness flips')]:
        bars = axes[0].bar(x+shift, values, width=.35, color=color, label=label)
        axes[0].bar_label(bars, fmt='%.1f', padding=3, fontsize=8)
    axes[0].set(xticks=x, xticklabels=STYLES[1:], ylabel='Original–paraphrase pairs (%)', ylim=(0, 100),
                title='Answer changes and correctness flips')
    axes[0].tick_params(axis='x', rotation=25)
    axes[0].legend(fontsize=8)
    counts = [sum(g['n_distinct_answers'] == i for g in groups) for i in range(1, 7)]
    bars = axes[1].bar(range(1, 7), counts, color=BLUE)
    axes[1].bar_label(bars, padding=3)
    axes[1].set(xticks=range(1, 7), xlabel='Distinct normalized answer strings across six wordings',
                ylabel='Questions', title='Answer diversity', ylim=(0, max(counts)*1.18))
    fig.suptitle('String differences do not establish semantic disagreement')
    save(fig, out, 'sensitivity/answer_consistency', model_label)

    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    joint = np.zeros((7, 6), dtype=int)
    for g in groups:
        joint[g['n_correct'], g['n_distinct_answers']-1] += 1
    im = ax.imshow(np.log1p(joint), aspect='auto', cmap='Blues')
    for i in range(7):
        for j in range(6):
            ax.text(j, i, str(joint[i, j]), ha='center', va='center',
                    color='white' if np.log1p(joint[i, j]) > np.log1p(joint.max())*.6 else 'black')
    ax.set(xticks=range(6), xticklabels=range(1, 7), yticks=range(7),
           xlabel='Distinct normalized answers', ylabel='Exact-match correct versions out of six',
           title='Correctness and answer diversity · cell labels are question counts')
    fig.colorbar(im, ax=ax, label='log(1 + question count)')
    save(fig, out, 'sensitivity/correctness_vs_diversity', model_label)

    cohorts = [('Original 100', summary['subsets']['original_100']), ('Original 500', summary['subsets']['original_500']),
               ('Added 1,500', summary['subsets']['added_1500']), ('All 2,000', summary),
               ('Source unflagged', summary['subsets']['source_unflagged'])]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for ax, title, values in [(axes[0], 'All-wording exact-match accuracy', [s['strict_accuracy']*100 for _, s in cohorts]),
                              (axes[1], 'Mixed-correctness question groups', [s['mixed']/s['n_questions']*100 for _, s in cohorts])]:
        bars = ax.barh([f'{label}\n(n={s["n_questions"]:,})' for label, s in cohorts], values, color=BLUE)
        ax.bar_label(bars, fmt='%.2f%%', padding=4)
        ax.set(title=title, xlabel='Percent', xlim=(0, max(values)+4))
        ax.invert_yaxis()
    fig.suptitle('Descriptive cohort comparison · original 100 ⊂ original 500 ⊂ all 2,000; cohorts overlap')
    save(fig, out, 'accuracy/cohort_comparison', model_label)
    publish_answer_tables(source, out)


def mechanism_plots(source, run, out):
    analysis = run / 'analysis'
    require(read_json(run / 'capture_manifest.json')['source_sha256']['inference/responses.jsonl']
            == sha(source / 'inference/responses.jsonl'), 'Mechanistic results belong to another answer run')
    manifest = read_json(analysis / 'analysis_manifest.json')
    require(sha(analysis / 'summary.json') == manifest['summary_sha256'] and
            sha(analysis / 'plot_data.json') == manifest['plot_data_sha256'], 'Mechanistic plot inputs changed')
    bind_manifest(publication_state(out) / 'mechanistic_source_manifest.json', {
        name: manifest[name] for name in ('summary_sha256', 'plot_data_sha256')})
    data, summary = read_json(analysis / 'plot_data.json'), read_json(analysis / 'summary.json')
    questions = {r['question_id']: r for r in read_jsonl(source / 'inputs/questions.jsonl')}
    prompts = {key(r): r['question'] for r in read_jsonl(source / 'inputs/prompts.jsonl')}
    # Only the logit-lens chart is needed here; preserve the answer-only overview.
    capture = read_json(run / 'capture_manifest.json')
    legacy.FIGURE_CONTEXT = model_profile(capture['model_id'])['label'] + ' · 2,000-question run · exact-match scoring'
    lens_out = run / 'rendered'
    legacy.study_plots(data, summary, questions, lens_out, 'analysis_correct', 'Exact-match')
    shutil.copytree(lens_out / 'logit_lens', out / 'plots/logit_lens', dirs_exist_ok=True)
    legacy.competing_plot(data, prompts, out / 'plots/logit_lens')
    legacy.patch_plots(data, out / 'plots/patching', heatmap_page_size=40)
    legacy.adjacent_plots(data, prompts, out / 'plots/adjacent_layers', heatmap_page_size=40)
    publish_mechanistic_tables(run, out)


def gallery(out, source, run):
    summary = read_json(source / 'analysis/summary.json')
    manifest = read_json(source / 'run_manifest.json')
    profile = model_profile(manifest['model_id'])
    n_layers = architecture(manifest)['num_hidden_layers']
    stamp = re.search(r'(\d{4})(\d{2})(\d{2})$', out.name)
    run_date = '-'.join(stamp.groups()) if stamp else date.today().isoformat()
    flips = summary['correct_to_incorrect_pairs'] + summary['incorrect_to_correct_pairs']
    text = [f'# 2,000-question evaluation — {run_date}', '',
            f'{profile["label"]}, original BF16 checkpoint on {manifest["backend"]}; 12,000 prompts. These results belong to the expanded run. '
            'The original 100-question figures remain in `../plots/`.', '',
            '**Scoring:** normalized exact match against canonical answers and supplied aliases. '
            'These are not the original study’s reviewed accuracy labels. '
            'Answer-string changes do not necessarily indicate semantic disagreement.', '',
            f'Overall accuracy: **{summary["strict_accuracy"]:.3%}**. Mixed correctness: **{summary["mixed"]}/{summary["n_questions"]}**. '
            f'Correctness flips: **{flips:,}/{summary["original_paraphrase_pairs"]:,}**; '
            f'normalized answer changes: **{summary["changed_answer_pairs"]:,}/{summary["original_paraphrase_pairs"]:,}**.', '']
    mech = out / 'numerical/mechanistic_summary.json'
    if mech.exists():
        s = read_json(mech)
        text += [f'Layer capture covers **{s["study"]["n_evaluated_prompts"]:,} prompts × {n_layers} layers**. '
                 f'Patching covers **{s["patching"]["n_pairs"]:,} eligible pairs from {s["patching"]["n_question_groups"]} questions**, '
                 f'with **{s["patching"]["total_interventions"]:,} interventions**.', '',
                 'Patching uses EM-defined groups with a separate assistant eligibility review. Source-flagged groups, '
                 'ambiguous answer/alias cases, non-direct answers, truncated outputs, and unsupported EOS divergences '
                 'are excluded. Donors come from always-EM-correct, source-unflagged groups and must match their '
                 'canonical answer. Seed 42 selects among five nearest prompt lengths. This is a conservative '
                 'extension, not an exact replication of the original reviewed pair selection.', '',
                 f'Layer {n_layers} is a direct donor-readout replacement and is excluded from peak searches. '
                 'Aggregate rates weight questions equally; per-question panels average that question’s pairs. '
                 'Patch success means the selected divergent token wins, not that the complete answer becomes correct; '
                 'full continuations are measured only for the Piano/trumpet case. '
                 'Logit-lens curves are descriptive token readouts, not causal localization or full-answer probabilities.', '',
                 'Heatmaps are paginated in sorted question-ID order, 40 questions per page. '
                 'Every eligible question also has an individual adjacent-layer figure.', '']
        if not s['patching']['n_pairs']:
            text += ['No eligible patch pairs were found. Layer readouts remain available; patching rates are undefined.', '']
        if not s['patching']['piano_continuations']:
            text += ['The Piano continuation example has no eligible pair in this run.', '']
    comparison = out / 'comparison/comparison.json'
    if comparison.exists():
        paired = read_json(comparison)
        require(paired['candidate']['model_id'] == manifest['model_id']
                and paired['candidate']['model_revision'] == manifest['model_revision']
                and paired['n_prompts'] == summary['n_prompts'], 'Comparison belongs to another evaluation')
        metrics = {r['metric']: r for r in paired['metrics']}
        require(abs(metrics['strict_accuracy']['candidate'] - summary['strict_accuracy']) < 1e-12,
                'Comparison accuracy differs from this evaluation')
        baseline = paired['baseline']
        text += ['## Comparison with the saved baseline', '',
                 f'Compared with **{baseline["model_id"]} / {baseline["backend"]}** on the identical 2,000 questions '
                 'and 12,000 wordings. Differences are candidate minus baseline in percentage points; '
                 '95% intervals use 2,000 paired question-level bootstrap draws, seed 42.', '',
                 '| Metric | Baseline | This run | Difference (95% interval) |',
                 '| --- | ---: | ---: | ---: |']
        for name in ('strict_accuracy', 'original_accuracy', 'paraphrase_accuracy', 'mixed_rate'):
            r = metrics[name]
            text.append(f'| {name.replace("_", " ")} | {r["baseline"]:.3%} | {r["candidate"]:.3%} | '
                        f'{r["difference"]*100:+.2f} ({r["difference_ci_low"]*100:+.2f} to {r["difference_ci_high"]*100:+.2f}) |')
        text += ['', '[Comparison figure](comparison/comparison.png), [full metric table](comparison/comparison.csv), '
                 '[paired question table](comparison/paired_questions.csv), and [settings and intervals](comparison/comparison.json). '
                 'Both model and backend differ. Token IDs and layer numbers are model-specific, and mechanistic eligible sets may differ.', '']
    text += ['## Files to use', '',
             'For a quick handoff, share this folder. Start with the figures and summary tables; '
             'the following files support inspection and further analysis without model inference.', '',
             '| File in `numerical/` | Use |', '| --- | --- |',
             '| [answers.csv](numerical/answers.csv) | All 12,000 question wordings, reference answers, model answers, and exact-match scores |',
             '| [answer_summary.json](numerical/answer_summary.json) | Overall accuracy, sensitivity, cohort comparisons, and bootstrap intervals |',
             '| [answer_per_variant.csv](numerical/answer_per_variant.csv) | Accuracy and correctness flips by paraphrase style |',
             '| [answer_question_metrics.csv](numerical/answer_question_metrics.csv) | One row per question for filtering and spreadsheet analysis |',
             '| [answer_question_metrics.json](numerical/answer_question_metrics.json) | Same question metrics plus the six per-wording correctness labels |']
    if mech.exists():
        text += ['| [mechanistic_summary.json](numerical/mechanistic_summary.json) | Layer and patching summary statistics |',
                 '| [mechanistic_question_layer_rates.csv](numerical/mechanistic_question_layer_rates.csv) | Repair, reverse, and control rates by question and layer |',
                 '| [mechanistic_pair_summary.csv](numerical/mechanistic_pair_summary.csv) | Repair/reverse outcomes for each selected pair |',
                 '| [mechanistic_adjacent_question_means.csv](numerical/mechanistic_adjacent_question_means.csv) | Mean margin changes between consecutive layers |',
                 '| [mechanistic_largest_layer_jumps.csv](numerical/mechanistic_largest_layer_jumps.csv), [mechanistic_pair_largest_layer_jumps.csv](numerical/mechanistic_pair_largest_layer_jumps.csv) | Largest layer changes per question and pair |',
                 '| [pair_selection.json](numerical/pair_selection.json), [candidate_spec.json](numerical/candidate_spec.json) | Selected pairs, donors, and candidate tokens |',
                 '| [eligibility_decisions.jsonl](numerical/eligibility_decisions.jsonl), [review_notes.json](numerical/review_notes.json), [candidate_exclusions.json](numerical/candidate_exclusions.json) | Inclusion/exclusion decisions and reasons |',
                 '| [experiment_settings.json](numerical/experiment_settings.json) | Model revision, generation settings, packages, and seeds |']
    text += ['', 'Join answer/question tables on `question_id` (and `variant_id` for individual answers); '
             'join pair tables on `pair_id`. All six wordings are ordered as original, lexical, syntactic, '
             'formal, conversational, reordered. The canonical answer column is for readability; scoring '
             'also accepts the aliases in `data/questions_2000.jsonl`.', '',
             '## Figures', '', '| Category | Figure |', '| --- | --- |']
    for path in sorted((out / 'plots').rglob('*.png')):
        if 'questions' in path.parts:
            continue
        rel = path.relative_to(out).as_posix()
        text.append(f'| {path.relative_to(out / "plots").parts[0]} | [{path.stem.replace("_", " ")}]({rel}) |')
    individual = sorted((out / 'plots/adjacent_layers/questions').glob('*.png'))
    if individual:
        text += ['', '## Individual questions', '', '| Question ID | Adjacent-layer plot |', '| --- | --- |']
        for path in individual:
            qid = path.stem.removesuffix('_adjacent')
            text.append(f'| {qid} | [Repair and reverse]({path.relative_to(out).as_posix()}) |')
    text += ['', '## Reproduction', '',
             'Tables, review decisions, selected pair IDs, and concise settings are in `numerical/`. '
             'Full responses, activations, candidate curves and intervention checkpoints remain in the gitignored run folder.', '',
             '```bash',
             f'uv run --no-sync python scripts/plot_expansion.py --answers {repo_relative(source)} \\',
             f'  --run {repo_relative(run)} --out {repo_relative(out)} --stage all',
             '```', '',
             'The repository README documents the model experiment commands. Accuracy figures include SVG copies; '
             'all mechanistic figures are PNGs. File-hash manifests and validation logs stay in ignored `runs/`. '
             'Response identities in review files are retained so a review cannot silently apply to a changed answer. '
             'Regenerating this gallery requires the local run artifacts; the model rerun commands are in the repository README.', '']
    (out / 'README.md').write_text('\n'.join(text))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--answers', required=True)
    p.add_argument('--run', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--stage', choices=['answers', 'mechanistic', 'all'], default='all')
    args = p.parse_args()
    source, run, out = (Path(v).resolve() for v in (args.answers, args.run, args.out))
    scope = read_json(source / 'analysis/summary.json')
    require(scope['n_questions'] == 2000 and scope['n_prompts'] == 12000,
            'This gallery is for the complete 2,000-question evaluation')
    require(out.parent == ROOT / 'reference' and out.name.startswith('answer_eval_'),
            'Publish only to a new reference/answer_eval_<run> directory')
    (out / 'numerical').mkdir(parents=True, exist_ok=True)
    bind_manifest(publication_state(out) / 'source_manifest.json', {'answers': str(repo_relative(source)),
                  'responses_sha256': sha(source / 'inference/responses.jsonl')})
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    if args.stage in ('answers', 'all'):
        answer_plots(source, out)
    if args.stage in ('mechanistic', 'all'):
        mechanism_plots(source, run, out)
    gallery(out, source, run)
    print(f'Published {len(list((out / "plots").rglob("*.png")))} PNG figures in {out}')


if __name__ == '__main__':
    main()
