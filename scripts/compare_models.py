"""Compare two completed evaluations of identical frozen prompts, by question."""
import argparse
from pathlib import Path
import numpy as np
from common import STYLES, key, output_dir, read_csv, read_json, read_jsonl, require, write_csv, write_json
from plot import plt


def load_evaluation(root):
    root = Path(root)
    if (root / 'numerical').exists():
        base = root / 'numerical'
        settings = read_json(base / 'experiment_settings.json')
        groups = read_json(base / 'answer_question_metrics.json')
        answers = read_csv(base / 'answers.csv')
    else:
        base = root / 'analysis'
        settings = read_json(root / 'run_manifest.json')
        groups = read_json(base / 'question_metrics.json')
        answers = read_jsonl(base / 'scored_responses.jsonl')
    require(len(groups) == len({g['question_id'] for g in groups}) == 2000, 'Expected 2,000 unique question groups.')
    require(len(answers) == len({key(r) for r in answers}) == 12000, 'Expected 12,000 unique answers.')
    return settings, {g['question_id']: g for g in groups}, {key(r): r for r in answers}


def question_values(groups, ids):
    matrix = np.array([groups[q]['correct'] for q in ids], dtype=float)
    require(matrix.shape == (2000, 6), 'Expected six correctness labels per question.')
    return np.column_stack([
        matrix.mean(axis=1), matrix[:, 0], matrix[:, 1:].mean(axis=1),
        [0 < groups[q]['n_correct'] < 6 for q in ids],
        [(groups[q]['correct_to_incorrect'] + groups[q]['incorrect_to_correct']) / 5 for q in ids],
        [groups[q]['n_distinct_answers'] == 1 for q in ids],
        [groups[q]['changed_answer_pairs'] / 5 for q in ids],
        *[matrix[:, i] for i in range(6)],
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True, help='Completed run or published gallery.')
    parser.add_argument('--candidate', required=True, help='Completed run or published gallery.')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = output_dir(args.out)
    baseline, bg, ba = load_evaluation(args.baseline)
    candidate, cg, ca = load_evaluation(args.candidate)
    require(set(bg) == set(cg) and set(ba) == set(ca), 'Evaluations cover different questions or variants.')
    require(all(ba[k]['question'] == ca[k]['question'] and ba[k]['canonical_answer'] == ca[k]['canonical_answer']
                for k in ba), 'Question wording or references differ.')
    ids = sorted(bg)
    b, c = question_values(bg, ids), question_values(cg, ids)
    names = ['strict_accuracy', 'original_accuracy', 'paraphrase_accuracy', 'mixed_rate',
             'correctness_flip_rate', 'consistent_answer_rate', 'answer_change_rate',
             *['accuracy_' + style for style in STYLES]]
    rng = np.random.default_rng(42)
    delta = c - b
    draws = np.concatenate([delta[rng.integers(len(ids), size=(100, len(ids)))].mean(axis=1)
                            for _ in range(20)])
    bounds = np.quantile(draws, [.025, .975], axis=0)
    rows = [{'metric': name, 'baseline': float(b[:, i].mean()), 'candidate': float(c[:, i].mean()),
             'difference': float(delta[:, i].mean()), 'difference_ci_low': float(bounds[0, i]),
             'difference_ci_high': float(bounds[1, i])} for i, name in enumerate(names)]
    settings = lambda m: {k: m.get(k) for k in ('model_id', 'model_revision', 'backend', 'dtype', 'hardware')}
    summary = {'baseline': settings(baseline), 'candidate': settings(candidate),
               'n_questions': len(ids), 'n_prompts': len(ba),
               'bootstrap': {'draws': 2000, 'seed': 42, 'unit': 'paired question group, all six wordings together'},
               'interpretation': 'Descriptive model/backend comparison; token IDs and layer numbers are not aligned. Mechanistic eligible sets may differ.',
               'metrics': rows}
    write_json(out / 'comparison.json', summary)
    write_csv(out / 'comparison.csv', rows)
    write_csv(out / 'paired_questions.csv', [{'question_id': q,
        'baseline_correct_of_6': bg[q]['n_correct'], 'candidate_correct_of_6': cg[q]['n_correct'],
        'baseline_distinct_answers': bg[q]['n_distinct_answers'], 'candidate_distinct_answers': cg[q]['n_distinct_answers']}
        for q in ids])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    x = np.arange(6)
    for offset, matrix, meta, color in [(-.2, b, baseline, '#3973a5'), (.2, c, candidate, '#23856a')]:
        axes[0].bar(x + offset, matrix[:, 7:].mean(axis=0) * 100, width=.4,
                    label=meta['model_id'] + ' / ' + meta['backend'], color=color)
    axes[0].set(xticks=x, xticklabels=STYLES, ylabel='Exact-match accuracy (%)', title='Accuracy by wording')
    axes[0].tick_params(axis='x', rotation=25)
    axes[0].set_ylim(0, max(b[:, 7:].mean(axis=0).max(), c[:, 7:].mean(axis=0).max()) * 125)
    axes[0].legend(fontsize=8)
    shown = rows[:7]
    mid = np.array([r['difference'] for r in shown]) * 100
    axes[1].errorbar(mid, np.arange(7), xerr=[mid-bounds[0, :7]*100, bounds[1, :7]*100-mid], fmt='o', capsize=4)
    axes[1].axvline(0, color='0.6', lw=1)
    axes[1].set(yticks=np.arange(7), yticklabels=[r['metric'].replace('_', ' ') for r in shown],
                xlabel='Candidate − baseline (percentage points)', title='Paired 95% bootstrap intervals')
    axes[1].invert_yaxis()
    fig.suptitle('Same 2,000 questions and 12,000 wordings · paired question-level comparison')
    fig.savefig(out / 'comparison.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f'Compared {len(ids)} paired question groups; saved {out}')


if __name__ == '__main__':
    main()
