"""Exact-match accuracy and question-level paraphrase sensitivity; no manual labels."""
import argparse
from collections import Counter

import numpy as np

from common import (ROOT, STYLES, identity, key, normalize, output_dir, read_json,
                    read_jsonl, require, score_answer, sha, write_csv, write_json, write_jsonl)


def aggregate(groups):
    require(bool(groups), 'Empty group selection')
    matrix = np.array([r['correct'] for r in groups], dtype=bool)
    clean = np.array([r['clean_correct'] for r in groups], dtype=bool)
    return {'n_questions': len(groups), 'n_prompts': int(matrix.size),
            'strict_correct': int(matrix.sum()), 'strict_accuracy': float(matrix.mean()),
            'clean_correct': int(clean.sum()), 'clean_accuracy': float(clean.mean()),
            'original_correct': int(matrix[:, 0].sum()), 'original_accuracy': float(matrix[:, 0].mean()),
            'paraphrase_correct': int(matrix[:, 1:].sum()), 'paraphrase_accuracy': float(matrix[:, 1:].mean()),
            'paraphrase_minus_original_accuracy': float(matrix[:, 1:].mean() - matrix[:, 0].mean()),
            'always_correct': sum(r['n_correct'] == 6 for r in groups),
            'always_incorrect': sum(r['n_correct'] == 0 for r in groups),
            'mixed': sum(0 < r['n_correct'] < 6 for r in groups),
            'mixed_paraphrases_only': sum(0 < sum(r['correct'][1:]) < 5 for r in groups),
            'same_normalized_answer_all_six': sum(r['n_distinct_answers'] == 1 for r in groups),
            'changed_answer_pairs': sum(r['changed_answer_pairs'] for r in groups),
            'original_paraphrase_pairs': 5 * len(groups),
            'correct_to_incorrect_pairs': sum(r['correct_to_incorrect'] for r in groups),
            'incorrect_to_correct_pairs': sum(r['incorrect_to_correct'] for r in groups),
            'correct_count_histogram': {str(n): sum(r['n_correct'] == n for r in groups) for n in range(7)}}


def bootstrap(groups, draws=2000):
    matrix = np.array([g['correct'] for g in groups], dtype=float)
    mixed = np.array([0 < g['n_correct'] < 6 for g in groups], dtype=float)
    consistent = np.array([g['n_distinct_answers'] == 1 for g in groups], dtype=float)
    rng, estimates = np.random.default_rng(42), []
    for start in range(0, draws, 100):
        indices = rng.integers(0, len(groups), size=(min(100, draws-start), len(groups)))
        by_style = matrix[indices].mean(axis=1)
        estimates.append(np.column_stack([by_style.mean(axis=1), by_style[:, 0],
            by_style[:, 1:].mean(axis=1), by_style[:, 1:].mean(axis=1)-by_style[:, 0],
            mixed[indices].mean(axis=1), consistent[indices].mean(axis=1)]))
    bounds = np.quantile(np.concatenate(estimates), [0.025, 0.975], axis=0)
    names = ['strict_accuracy', 'original_accuracy', 'paraphrase_accuracy',
             'paraphrase_minus_original_accuracy', 'mixed_rate', 'consistent_answer_rate']
    return {'method': 'percentile bootstrap of original-question groups; all six variants resampled together',
            'draws': draws, 'seed': 42, 'level': 0.95,
            'intervals': {name: [float(bounds[0, i]), float(bounds[1, i])] for i, name in enumerate(names)}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True)
    args = p.parse_args()
    run = output_dir(args.run)
    out = run / 'analysis'
    manifest = read_json(run / 'run_manifest.json')
    for name, digest in manifest['input_sha256'].items():
        require(sha(ROOT / 'data' / name) == digest, f'Dataset changed: {name}')
    rows = read_jsonl(run / 'inference' / 'responses.jsonl')
    prompts = read_jsonl(run / 'inputs' / 'prompts.jsonl')
    questions = {q['question_id']: q for q in read_jsonl(run / 'inputs' / 'questions.jsonl')}
    require([key(r) for r in rows] == [key(r) for r in prompts] == manifest['prompt_keys'], 'Incomplete response coverage')
    require(len(rows) == manifest['n_questions'] * 6 and len({key(r) for r in rows}) == len(rows), 'Invalid coverage')
    require(all(identity(r) == r['response_sha256'] for r in rows), 'Response identity mismatch')
    sources = {key(r): r['question'] for r in prompts}
    scores = [{**r, 'question': sources[key(r)], 'canonical_answer': questions[r['question_id']]['answer']['value'],
               **score_answer(r['generated_text'], questions[r['question_id']]['answer'])} for r in rows]
    flags = read_json(ROOT / 'data/quality_flags.json')['source_issues']
    by_key = {key(r): r for r in scores}
    groups = []
    for qid in manifest['question_ids']:
        part = [by_key[qid + '__' + style] for style in STYLES]
        correct = [r['strict_exact_match'] for r in part]
        answers = [normalize(r['generated_text']) for r in part]
        groups.append({'question_id': qid, 'source_flagged': qid in flags,
            'correct': correct, 'clean_correct': [r['clean_exact_match'] for r in part],
            'n_correct': sum(correct), 'n_distinct_answers': len(set(answers)),
            'changed_answer_pairs': sum(a != answers[0] for a in answers[1:]),
            'correct_to_incorrect': sum(correct[0] and not c for c in correct[1:]),
            'incorrect_to_correct': sum(not correct[0] and c for c in correct[1:])})
    summary = aggregate(groups)
    summary.update({'scoring': 'Existing score_answer normalized exact match against canonical answer and all supplied aliases; no manual correctness review',
        'sensitivity': 'mixed = some but not all six responses exact-match correct; answer changes compare normalized strings, not semantic equivalence',
        'n_source_flagged_questions': sum(g['source_flagged'] for g in groups),
        'at_token_limit': sum(r['at_token_limit'] for r in rows),
        'finish_reasons': dict(Counter(r['finish_reason'] for r in rows)),
        'bootstrap': bootstrap(groups)})
    legacy_ids = {r['question_id'] for r in read_jsonl(ROOT / 'data/questions_2000.jsonl')[:500]}
    reference_ids = {r['question_id'] for r in read_jsonl(ROOT / 'data/evaluation_questions_100.jsonl')}
    masks = {'original_100': reference_ids, 'original_500': legacy_ids,
             'added_1500': set(questions) - legacy_ids,
             'source_unflagged': {g['question_id'] for g in groups if not g['source_flagged']}}
    summary['subsets'] = {name: aggregate([g for g in groups if g['question_id'] in ids])
                          for name, ids in masks.items() if any(g['question_id'] in ids for g in groups)}
    variant_rows = []
    for i, style in enumerate(STYLES):
        part = [r for r in scores if r['variant_id'] == style]
        variant_rows.append({'variant_id': style, 'n': len(part),
            'strict_correct': sum(r['strict_exact_match'] for r in part),
            'strict_accuracy': sum(r['strict_exact_match'] for r in part)/len(part),
            'clean_correct': sum(r['clean_exact_match'] for r in part),
            'correct_to_incorrect_vs_original': sum(g['correct'][0] and not g['correct'][i] for g in groups),
            'incorrect_to_correct_vs_original': sum(not g['correct'][0] and g['correct'][i] for g in groups)})
    summary['per_variant'] = variant_rows
    old = {key(r): r for r in read_jsonl(ROOT / 'reference/responses.jsonl')}
    reference_model = read_json(ROOT / 'reference/experiment_settings.json')['inference']['model_id']
    same_model = manifest['model_id'] == reference_model
    overlap = [r for r in rows if key(r) in old] if same_model else []
    changed = [r for r in overlap if r['response_sha256'] != identity(old[key(r)])]
    summary['reference_comparison'] = {'overlapping_prompts': len(overlap),
        'identical_text_and_token_ids': len(overlap)-len(changed), 'changed_responses': len(changed)}
    if not same_model:
        summary['reference_comparison'] = {'status': 'not_applicable_different_model',
            'reference_model_id': reference_model,
            'reason': 'Token identities are model-specific. Use compare_models.py for paired answer metrics.'}
    write_json(out / 'summary.json', summary)
    write_json(out / 'question_metrics.json', groups)
    write_jsonl(out / 'scored_responses.jsonl', scores)
    write_csv(out / 'per_variant.csv', variant_rows)
    write_csv(out / 'question_metrics.csv', [{k: v for k, v in g.items() if k not in {'correct', 'clean_correct'}} for g in groups])
    write_jsonl(out / 'reference_response_changes.jsonl', [{'question_id': r['question_id'], 'variant_id': r['variant_id'],
        'old_text': old[key(r)]['generated_text'], 'new_text': r['generated_text'],
        'old_token_ids': old[key(r)]['generated_token_ids'], 'new_token_ids': r['generated_token_ids']} for r in changed])
    write_json(out / 'analysis_manifest.json', {'responses_sha256': sha(run / 'inference/responses.jsonl'),
        'scoring_code_sha256': sha(ROOT / 'scripts/common.py'), 'analysis_code_sha256': sha(__file__),
        'summary_sha256': sha(out / 'summary.json'), 'n_questions': len(groups), 'n_prompts': len(rows)})
    print(f'{summary["strict_correct"]}/{summary["n_prompts"]} exact-match correct; '
          f'{summary["mixed"]}/{summary["n_questions"]} mixed question groups; '
          f'{summary["same_normalized_answer_all_six"]} identical-answer groups')


if __name__ == '__main__':
    main()
