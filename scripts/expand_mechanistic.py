"""EM-defined mechanistic extension of a saved answer evaluation.

Eligibility review is separate from accuracy scoring. No automated scores are
represented as reviewed correctness. The original 100-question workflow is intact.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from common import (ROOT, STYLES, bind_manifest, identity, key, load_backend,
                    normalize, output_dir, read_csv, read_json, read_jsonl,
                    require, sha, write_csv, write_json, write_jsonl)
from analyze_layers import candidate_specs, curves
from patch import run_patches, select_pairs
from summarize import adjacent_changes, patch_summary


def prepare(source, run, review):
    rows = read_jsonl(source / 'analysis/scored_responses.jsonl')
    metrics = read_json(source / 'analysis/question_metrics.json')
    questions = {r['question_id']: r for r in read_jsonl(source / 'inputs/questions.jsonl')}
    notes = read_json(review)
    mixed = {g['question_id'] for g in metrics if 0 < g['n_correct'] < 6 and not g['source_flagged']}
    require(notes['reviewed_response_identities'] == {key(r): identity(r) for r in rows if r['question_id'] in mixed},
            'Eligibility review does not match these responses; review changed/new mixed groups first')
    require(notes['questions_sha256'] == sha(source / 'inputs/questions.jsonl'), 'Review question references changed')
    require(set(notes['group_exclusions']) <= mixed and set(notes['response_exclusions']) <= mixed, 'Review IDs outside eligible mixed groups')
    manifest = {'scoring': 'strict normalized alias exact match; not reviewed correctness',
                'eligibility_review': 'Assistant review of all source-unflagged EM-mixed groups; no external fact checking. Conservative group exclusions for ambiguous source/alias/specificity cases. Response exclusions for preambles, elaboration, non-answers or ambiguous alternatives. No decisions use intervention outcomes.',
                'donors': 'Source-unflagged always-EM-correct groups; donor response must also match the canonical answer after normalization.',
                'input_sha256': {name: sha(source / name) for name in
                    ('analysis/scored_responses.jsonl', 'analysis/question_metrics.json', 'inputs/questions.jsonl', 'inputs/prompts.jsonl')},
                'review_notes_sha256': sha(review), 'n_reviewed_groups': len(mixed),
                'reviewed_question_ids': sorted(mixed)}
    bind_manifest(run / 'eligibility_manifest.json', manifest)
    groups = [{'question_id': g['question_id'], 'n_variants': 6, 'correct_of_6': g['n_correct'],
               'outcome': 'always_correct' if g['n_correct'] == 6 else 'always_incorrect' if g['n_correct'] == 0 else 'mixed',
               'source_flagged': g['source_flagged'],
               'mechanistic_exclusion': notes['group_exclusions'].get(g['question_id'])} for g in metrics]
    decisions, scored = [], []
    for row in rows:
        require(identity(row) == row['response_sha256'], 'Scored response identity mismatch')
        qid, variant = row['question_id'], row['variant_id']
        eligible_group = qid in mixed and qid not in notes['group_exclusions']
        direct = eligible_group and variant not in notes['response_exclusions'].get(qid, []) and not row['at_token_limit']
        reason = (notes['group_exclusions'].get(qid) or
                  ('Preamble, elaboration, non-answer or ambiguous alternative; excluded after assistant inspection.'
                   if variant in notes['response_exclusions'].get(qid, []) else
                   'At generation limit.' if row['at_token_limit'] else
                   'Direct candidate phrase; EM label retained without changing accuracy scores.'))
        scored.append({**row, 'analysis_correct': row['strict_exact_match'], 'direct_answer': direct,
                       'donor_eligible': normalize(row['generated_text']) == normalize(questions[qid]['answer']['value'])})
        if qid in mixed:
            decisions.append({'question_id': qid, 'variant_id': variant, 'generated_text': row['generated_text'],
                              'response_sha256': row['response_sha256'], 'direct_answer': direct,
                              'group_eligible': eligible_group, 'reason': reason})
    write_jsonl(run / 'em_scored_responses.jsonl', scored)
    write_jsonl(run / 'eligibility_decisions.jsonl', decisions)
    write_json(run / 'question_groups.json', groups)
    write_json(run / 'review_notes.json', notes)
    print(f'Prepared {len(rows)} EM scores; reviewed eligibility for {len(mixed)} groups; '
          f'{len(notes["group_exclusions"])} conservative group exclusions.', flush=True)


def load_scored(run):
    rows = read_jsonl(run / 'em_scored_responses.jsonl')
    require(all(identity(r) == r['response_sha256'] for r in rows), 'Response identity mismatch')
    return rows, read_json(run / 'question_groups.json')


def verify_backend(source, run, backend, needs_captures=True):
    captured = read_json(run / 'capture_manifest.json')
    require(captured['backend'] == backend.name and captured['execution'] == backend.execution,
            'Capture backend mismatch')
    for name, digest in captured['source_sha256'].items():
        require(sha(source / name) == digest, f'Answer inputs changed: {name}')
    for name, digest in captured['code_sha256'].items():
        require(sha(ROOT / 'scripts' / name) == digest, f'Capture code changed: {name}')
    if needs_captures:
        require(read_json(run / 'capture_progress.json')['status'] == 'complete', 'Complete all captures first')
    saved = read_jsonl(run / 'responses.jsonl' if needs_captures else source / 'inference/responses.jsonl')
    scored, _ = load_scored(run)
    require([(key(r), identity(r)) for r in saved] == [(key(r), identity(r)) for r in scored], 'Capture/scoring mismatch')


def candidates(source, run, backend):
    verify_backend(source, run, backend)
    rows, groups = load_scored(run)
    eligible = [g for g in groups if not g['source_flagged'] and not g['mechanistic_exclusion']]
    specs, excluded = candidate_specs(rows, eligible, backend, 'analysis_correct', include_reference=False)
    bind_manifest(run / 'layer_analysis_manifest.json', {
        'capture_manifest_sha256': sha(run / 'capture_manifest.json'),
        'scored_sha256': sha(run / 'em_scored_responses.jsonl'),
        'eligibility_sha256': sha(run / 'eligibility_decisions.jsonl'),
        'code_sha256': {n: sha(ROOT / 'scripts' / n) for n in ('expand_mechanistic.py', 'analyze_layers.py')},
        'candidate_spec': specs})
    folder = run / 'candidate_records'
    folder.mkdir(exist_ok=True)
    all_curves = []
    for index, spec in enumerate(specs, 1):
        path = folder / (spec['question_id'] + '.json')
        if path.exists():
            all_curves.extend(read_json(path))
            continue
        good = next(c for c in spec['candidates'] if c['role'] == 'correct')
        conditional = []
        for wrong in (c for c in spec['candidates'] if c['role'] == 'wrong'):
            a, b = good['answer_token_ids'], wrong['answer_token_ids']
            n = 0
            while n < min(len(a), len(b)) and a[n] == b[n]:
                n += 1
            if 0 < n < min(len(a), len(b)):
                conditional.append((good, wrong, n))
        part = []
        for r in (r for r in rows if r['question_id'] == spec['question_id']):
            record = read_json(run / 'records' / (key(r) + '.json'))
            activation = run / 'activations' / (key(r) + '.npz')
            require(sha(activation) == record['activation_sha256'], 'Activation changed')
            with np.load(activation) as saved:
                require(saved['prompt_token_ids'].tolist() == r['prompt_token_ids'], 'Activation prompt mismatch')
                states = [backend.from_numpy(s) for s in saved['residuals']]
            base = {k: r[k] for k in ('question_id', 'variant_id', 'generated_text', 'analysis_correct')}
            part.append({**base, 'context_kind': 'prompt', 'shared_prefix_ids': [], 'shared_prefix': '',
                         'curves': curves(backend, states, spec['candidates'])})
            del states
            for g, w, n in conditional:
                prefix = g['answer_token_ids'][:n]
                conditioned = backend.baseline(r['prompt_token_ids'], prefix)
                part.append({**base, 'context_kind': 'conditional', 'shared_prefix_ids': prefix,
                             'shared_prefix': backend.tokenizer.decode(prefix),
                             'curves': curves(backend, conditioned['states'], [g, w], n)})
                del conditioned
            backend.clear()
        write_json(path, part)
        all_curves.extend(part)
        print(f'{index}/{len(specs)} candidate groups: {spec["question_id"]}', flush=True)
    write_json(run / 'candidate_spec.json', specs)
    write_json(run / 'candidate_exclusions.json', excluded)
    write_jsonl(run / 'candidate_curves.jsonl', all_curves)


def patch(source, run, backend, limit_pairs):
    # Patching computes its own generation-aligned states and does not consume
    # logit-lens captures. It can run independently of capture/candidate curves.
    verify_backend(source, run, backend, needs_captures=False)
    rows, groups = load_scored(run)
    eligible = [g for g in groups if not g['source_flagged'] and not g['mechanistic_exclusion']]
    specs, _ = candidate_specs(rows, eligible, backend, 'analysis_correct', include_reference=False)
    bind_manifest(run / 'candidate_spec.json', specs)
    selection = select_pairs(rows, groups, specs, backend.eos, 'analysis_correct')
    selection['policy'] = ('Cartesian direct-answer EM-correct/EM-incorrect pairs after assistant eligibility review; '
                           'source/reference and ambiguity exclusions; seed 42; no selection by intervention outcomes.')
    selection['unrelated_selection'] += ' Donor output must also normalize to its canonical answer.'
    selection['review_group_exclusions'] = {g['question_id']: g['mechanistic_exclusion']
                                           for g in groups if g['mechanistic_exclusion']}
    bind_manifest(run / 'pair_selection.json', selection)
    bind_manifest(run / 'patch_manifest.json', {'selection_sha256': sha(run / 'pair_selection.json'),
                  'capture_manifest_sha256': sha(run / 'capture_manifest.json'),
                  'scored_sha256': sha(run / 'em_scored_responses.jsonl'),
                  'candidate_spec_sha256': sha(run / 'candidate_spec.json'),
                  'eligibility_sha256': sha(run / 'eligibility_decisions.jsonl'),
                  'code_sha256': {n: sha(ROOT / 'scripts' / n) for n in ('patch.py', 'expand_mechanistic.py')},
                  'scoring': 'normalized alias exact match', 'layers': 24,
                  'conditions': ['repair', 'reverse', 'noop_wrong', 'noop_correct', 'unrelated_wrong', 'unrelated_correct']})
    print(f'Selected {selection["n_pairs"]} pairs / {selection["n_question_groups"]} questions.', flush=True)
    run_patches(backend, rows, selection, run, limit_pairs)


def summarize(run):
    rows, groups = load_scored(run)
    layers = read_csv(run / 'layer_metrics.csv')
    require(len(layers) == len(rows) * 24, 'Incomplete layer coverage')
    coverage = Counter((key(r), int(r['layer'])) for r in layers)
    require(set(coverage) == {(key(r), l) for r in rows for l in range(1, 25)}
            and all(n == 1 for n in coverage.values()), 'Duplicate or missing layer measurements')
    patches = read_jsonl(run / 'patches.jsonl')
    selection = read_json(run / 'pair_selection.json')
    patching, pairs, flat, rates = patch_summary(patches, selection)
    jumps, rankings, peaks, adjacent, means = adjacent_changes(patches)
    summary = {'study': {'n_evaluated_questions': len(groups), 'n_evaluated_prompts': len(rows),
                        'layer_observations': len(layers), 'scoring': 'normalized alias exact match',
                        'per_variant_analysis_correct': {v: sum(r['analysis_correct'] for r in rows if r['variant_id'] == v) for v in STYLES}},
               'patching': patching, 'adjacent': adjacent,
               'eligibility': {'source_unflagged_mixed': read_json(run / 'eligibility_manifest.json')['n_reviewed_groups'],
                               'review_group_exclusions': len(selection['review_group_exclusions']),
                               'remaining_pair_exclusions': len(selection['exclusions'])}}
    out = run / 'analysis'
    write_json(out / 'summary.json', summary)
    for name, data in [('pair_summary', pairs), ('patch_results', flat), ('question_layer_rates', rates),
                       ('adjacent_layer_changes', jumps), ('largest_layer_jumps', rankings),
                       ('pair_largest_layer_jumps', peaks), ('adjacent_question_means', means)]:
        write_csv(out / (name + '.csv'), data)
    write_json(out / 'plot_data.json', {'responses': rows, 'groups': groups, 'layers': layers,
               'candidate_curves': read_jsonl(run / 'candidate_curves.jsonl'), 'patches': patches,
               'question_layer_rates': rates, 'adjacent_question_means': means})
    write_json(out / 'analysis_manifest.json', {'input_sha256': {f.name: sha(f) for f in sorted(run.iterdir()) if f.is_file()},
               'summary_sha256': sha(out / 'summary.json'), 'plot_data_sha256': sha(out / 'plot_data.json')})
    print(f'Summarized {len(rows)} prompts, {len(layers)} layer readouts and {len(patches)} patch pairs.', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--answers', required=True)
    p.add_argument('--run', required=True)
    p.add_argument('--stage', choices=['prepare', 'candidates', 'patch', 'summarize'], required=True)
    p.add_argument('--review')
    p.add_argument('--backend', choices=['mlx', 'cuda'], default='mlx')
    p.add_argument('--model', default='models/qwen3.5-0.8b')
    p.add_argument('--limit-pairs', type=int)
    args = p.parse_args()
    source, run = Path(args.answers).resolve(), output_dir(args.run)
    if args.stage == 'prepare':
        require(args.review is not None, 'Supply eligibility review notes')
        prepare(source, run, Path(args.review))
    elif args.stage == 'summarize':
        summarize(run)
    else:
        backend = load_backend(args.backend, args.model)
        if args.stage == 'candidates':
            candidates(source, run, backend)
        else:
            require(args.limit_pairs is None or args.limit_pairs > 0, 'Pair limit must be positive')
            patch(source, run, backend, args.limit_pairs)


if __name__ == '__main__':
    main()
