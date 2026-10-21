"""Reproduce the legacy sample and freeze 1,500 additional question-only inputs.

Run with Python 3.12 and pyarrow; pass the pinned validation Parquet as --source.
Existing files are verified, never silently replaced by a different selection.
"""
import argparse
import json
import random
from pathlib import Path

from common import ROOT, legacy_input_sha, read_json, read_jsonl, require, sha


def save(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == content.encode('utf-8'), f'Existing artifact differs: {path}')
    else:
        path.write_text(content, encoding='utf-8')


def json_text(value):
    return json.dumps(value, ensure_ascii=False, indent=2) + '\n'


def jsonl_text(rows):
    return ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)


def main():
    import pyarrow.parquet as pq
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    args = p.parse_args()
    base = ROOT / 'runs/expansion_2000'
    legacy = read_json(base / 'legacy_manifest.json')
    require(sha(args.source) == legacy['raw_parquet_sha256'], 'Wrong source Parquet hash')
    for name, digest in legacy['artifact_sha256'].items():
        require(legacy_input_sha(name) == digest, f'Legacy artifact changed: {name}')
    rows = pq.read_table(args.source, columns=['question_id', 'question', 'answer']).to_pylist()
    eligible, seen = [], set()
    for r in sorted(rows, key=lambda r: r['question_id']):
        key = ' '.join(r['question'].casefold().split())
        if not key or not r['answer']['value'].strip() or key in seen:
            continue
        seen.add(key)
        eligible.append(r)
    require(len(eligible) == legacy['eligible_unique_questions'], 'Eligibility mismatch')
    original = read_jsonl(ROOT / 'data/questions_2000.jsonl')[:500]
    seed = legacy['sample_seed']
    reproduced = sorted(random.Random(seed).sample(eligible, 500), key=lambda r: r['question_id'])
    require(reproduced == original, 'Cannot reproduce original 500 questions')
    old_ids = {r['question_id'] for r in original}
    remaining = [r for r in eligible if r['question_id'] not in old_ids]
    additional = sorted(random.Random(seed).sample(remaining, 1500), key=lambda r: r['question_id'])
    combined = original + additional
    save(base / 'additional_question_ids_1500.json', json_text([r['question_id'] for r in additional]))
    save(base / 'question_ids_2000.json', json_text(sorted(r['question_id'] for r in combined)))
    save(base / 'questions_additional_1500.jsonl', jsonl_text(additional))
    with (ROOT / 'data/questions_2000.jsonl').open(encoding='utf-8', newline='') as f:
        original_text = ''.join(next(f) for _ in range(500))
    save(ROOT / 'data/questions_2000.jsonl', original_text + jsonl_text(additional))
    for i in range(15):
        chunk = additional[i * 100:(i + 1) * 100]
        save(base / 'inputs' / f'batch_{i:02}.jsonl', jsonl_text([
            {k: r[k] for k in ['question_id', 'question']} for r in chunk]))
    manifest = {k: legacy[k] for k in ['dataset_id', 'dataset_config', 'dataset_split',
        'dataset_revision', 'raw_parquet_sha256', 'eligibility', 'eligible_unique_questions', 'sample_seed']}
    manifest.update({
        'original_questions': 500, 'additional_questions': 1500, 'total_questions': 2000,
        'selection_algorithm': 'Preserve original 500. Remove their IDs from the question_id-sorted eligible population; use a fresh random.Random(20261015).sample(remaining, 1500); sort selected rows by question_id. This is an extension, not sample(population, 2000).',
        'remaining_population': len(remaining), 'original_sample_reproduced': True,
        'selection_frozen_before_generation': True, 'outcome_filtering': False,
        'generator_model': 'gpt-6-luna', 'generation_mode': 'Codex session subagents; no public API calls',
        'generator_has_answers': False, 'styles': legacy['styles'], 'paraphrases_per_question': 5,
        'legacy_artifact_sha256': legacy['artifact_sha256'],
        'evaluation': 'Existing 100-question evaluation is unchanged. Expansion does not run model evaluation.',
    })
    files = [base / 'additional_question_ids_1500.json', base / 'question_ids_2000.json',
        base / 'questions_additional_1500.jsonl', ROOT / 'data/questions_2000.jsonl', *sorted((base / 'inputs').glob('*.jsonl'))]
    manifest['selection_artifact_sha256'] = {str(f.relative_to(ROOT)): sha(f) for f in files}
    save(base / 'selection_manifest.json', json_text(manifest))
    print(f'Preserved {len(original)}; selected {len(additional)} from {len(remaining)} remaining; saved IDs and 15 answer-free batches.')


if __name__ == '__main__':
    main()
