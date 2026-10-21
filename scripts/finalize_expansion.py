"""Validate and assemble the frozen 2,000-question Luna expansion.

Requires all 15 generated batches and independent reviews. --check verifies
already assembled outputs without writing. Original records remain byte-for-byte
prefixes of the renamed datasets. Metadata is rebuilt outside check mode.
"""
import argparse
import json
import re
from collections import Counter

from common import ROOT, STYLES, legacy_input_sha, read_json, read_jsonl, require, sha

BASE = ROOT / 'runs/expansion_2000'
VARIANTS = STYLES[1:]


def normalized(text):
    return ' '.join(text.casefold().split())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check', action='store_true')
    args = p.parse_args()
    selection = read_json(BASE / 'selection_manifest.json')
    for name, digest in selection['selection_artifact_sha256'].items():
        require(sha(ROOT / name) == digest, f'Selection changed: {name}')
    for name, digest in selection['legacy_artifact_sha256'].items():
        require(legacy_input_sha(name) == digest, f'Legacy artifact changed: {name}')
    questions = read_jsonl(ROOT / 'data/questions_2000.jsonl')
    original = questions[:500]
    additional = read_jsonl(BASE / 'questions_additional_1500.jsonl')
    all_ids = [q['question_id'] for q in questions]
    additional_ids = [q['question_id'] for q in additional]
    old_ids = {q['question_id'] for q in original}
    require(len(all_ids) == len(set(all_ids)) == 2000, 'Expected 2,000 unique IDs')
    require(all_ids[:500] == sorted(all_ids[:500]) and all_ids[500:] == sorted(all_ids[500:]), 'Expected sorted original sample followed by sorted additions')
    require(sorted(all_ids) == read_json(BASE / 'question_ids_2000.json'), 'Combined saved IDs mismatch')
    require(additional_ids == read_json(BASE / 'additional_question_ids_1500.json'), 'Additional saved IDs mismatch')
    require(len(additional_ids) == 1500 and not old_ids.intersection(additional_ids), 'Additional questions overlap')
    require(questions == original + additional, 'Appended questions changed')
    input_rows, new_rows, corrections, source_notes = [], [], [], []
    batch_files = []
    for batch in range(15):
        name = f'batch_{batch:02}'
        input_path, raw_path, review_path = BASE / 'inputs' / (name + '.jsonl'), BASE / 'raw' / (name + '.jsonl'), BASE / 'reviews' / (name + '.json')
        inputs, raw, review = read_jsonl(input_path), read_jsonl(raw_path), read_json(review_path)
        ids = [r['question_id'] for r in inputs]
        require(len(ids) == len(set(ids)) == 100, f'{name}: expected 100 questions')
        require(all(set(r) == {'question_id', 'question'} for r in inputs), f'{name}: input contains unexpected fields')
        require([r['question_id'] for r in raw] == ids, f'{name}: generated IDs/order mismatch')
        require(review['reviewer_model'] == 'gpt-6-luna', f'{name}: wrong reviewer model')
        require(review['reviewed_question_ids'] == ids and review['reviewed_paraphrases'] == 500, f'{name}: incomplete review')
        require(review['input_sha256'] == sha(input_path) and review['raw_sha256'] == sha(raw_path), f'{name}: review hashes mismatch')
        generator_task = ['luna_a', 'luna_b', 'luna_c'][batch // 5]
        require(review['reviewer_task'].split('/')[-1] != generator_task, f'{name}: reviewer must differ from generator')
        edits = {}
        for finding in review['findings']:
            key = (finding['question_id'], finding['variant_id'])
            require(key[0] in ids and key[1] in VARIANTS and key not in edits, f'{name}: invalid/duplicate correction')
            require(isinstance(finding['issue'], str) and finding['issue'].strip(), f'{name}: missing correction reason')
            require(isinstance(finding['replacement'], str) and finding['replacement'].strip(), f'{name}: empty replacement')
            edits[key] = finding['replacement']
            corrections.append({'batch': name, **finding})
        for note in review.get('source_notes', []):
            require(note['question_id'] in ids and isinstance(note['issue'], str) and note['issue'].strip(), f'{name}: invalid source note')
            source_notes.append({'batch': name, **note})
        for src, row in zip(inputs, raw):
            require(row['generator_model'] == 'gpt-6-luna', f'{name}: wrong generator model')
            require(set(row['paraphrases']) == set(VARIANTS), f'{name}: wrong variant set')
            require(row['source_issue'] is None or isinstance(row['source_issue'], str), f'{name}: invalid source issue')
            texts = []
            for variant in VARIANTS:
                key = (src['question_id'], variant)
                text = edits.get(key, row['paraphrases'][variant])
                require(isinstance(text, str) and text.strip(), f'{key}: empty variant')
                texts.append(normalized(text))
                new_rows.append({'question_id': src['question_id'], 'variant_id': variant, 'question': text,
                    'generator_model': 'gpt-6-luna', 'source_issue': row['source_issue'],
                    'review': 'Independent Luna semantic review and structural validation; not human-validated',
                    'repair_applied': key in edits, 'generation_batch': 'expansion_2000/' + name})
            require(len(set(texts)) == 5 and normalized(src['question']) not in texts, f'{src["question_id"]}: duplicate final variants/source')
        input_rows.extend(inputs)
        batch_files.extend([input_path, raw_path, review_path])
    require(input_rows == [{k: q[k] for k in ['question_id', 'question']} for q in additional], 'Input batches mismatch selection')
    require(len(new_rows) == 7500, 'Expected 7,500 additional paraphrases')
    # Preserve each original paraphrase's serialized record exactly in the combined file.
    with (ROOT / 'data/paraphrases_10000.jsonl').open(encoding='utf-8', newline='') as f:
        old_lines = [next(f) for _ in range(2500)]
    original_records = [json.loads(line) for line in old_lines]
    serialized = {(r['question_id'], r['variant_id']): line for r, line in zip(original_records, old_lines)}
    for row in new_rows:
        key = (row['question_id'], row['variant_id'])
        require(key not in serialized, f'Duplicate key: {key}')
        serialized[key] = json.dumps(row, ensure_ascii=False) + '\n'
    expected_keys = [(qid, v) for qid in all_ids for v in VARIANTS]
    require(set(serialized) == set(expected_keys) and len(serialized) == 10000, 'Expected 10,000 complete paraphrases')
    source_map = {q['question_id']: q['question'] for q in additional}
    numeric_flags = []
    for row in new_rows:
        source_digits = Counter(re.findall(r'\d+', source_map[row['question_id']]))
        paraphrase_digits = Counter(re.findall(r'\d+', row['question']))
        if source_digits != paraphrase_digits:
            numeric_flags.append({'question_id': row['question_id'], 'variant_id': row['variant_id'],
                'source': source_map[row['question_id']], 'paraphrase': row['question'],
                'source_digit_sequences': dict(source_digits), 'paraphrase_digit_sequences': dict(paraphrase_digits)})
    quality = {'independently_human_validated': False,
        'source_issues': {r['question_id']: r['source_issue'] for r in new_rows if r['source_issue']},
        'review_source_notes': source_notes, 'corrections': corrections,
        'literal_digit_flags': numeric_flags,
        'literal_digit_note': 'Descriptive checks only: spelling numbers as words or changing punctuation can trigger a flag; not automatic exclusions.'}
    combined_quality = {**read_json(BASE / 'legacy_quality_flags.json'),
                        **{k: v for k, v in quality.items() if k != 'source_issues'}}
    for qid, issue in quality['source_issues'].items():
        combined_quality['source_issues'][qid] = [issue]
    for note in source_notes:
        issues = combined_quality['source_issues'].setdefault(note['question_id'], [])
        if note['issue'] not in issues:
            issues.append(note['issue'])
    outputs = {
        BASE / 'paraphrases_additional_7500.jsonl': ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in new_rows),
        ROOT / 'data/paraphrases_10000.jsonl': ''.join(serialized[k] for k in expected_keys),
        BASE / 'quality_flags.json': json.dumps(quality, ensure_ascii=False, indent=2) + '\n',
        ROOT / 'data/quality_flags.json': json.dumps(combined_quality, ensure_ascii=False, indent=2) + '\n',
    }
    for path, content in outputs.items():
        if args.check or (path.exists() and path != ROOT / 'data/quality_flags.json'):
            require(path.read_bytes() == content.encode('utf-8'), f'Assembled artifact differs: {path}')
        else:
            path.write_text(content, encoding='utf-8')
    current = read_json(BASE / 'legacy_manifest.json')
    current.update({'sample_size': 2000, 'original_sample_size': 500, 'paraphrase_count': 10000,
        'selection_algorithm': selection['selection_algorithm'],
        'record_order': 'Original 500 questions / 2500 paraphrases first, followed by additions sorted by question ID; five variants in fixed style order.',
        'question_ids': all_ids, 'additional_question_ids': additional_ids,
        'questions_sha256': sha(ROOT / 'data/questions_2000.jsonl'),
        'provenance': 'Luna generation without answers, independent Luna review, and structural checks. Original records retained as exact byte prefixes. Not human-validated.',
        'expansion_provenance': 'runs/expansion_2000/manifest.json',
        'expansion_provenance_is_local_only': True,
        'original_artifact_sha256': selection['legacy_artifact_sha256'],
        'artifact_sha256': {name: sha(ROOT / 'data' / name) for name in [
            'questions_2000.jsonl', 'paraphrases_10000.jsonl', 'evaluation_questions_100.jsonl',
            'evaluation_prompts_600.jsonl', 'quality_flags.json']}})
    path = ROOT / 'data/manifest.json'
    content = json.dumps(current, ensure_ascii=False, indent=2) + '\n'
    if args.check:
        require(path.read_bytes() == content.encode('utf-8'), 'Current data manifest differs')
    else:
        path.write_text(content, encoding='utf-8')
    files = [*outputs, ROOT / 'data/questions_2000.jsonl', ROOT / 'data/manifest.json', BASE / 'selection_manifest.json',
        BASE / 'legacy_manifest.json', BASE / 'legacy_quality_flags.json',
        BASE / 'generation_instructions.txt', BASE / 'review_instructions.txt', *batch_files]
    manifest = {**selection, 'status': 'complete', 'total_paraphrases': 10000,
        'additional_paraphrases': 7500, 'reviewed_additional_questions': 1500,
        'reviewed_additional_paraphrases': 7500, 'review_corrections': len(corrections),
        'independently_human_validated': False,
        'generation_tasks': {'luna_a': list(range(0, 5)), 'luna_b': list(range(5, 10)), 'luna_c': list(range(10, 15))},
        'reproducibility': 'Seed reproduces question selection, not generated text. Frozen raw outputs, reviews, and final files reproduce the paraphrases.',
        'artifact_sha256': {str(f.relative_to(ROOT)): sha(f) for f in files}}
    path = BASE / 'manifest.json'
    content = json.dumps(manifest, ensure_ascii=False, indent=2) + '\n'
    if args.check:
        require(path.read_bytes() == content.encode('utf-8'), 'Final manifest differs')
    else:
        path.write_text(content, encoding='utf-8')
    print(json.dumps({'questions': len(questions), 'paraphrases': len(serialized), 'additional_questions': len(additional),
        'additional_paraphrases': len(new_rows), 'review_corrections': len(corrections),
        'literal_digit_flags': len(numeric_flags), 'original_record_prefixes_unchanged': True}))


if __name__ == '__main__':
    main()
