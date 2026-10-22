"""Resumable answer-only evaluation of the full frozen question pool."""
import argparse
import math
import time

from common import (ROOT, STYLES, bind_manifest, frozen_inputs, identity, key,
                    load_backend, output_dir, prompt_ids, read_json, read_jsonl,
                    require, run_manifest, write_json, write_jsonl)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', choices=['mlx', 'cuda'], required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--question-ids', help='Optional smoke-test subset; omit for all 2,000 questions.')
    args = p.parse_args()
    questions, _ = frozen_inputs()
    ids = sorted(questions)
    if args.question_ids:
        selected = set(args.question_ids.split(','))
        require(selected <= set(ids), 'Unknown question ID')
        ids = [qid for qid in ids if qid in selected]
    variants = {(r['question_id'], r['variant_id']): r['question']
                for r in read_jsonl(ROOT / 'data/paraphrases_10000.jsonl')}
    prompts = [{'question_id': qid, 'variant_id': style,
                'question': questions[qid]['question'] if style == 'original' else variants[(qid, style)]}
               for qid in ids for style in STYLES]
    out = output_dir(args.out)
    backend = load_backend(args.backend, args.model)
    manifest = run_manifest(backend, [key(r) for r in prompts])
    manifest.update({'scope': 'answer accuracy and paraphrase sensitivity; no activation capture or patching',
                     'n_questions': len(ids), 'n_prompts': len(prompts),
                     'question_ids': ids, 'selection': 'all frozen IDs' if not args.question_ids else 'explicit smoke subset'})
    manifest.pop('probability_dtype')
    bind_manifest(out / 'run_manifest.json', manifest)
    input_dir, records = out / 'inputs', out / 'inference' / 'records'
    records.mkdir(parents=True, exist_ok=True)
    write_jsonl(input_dir / 'questions.jsonl', [questions[qid] for qid in ids])
    write_jsonl(input_dir / 'prompts.jsonl', prompts)
    encoded = [prompt_ids(backend.tokenizer, r['question'], backend.profile) for r in prompts]
    all_rows = []
    start = time.monotonic()
    generated = 0
    for index, (row, tokens) in enumerate(zip(prompts, encoded), 1):
        path = records / (key(row) + '.json')
        if path.exists():
            saved = read_json(path)
            require(key(saved) == key(row) and saved['prompt_token_ids'] == tokens
                    and identity(saved) == saved['response_sha256'], 'Changed or corrupt saved response')
        else:
            before = time.monotonic()
            saved = {'question_id': row['question_id'], 'variant_id': row['variant_id'],
                     'prompt_token_ids': tokens, **backend.generate(tokens)}
            require(saved['generated_token_ids'] and
                    len(saved['generated_token_ids']) == len(saved['generated_token_logprobs']) and
                    all(math.isfinite(v) for v in saved['generated_token_logprobs']), 'Invalid generated sequence')
            saved['inference_seconds'] = time.monotonic() - before
            saved['response_sha256'] = identity(saved)
            write_json(path, saved)
            generated += 1
            backend.clear()
        all_rows.append(saved)
        if index % 25 == 0 or index == len(prompts):
            elapsed = time.monotonic() - start
            progress = {'completed_prompts': index, 'total_prompts': len(prompts),
                        'new_prompts_this_session': generated, 'session_seconds': elapsed,
                        'status': 'complete' if index == len(prompts) else 'running'}
            write_json(out / 'inference' / 'progress.json', progress)
            print(f'{index}/{len(prompts)} prompts; {generated} new in {elapsed:.1f}s', flush=True)
    write_jsonl(out / 'inference' / 'responses.jsonl', all_rows)
    write_json(out / 'inference' / 'completion.json', {
        'n_questions': len(ids), 'n_prompts': len(all_rows),
        'total_generated_tokens': sum(r['generation_tokens'] for r in all_rows),
        'at_token_limit': sum(r['at_token_limit'] for r in all_rows),
        'summed_inference_seconds': sum(r['inference_seconds'] for r in all_rows),
        'max_prompt_tokens_seen': max(map(len, encoded))})


if __name__ == '__main__':
    main()
