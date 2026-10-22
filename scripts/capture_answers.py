"""Capture all model layers for saved answers, verifying generation-path parity."""
import argparse
from pathlib import Path
import time

import numpy as np

from common import (ROOT, bind_manifest, identity, key, load_backend, output_dir,
                    prompt_ids, read_json, read_jsonl, repo_relative, require, run_manifest, sha,
                    write_csv, write_json, write_jsonl)
from infer import layer_metrics
from model_profiles import architecture


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--answers', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--backend', choices=['mlx', 'cuda'], required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--limit-prompts', type=int, help='Optional resumable smoke check.')
    args = p.parse_args()
    source, out = Path(args.answers).resolve(), output_dir(args.out)
    rows = read_jsonl(source / 'inference/responses.jsonl')
    prompts = read_jsonl(source / 'inputs/prompts.jsonl')
    questions = {r['question_id']: r for r in read_jsonl(source / 'inputs/questions.jsonl')}
    old = read_json(source / 'run_manifest.json')
    old_with_architecture = {**old, **architecture(old)}
    require([key(r) for r in rows] == [key(p) for p in prompts] == old['prompt_keys'], 'Coverage mismatch')
    require(all(identity(r) == r['response_sha256'] for r in rows), 'Response identity mismatch')
    backend = load_backend(args.backend, args.model)
    current = run_manifest(backend, old['prompt_keys'])
    for field in ('model_id', 'model_revision', 'backend', 'packages', 'hardware', 'dtype',
                  'parameter_tensor_dtypes', 'system_prompt', 'enable_thinking',
                  'num_hidden_layers', 'hidden_size', 'layer_types', 'temperature', 'generation_seed', 'max_new_tokens', 'max_prompt_tokens',
                  'batch_size', 'eos_token_ids', 'chat_template_sha256', 'execution', 'input_sha256'):
        require(current[field] == old_with_architecture[field], f'Answer-run configuration changed: {field}')
    current['code_sha256'] = {name: sha(ROOT / 'scripts' / name) for name in
                             ('common.py', 'model_profiles.py', 'infer.py', f'backend_{args.backend}.py', 'capture_answers.py')}
    current.update(scope=f'{backend.n_layers}-layer capture of every saved answer prompt',
                   source_answers=str(repo_relative(source)),
                   source_sha256={name: sha(source / name) for name in
                       ('run_manifest.json', 'inference/responses.jsonl', 'inputs/prompts.jsonl', 'inputs/questions.jsonl')})
    bind_manifest(out / 'capture_manifest.json', current)
    (out / 'records').mkdir(exist_ok=True)
    (out / 'activations').mkdir(exist_ok=True)
    captured, layers = [], []
    start = time.monotonic()
    for index, (row, prompt) in enumerate(zip(rows, prompts), 1):
        if args.limit_prompts and index > args.limit_prompts:
            break
        dest = out / 'records' / (key(row) + '.json')
        activation = out / 'activations' / (key(row) + '.npz')
        require(prompt_ids(backend.tokenizer, prompt['question'], backend.profile) == row['prompt_token_ids'], 'Prompt token mismatch')
        if dest.exists():
            saved = read_json(dest)
            require(saved['response_sha256'] == identity(row) and activation.exists(), 'Changed capture')
            require(sha(activation) == saved['activation_sha256'], 'Activation hash mismatch')
        else:
            base = backend.baseline(row['prompt_token_ids'])
            first, lp = backend.greedy(base['logits'])
            require(first == row['generated_token_ids'][0] and lp == row['generated_token_logprobs'][0],
                    f'Capture differs from saved generation: {key(row)}')
            residuals = np.stack([backend.to_numpy(s) for s in base['states']])
            require(residuals.shape == (backend.n_layers, backend.hidden_size) and np.isfinite(residuals).all(), 'Invalid capture')
            np.savez_compressed(activation, residuals=residuals,
                                prompt_token_ids=np.array(row['prompt_token_ids'], dtype=np.int32))
            saved = {**row, 'activation_sha256': sha(activation),
                     'validation': {'first_token_matches': True, 'first_logprob_error': 0.0,
                                    'residual_dtype': 'bfloat16', 'cache_state_dtypes': base['cache_dtypes']},
                     'layer_metrics': layer_metrics(backend, row, base['states'], questions[row['question_id']]['answer'])}
            write_json(dest, saved)
            del base
            backend.clear()
        captured.append({k: v for k, v in saved.items() if k != 'layer_metrics'})
        layers.extend(saved['layer_metrics'])
        if index % 25 == 0 or index == len(rows) or index == args.limit_prompts:
            progress = {'completed_prompts': index, 'total_prompts': len(rows),
                        'session_seconds': time.monotonic() - start,
                        'status': 'complete' if index == len(rows) else 'partial'}
            write_json(out / 'capture_progress.json', progress)
            print(f'{index}/{len(rows)} captured; {progress["session_seconds"]:.1f}s', flush=True)
    write_jsonl(out / 'responses.jsonl', captured)
    write_csv(out / 'layer_metrics.csv', layers)


if __name__ == '__main__':
    main()
