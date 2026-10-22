"""GPU compatibility checks before committing to a full experiment."""
import argparse
from common import frozen_inputs, load_backend, prompt_ids, require


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', choices=['cuda', 'mlx'], required=True)
    p.add_argument('--model', required=True)
    args = p.parse_args()
    questions, _ = frozen_inputs()
    backend = load_backend(args.backend, args.model)
    prompts = [prompt_ids(backend.tokenizer, questions[q]['question'], backend.profile)
               for q in ('bb_6860', 'jp_3598')]
    generated = [backend.generate(ids) for ids in prompts]
    for ids, result in zip(prompts, generated):
        repeated = backend.generate(ids)
        require(result == repeated, 'Greedy generation is not repeatable.')
        base = backend.baseline(ids)
        token, lp = backend.greedy(base['logits'])
        require(token == result['generated_token_ids'][0] and lp == result['generated_token_logprobs'][0],
                'Generation/capture parity failed.')
        require(len(base['states']) == backend.n_layers and
                all(backend.to_numpy(s).shape == (backend.hidden_size,) for s in base['states']),
                'Capture shape mismatch.')
    # Exercise both unconditioned and teacher-forced shared-prefix contexts.
    prefixes = [[], generated[0]['generated_token_ids'][:1]]
    for prefix in prefixes:
        require(not any(t in backend.eos for t in prefix), 'Smoke answer has no non-EOS prefix.')
        target, donor = [backend.baseline(ids, prefix) for ids in prompts]
        for layer in range(1, backend.n_layers + 1):
            unchanged = backend.suffix(target, target['states'][layer - 1], layer)
            require(backend.error(unchanged, target['logits']) == 0, f'No-op mismatch at {layer}.')
            patched = backend.suffix(target, donor['states'][layer - 1], layer)
            full, _ = backend.full_patch(target, donor['states'][layer - 1], layer)
            require(backend.error(patched, full) == 0, 'Full/suffix path mismatch.')
            if layer == backend.n_layers:
                require(backend.error(patched, donor['logits']) == 0, 'Endpoint donor readout mismatch.')
        for base in (target, donor):
            require(backend.error(backend.unchanged_logits(base), base['logits']) == 0, 'Prefix cache was mutated.')
    print(f'PASS: {backend.profile["model_id"]}; {backend.n_layers} layers × {backend.hidden_size} channels; '
          'repeatability, generation/capture, no-op, endpoint, continuation path, prefix-cache checks.')


if __name__ == '__main__':
    main()
