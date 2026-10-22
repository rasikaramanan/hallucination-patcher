"""CPU regressions for the protocol shared by Qwen and Gemma."""
import copy
from pathlib import Path
import sys
import unittest
import tempfile
import contextlib
import io
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from common import CONDITIONS, ROOT, frozen_inputs, read_json, read_jsonl, score_answer
from model_profiles import architecture, model_profile, GEMMA_ID, QWEN_ID
from summarize import adjacent_changes, compare_expected, patch_summary
from patch import collect_patches, pairs_for_shard
import common


class ModelSupportTests(unittest.TestCase):
    def test_answer_summary_separates_model_token_identities(self):
        import summarize_answers
        reference = read_jsonl(ROOT / 'reference/responses.jsonl')
        qid = reference[0]['question_id']
        rows = [r for r in reference if r['question_id'] == qid]
        questions, _ = frozen_inputs()
        by_key = {common.key(p): p for p in read_jsonl(ROOT / 'data/evaluation_prompts_600.jsonl')}
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            common.write_jsonl(run / 'inputs/questions.jsonl', [questions[qid]])
            common.write_jsonl(run / 'inputs/prompts.jsonl', [by_key[common.key(r)] for r in rows])
            common.write_jsonl(run / 'inference/responses.jsonl', rows)
            manifest = {'input_sha256': {}, 'n_questions': 1, 'question_ids': [qid],
                        'prompt_keys': [common.key(r) for r in rows]}
            for model_id in (GEMMA_ID, QWEN_ID):
                common.write_json(run / 'run_manifest.json', {**manifest, 'model_id': model_id})
                with patch.object(summarize_answers, 'output_dir', return_value=run), \
                     patch.object(sys, 'argv', ['summarize_answers.py', '--run', str(run)]), \
                     contextlib.redirect_stdout(io.StringIO()):
                    summarize_answers.main()
                result = read_json(run / 'analysis/summary.json')['reference_comparison']
                if model_id == GEMMA_ID:
                    self.assertEqual(result['status'], 'not_applicable_different_model')
                    self.assertEqual(result['reference_model_id'], QWEN_ID)
                else:
                    self.assertEqual(result['identical_text_and_token_ids'], 6)
                    self.assertEqual(result['changed_responses'], 0)

    def test_patch_shards_and_collection(self):
        pairs = [{'pair_id': f'p{i}', 'question_id': f'q{i // 2}'} for i in range(17)]
        shards = [pairs_for_shard(pairs, i, 4) for i in range(4)]
        flat = [p['pair_id'] for shard in shards for p in shard]
        self.assertEqual(len(flat), len(set(flat)))
        self.assertEqual(set(flat), {p['pair_id'] for p in pairs})
        self.assertEqual(pairs_for_shard(pairs), pairs)
        for index, count in [(-1, 4), (4, 4), (0, 0)]:
            with self.assertRaises(ValueError):
                pairs_for_shard(pairs, index, count)
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            selection = {'pairs': pairs, 'n_pairs': len(pairs)}
            for pair in pairs[:-1]:
                common.write_json(run / 'patch_records' / (pair['pair_id'] + '.json'), pair)
            with self.assertRaisesRegex(ValueError, 'Missing patch pair'):
                collect_patches(run, selection)
            last = run / 'patch_records' / (pairs[-1]['pair_id'] + '.json')
            common.write_json(last, {**pairs[-1], 'question_id': 'wrong'})
            with self.assertRaisesRegex(ValueError, 'another selection'):
                collect_patches(run, selection)
            common.write_json(last, pairs[-1])
            collect_patches(run, selection)
            self.assertEqual(read_jsonl(run / 'patches.jsonl'), pairs)

    def test_frozen_qwen_scores(self):
        questions, _ = frozen_inputs()
        self.assertEqual(len(questions), 2000)
        import csv
        with (ROOT / 'reference/answer_eval_2000_20261021/numerical/answers.csv').open() as f:
            answers = list(csv.DictReader(f))
        self.assertEqual(len(answers), 12000)
        self.assertEqual(sum(score_answer(r['generated_text'], questions[r['question_id']]['answer'])['strict_exact_match']
                             for r in answers), 1455)

    def test_legacy_patch_summary_unchanged(self):
        records = read_jsonl(ROOT / 'reference/patches.jsonl')
        selection = read_json(ROOT / 'reference/pair_selection.json')
        summary, *_ = patch_summary(records, selection)
        compare_expected(summary, read_json(ROOT / 'reference/expected_summary.json')['patching'])

    def test_gemma_endpoint_and_adjacent_coverage(self):
        # Extend a real, validated pair to 26 layers. A large artificial step
        # at layer 25 must remain searchable; the endpoint at 26 must not.
        record = copy.deepcopy(read_jsonl(ROOT / 'reference/patches.jsonl')[0])
        original = record['sweeps']
        record['sweeps'] = []
        for layer in range(1, 27):
            source = layer if layer < 24 else 23 if layer < 26 else 24
            for condition in CONDITIONS:
                row = copy.deepcopy(next(r for r in original if r['layer'] == source and r['condition'] == condition))
                row['layer'] = layer
                if condition == 'repair' and layer == 25:
                    row['correct_logit'] += 10000
                    row['margin'] += 10000
                    row['delta_margin'] += 10000
                record['sweeps'].append(row)
        selection = {'pairs': [{'pair_id': record['pair_id']}], 'n_pairs': 1}
        summary, pairs, flat, rates = patch_summary([record], selection, 26)
        self.assertEqual(summary['total_interventions'], 156)
        self.assertEqual(summary['no_op_interventions'], 52)
        self.assertEqual(len(rates), 26)
        self.assertIn('repair_any_before_endpoint', pairs[0])
        jumps, rankings, _, _, means = adjacent_changes([record], 26)
        self.assertEqual(len(means), 24 * 6)
        self.assertFalse(any(r['ranked'] for r in jumps if r['layer'] == 26))
        self.assertEqual(next(r for r in rankings if r['condition'] == 'repair')['largest_absolute_jump_layer'], 25)
        from plot import patch_plots, adjacent_plots
        data = {'architecture': {'num_hidden_layers': 26}, 'patches': [record], 'adjacent_question_means': means}
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            patch_plots(data, out / 'patching')
            adjacent_plots(data, {record['wrong_key']: 'Fixture question'}, out / 'adjacent')
            self.assertTrue((out / 'patching/aggregate_rates.png').exists())
            self.assertTrue((out / 'adjacent/adjacent_layer_jumps.png').exists())

    def test_empty_selection(self):
        summary, pairs, flat, rates = patch_summary([], {'pairs': [], 'n_pairs': 0}, 26)
        self.assertEqual(summary['total_interventions'], 0)
        self.assertIsNone(summary['nonterminal_intervention_rates']['repair']['question_balanced_rate'])
        self.assertEqual(adjacent_changes([], 26), ([], [], [], {}, []))

    def test_model_profiles(self):
        self.assertEqual(architecture({})['num_hidden_layers'], 24)
        gemma = architecture({'model_id': GEMMA_ID})
        self.assertEqual((gemma['num_hidden_layers'], gemma['hidden_size']), (26, 1152))
        self.assertEqual([i for i, t in enumerate(gemma['layer_types'], 1) if t == 'full_attention'], [6, 12, 18, 24])
        with self.assertRaises(ValueError):
            model_profile('unsupported')

    def test_mounted_run_directory_and_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp).resolve()
            root, volume = base / 'project', base / 'volume'
            root.mkdir()
            volume.mkdir()
            (root / 'runs').symlink_to(volume, target_is_directory=True)
            with patch.object(common, 'ROOT', root):
                out = common.output_dir(root / 'runs/example')
                self.assertEqual(out, volume / 'example')
                self.assertEqual(common.repo_relative(out), Path('runs/example'))
                with self.assertRaises(ValueError):
                    common.output_dir(base / 'outside')
                manifest = out / 'manifest.json'
                common.bind_manifest(manifest, {'model_id': GEMMA_ID})
                common.bind_manifest(manifest, {'model_id': GEMMA_ID})
                with self.assertRaises(ValueError):
                    common.bind_manifest(manifest, {'model_id': 'changed'})


if __name__ == '__main__':
    unittest.main()
