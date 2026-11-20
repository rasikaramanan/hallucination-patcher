"""Synthetic integration tests for registered TriviaQA collection; no model downloads."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Scripts"))
sys.path.insert(0, str(ROOT / "Tests"))
import collect_triviaqa as collector
from test_collect_states import TinyCausalModel, Tokenizer, frozen_api


class TriviaCollectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        model = TinyCausalModel().to(torch.bfloat16).eval()
        model.head.weight.data.zero_()  # A reproducible unique-first-index tie at token 0.
        cls.lm = SimpleNamespace(name="gemma", device="cpu", model=model, layers=model.layers,
                                 final_norm=model.norm, lm_head=model.head, tokenizer=Tokenizer(),
                                 n_layers=26, hidden_size=8)
        cls.api = frozen_api()
        cls.baseline = {"question_id": "q_test", "variant_id": "original", "question": "synthetic question",
                        "prompt_token_ids": [3, 7, 5], "generated_token_ids": [0, 1]}
        cls.array, cls.meta = collector.capture_one(cls.lm, cls.baseline, cls.api)

    def test_exact_triviaqa_path_and_frozen_first_token(self):
        calls = []
        api = SimpleNamespace(**vars(self.api))
        def ids(*args, **kwargs):
            calls.append(kwargs["dataset"])
            return self.api.prompt_ids(*args, **kwargs)
        api.prompt_ids = ids
        array, meta = collector.capture_one(self.lm, self.baseline, api)
        self.assertEqual(calls, ["triviaqa"])
        self.assertEqual(array.shape, (26, 8))
        self.assertEqual(meta["raw_top_token"], 0)
        self.assertEqual(meta["native_greedy_first_token"], 0)
        self.assertTrue(meta["first_token_reproduced"])
        self.assertTrue(meta["capture_logits_exact"])
        self.assertTrue(meta["final_layer_readout_exact"])
        self.assertTrue(all(not layer._forward_hooks for layer in self.lm.layers))

    def test_changed_prompt_or_first_token_stops_instead_of_dropping(self):
        changed = copy.deepcopy(self.baseline)
        changed["prompt_token_ids"][-1] = 9
        with self.assertRaisesRegex(RuntimeError, "prompt IDs differ"):
            collector.capture_one(self.lm, changed, self.api)
        changed = copy.deepcopy(self.baseline)
        changed["generated_token_ids"][0] = 1
        with self.assertRaisesRegex(RuntimeError, "stop, do not drop"):
            collector.capture_one(self.lm, changed, self.api)

    def test_hook_changes_are_detected(self):
        api = SimpleNamespace(**vars(self.api))
        def altered(*args, **kwargs):
            logits, cache, states = self.api.step(*args, **kwargs)
            return logits + 1, cache, states
        api.step = altered
        with self.assertRaisesRegex(RuntimeError, "capture changes logits"):
            collector.capture_one(self.lm, self.baseline, api)

    def test_registered_model_key_sets_and_pilot(self):
        selection = collector.read_json(ROOT / "Numerical/eval_items.json")
        paths = {"gemma": ROOT / "Runs/gemma_greedy/all/responses.jsonl",
                 "ministral": ROOT / "Inputs/ministral/greedy_responses.jsonl"}
        for model, count in [("gemma", 902), ("ministral", 736)]:
            baseline = {collector.key(r): r for r in collector.read_jsonl(paths[model])}
            keys = selection["required_state_keys"][model]
            self.assertEqual(len(keys), count)
            self.assertIs(collector.choose_keys(keys, baseline, model, selection, None), keys)
            pilot = collector.choose_keys(keys, baseline, model, selection, 6)
            self.assertEqual(len(pilot), 6)
            self.assertTrue(set(pilot) <= set(keys))
            self.assertEqual(max(len(baseline[k]["prompt_token_ids"]) for k in pilot),
                             max(len(baseline[k]["prompt_token_ids"]) for k in keys))
            self.assertIn(selection["primary"][0]["item_id"], pilot)
            self.assertIn(selection["map_noop"][0]["item_id"], pilot)
            if model == "gemma":
                self.assertIn(selection["primary"][0]["gemma_wrong_key"], pilot)
                self.assertIn(selection["primary"][0]["shuffled_key"], pilot)
        with self.assertRaises(RuntimeError):
            collector.safe_key("../../outside")

    def make_records(self, out):
        rows = [copy.deepcopy(self.baseline), {**self.baseline, "variant_id": "lexical"}]
        directory = out / "records/gemma"
        directory.mkdir(parents=True)
        for i, row in enumerate(rows):
            meta = {**self.meta, "item_id": collector.key(row)}
            collector.save_record(directory, row, i, "binding", self.array, meta)
        collector.atomic_json(out / "gemma_checks.json", {"manifest_sha256": "binding",
            "self_check": {"state_shape": [26,8], "layers_captured": 26}})
        return rows, directory

    def test_records_aggregates_and_finished_resume_are_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rows, directory = self.make_records(out)
            array, meta = collector.load_record(directory, rows[0], 0, "gemma", (26,8), "binding")
            np.testing.assert_array_equal(array, self.array)
            self.assertEqual(meta["item_id"], "q_test__original")
            summary = collector.aggregate(out, rows, "gemma", (26,8), "binding")
            self.assertEqual(summary["first_token_reproduced"], 2)
            self.assertEqual(summary["first_token_mismatches"], 0)
            before = {p.name: (collector.sha(p),p.stat().st_mtime_ns) for p in out.iterdir() if p.is_file()}
            self.assertEqual(summary, collector.aggregate(out, rows, "gemma", (26,8), "binding"))
            self.assertEqual(before, {p.name: (collector.sha(p),p.stat().st_mtime_ns) for p in out.iterdir() if p.is_file()})
            with self.assertRaisesRegex(RuntimeError, "overwrite a committed"):
                collector.save_record(directory, rows[0], 0, "binding", self.array, self.meta)

    def test_corruption_and_wrong_source_bindings_refuse_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rows, directory = self.make_records(out)
            with self.assertRaisesRegex(RuntimeError, "Wrong record binding"):
                collector.load_record(directory, rows[0], 0, "gemma", (26,8), "other-binding")
            path = directory / "q_test__original.npy"
            original = path.read_bytes()
            path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
            with self.assertRaisesRegex(RuntimeError, "Corrupt state payload"):
                collector.load_record(directory, rows[0], 0, "gemma", (26,8), "binding")
            path.write_bytes(original)
            marker = directory / "q_test__original.json"
            changed = collector.read_json(marker)
            changed["raw_top_token"] = 99
            collector.atomic_json(marker, changed)
            with self.assertRaisesRegex(RuntimeError, "Corrupt metadata"):
                collector.load_record(directory, rows[0], 0, "gemma", (26,8), "binding")

    def test_orphan_state_can_be_recovered(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "q_test__original.npy").write_bytes(b"interrupted payload")
            collector.save_record(directory, self.baseline, 0, "binding", self.array, self.meta)
            saved, _ = collector.load_record(directory, self.baseline, 0, "gemma", (26,8), "binding")
            np.testing.assert_array_equal(saved, self.array)


if __name__ == "__main__":
    unittest.main(verbosity=2)
