"""CPU integration tests for the collector; no checkpoints, downloads, or GPU required."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Scripts"))
import collect_states as collector


class Tokenizer:
    def apply_chat_template(self, *args, **kwargs):
        return "rendered prompt"

    def encode(self, *args, **kwargs):
        return [3, 7, 5]

    def decode(self, ids):
        return repr(ids)


class TinyCausalModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(32, 8)
        self.layers = nn.ModuleList([nn.Linear(8, 8) for _ in range(26)])
        self.norm = nn.LayerNorm(8)
        self.head = nn.Linear(8, 16, bias=False)

    def forward(self, input_ids, past_key_values=None, output_hidden_states=False, **kwargs):
        cache = past_key_values if past_key_values is not None else {"sum": 0}
        position = (input_ids.cumsum(-1) + cache["sum"]).to(torch.bfloat16)
        h = self.embed(input_ids) + position.unsqueeze(-1) / 100
        history = [h]
        self.block_outputs = []
        for layer in self.layers:
            h = layer(h)
            history.append(h)
            self.block_outputs.append(h.detach().clone())
        normalized = self.norm(h)
        cache["sum"] += int(input_ids.sum())
        return SimpleNamespace(logits=self.head(normalized[:, -1:, :]), past_key_values=cache,
                               hidden_states=tuple(history[:-1] + [normalized]))


def frozen_api():
    # Execute the actual frozen hook/prefill/step functions without importing GPU-specific models.
    names = {"require", "prompt_ids", "prefill", "step", "last_token_states", "readout", "max_abs_diff", "self_check"}
    tree = ast.parse((ROOT / "Scripts/load_models.py").read_text(encoding="utf-8"))
    ns = {"torch": torch, "copy": copy, "SYSTEM_PROMPT": "instruction",
          "MAX_PROMPT_TOKENS": 1024, "LIMA_MAX_PROMPT_TOKENS": 2048}
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=body, type_ignores=[]), "<frozen loader functions>", "exec"), ns)
    return SimpleNamespace(**{name: ns[name] for name in names})


def row(index=0, split="train"):
    text = "same complete test prompt"
    return {"id": f"train:{index}", "split": split, "prompt": text,
            "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "lengths": {"gemma": 3, "ministral": 3}}


class CollectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        cls.api = frozen_api()
        model = TinyCausalModel().to(torch.bfloat16).eval()
        cls.lm = SimpleNamespace(name="gemma", device="cpu", model=model, layers=model.layers,
                                 final_norm=model.norm, lm_head=model.head, tokenizer=Tokenizer(),
                                 n_layers=26, hidden_size=8)
        cls.array, cls.metadata = collector.capture_one(cls.lm, row(), cls.api)

    def test_capture_uses_all_pre_norm_blocks_and_removes_hooks(self):
        expected = torch.stack([h[0, -1] for h in self.lm.model.block_outputs]).float().numpy().astype(np.float16)
        np.testing.assert_array_equal(self.array, expected)
        self.assertEqual(self.array.shape, (26, 8))
        self.assertTrue(all(not layer._forward_hooks for layer in self.lm.layers))
        self.assertTrue(self.metadata["capture_logits_exact"])
        self.assertTrue(self.metadata["final_layer_readout_exact"])
        self.assertFalse(np.array_equal(self.array[-1], self.lm.final_norm(
            torch.tensor(self.array[-1], dtype=torch.bfloat16)).float().detach().numpy()))

    def test_capture_refuses_changed_uncaptured_logits(self):
        def bad_step(*args, **kwargs):
            logits, cache, states = self.api.step(*args, **kwargs)
            return logits + 1, cache, states
        api = SimpleNamespace(**vars(self.api), unused=None)
        api.step = bad_step
        with self.assertRaisesRegex(RuntimeError, "capture changes logits"):
            collector.capture_one(self.lm, row(), api)

    def test_float16_overflow_stops_without_dropping_item(self):
        states = torch.full((26, 8), 100000.0, dtype=torch.bfloat16)
        logits = torch.zeros(16, dtype=torch.bfloat16)
        api = SimpleNamespace(prompt_ids=lambda *a, **k: [3, 7, 5],
                              last_token_states=lambda *a: (states, logits, {}),
                              step=lambda *a, **k: (logits[None, None], {}, []),
                              readout=lambda *a: logits[None, None])
        with self.assertRaisesRegex(RuntimeError, "float16 storage overflows"):
            collector.capture_one(self.lm, row(), api)

    def test_pilot_contains_longest_and_all_splits(self):
        with (ROOT / "Numerical/lima_prepared_v2/prompts.jsonl").open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        selected = collector.select_rows(rows, 4)
        self.assertEqual(len(selected), 4)
        self.assertEqual({r["split"] for r in selected}, {"train", "validation", "test"})
        self.assertEqual(max(max(r["lengths"].values()) for r in selected), 1714)
        self.assertIs(collector.select_rows(rows, None), rows)
        with self.assertRaises(RuntimeError):
            collector.select_rows(rows, 0)

    def make_records(self, out, rows):
        directory = out / "records/gemma"
        directory.mkdir(parents=True)
        for index, item in enumerate(rows):
            metadata = {**self.metadata, "item_id": item["id"], "split": item["split"]}
            collector.save_record(directory, item, index, "binding", self.array, metadata)
        collector.atomic_json(out / "gemma_checks.json", {"manifest_sha256": "binding",
            "self_check": {"layers_captured": 26, "state_shape": [26, 8]}})
        return directory

    def test_atomic_records_and_aggregate_reproduce_exactly(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rows = [row(0), row(1, "validation")]
            directory = self.make_records(out, rows)
            saved, meta = collector.load_record(directory, rows[0], 0, "gemma", (26, 8), "binding")
            np.testing.assert_array_equal(saved, self.array)
            self.assertEqual(meta["prompt_token_ids"], [3, 7, 5])
            summary = collector.aggregate_model(out, rows, "gemma", (26, 8), "binding")
            self.assertEqual(summary["shape"], [2, 26, 8])
            self.assertEqual(summary["split_counts"], {"train": 1, "validation": 1})
            before = {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()}
            again = collector.aggregate_model(out, rows, "gemma", (26, 8), "binding")
            self.assertEqual(summary, again)
            self.assertEqual(before, {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()})
            with self.assertRaisesRegex(RuntimeError, "overwrite a committed record"):
                collector.save_record(directory, rows[0], 0, "binding", self.array, self.metadata)

    def test_corrupt_payload_and_metadata_refuse_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            directory = self.make_records(out, [row()])
            path = directory / "train__0.npy"
            content = path.read_bytes()
            path.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
            with self.assertRaisesRegex(RuntimeError, "Missing/corrupt state"):
                collector.load_record(directory, row(), 0, "gemma", (26, 8), "binding")
            path.write_bytes(content)
            metadata = collector.read_json(directory / "train__0.json")
            metadata["prompt_token_ids"][0] = 99
            collector.atomic_json(directory / "train__0.json", metadata)
            with self.assertRaisesRegex(RuntimeError, "Corrupt record metadata"):
                collector.load_record(directory, row(), 0, "gemma", (26, 8), "binding")

    def test_orphan_payload_can_be_recovered(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "train__0.npy").write_bytes(b"interrupted uncommitted state file")
            collector.save_record(out, row(), 0, "binding", self.array, self.metadata)
            saved, _ = collector.load_record(out, row(), 0, "gemma", (26, 8), "binding")
            np.testing.assert_array_equal(saved, self.array)

    def test_manifest_mismatch_and_concurrent_writer_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "output"
            out.mkdir()
            binding = collector.bind_manifest(out, {"dataset": "lima", "pilot": True})
            self.assertEqual(binding, collector.bind_manifest(out, {"dataset": "lima", "pilot": True}))
            with self.assertRaisesRegex(RuntimeError, "Resume refused"):
                collector.bind_manifest(out, {"dataset": "lima", "pilot": False})
            with collector.exclusive_output(out):
                with self.assertRaisesRegex(RuntimeError, "Another collector"):
                    with collector.exclusive_output(out):
                        self.fail("Concurrent writer entered the lock")


if __name__ == "__main__":
    unittest.main(verbosity=2)
