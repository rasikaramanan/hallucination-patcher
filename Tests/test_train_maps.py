"""Synthetic CPU tests: no production LIMA fitting or checkpoint selection on the laptop."""
import copy
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Scripts"))
import map_models as maps
import train_maps as trainer


def statistics(layers):
    return {"mean": torch.zeros(layers, dtype=torch.float64), "std": torch.ones(layers, dtype=torch.float64)}


def settings(epochs=6):
    return {"seed": 42, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0,
            "batch_size": 4, "max_epochs": epochs, "early_stopping_patience_epochs": 20}


def architecture(same_layer=False):
    return {"source_layers": 3, "target_layers": 3, "source_hidden": 4, "target_hidden": 5,
            "ff_width": 6, "same_layer": same_layer, "temperature": 1.0, "key_hidden": 4}


class MapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        generator = torch.Generator().manual_seed(11)
        cls.x = torch.randn(20, 3, 4, generator=generator)
        cls.y = torch.randn(20, 3, 5, generator=generator)
        cls.norm = {"source": statistics(3), "target": statistics(3)}

    def train(self, directory, callback=None, config=None):
        return trainer.train_configuration(directory, "matcha", architecture(), 0.01, config or settings(),
                    self.norm, self.x[:12], self.y[:12], self.x[12:16], self.y[12:16], "binding", callback)

    def test_train_only_population_statistics_and_roundtrip(self):
        a = np.arange(5 * 3 * 4, dtype=np.float32).reshape(5, 3, 4)
        train = [0, 2, 4]
        fitted = maps.fit_statistics(a, train, chunk_size=2)
        np.testing.assert_allclose(fitted["mean"].numpy(), a[train].mean((0, 2), dtype=np.float64), atol=1e-12)
        np.testing.assert_allclose(fitted["std"].numpy(), a[train].astype(np.float64).std((0, 2)), atol=1e-12)
        self.assertEqual(fitted["coordinates_per_layer"], 12)
        changed = a.copy()
        changed[[1, 3]] = 1e10
        again = maps.fit_statistics(changed, train, chunk_size=2)
        self.assertTrue(torch.equal(fitted["mean"], again["mean"]))
        self.assertTrue(torch.equal(fitted["std"], again["std"]))
        norm = maps.LayerNormalizer(fitted)
        torch.testing.assert_close(norm.inverse(norm(torch.from_numpy(a))), torch.from_numpy(a))
        constant = maps.fit_statistics(np.ones((3, 2, 4)), [0, 1])
        torch.testing.assert_close(constant["std"], torch.full((2,), 1e-6, dtype=torch.float64))

    def test_matcha_formula_and_input_dependent_attention(self):
        torch.manual_seed(3)
        model = maps.LayerMap(**architecture())
        for parameter in model.ff.parameters():
            parameter.data.zero_()
        predicted, alpha = model(self.x[:2], return_alpha=True)
        expected_alpha = torch.softmax(torch.einsum("td,bsd->bts", model.queries, model.keys(self.x[:2])) /
                                       math.sqrt(4), dim=-1)
        expected = model.projection(torch.einsum("bts,bsh->bth", expected_alpha, self.x[:2]))
        torch.testing.assert_close(alpha, expected_alpha)
        torch.testing.assert_close(predicted, expected)
        torch.testing.assert_close(alpha.sum(-1), torch.ones(2, 3))
        self.assertFalse(torch.equal(alpha[0], alpha[1]))
        predicted.sum().backward()
        self.assertIsNotNone(model.queries.grad)
        self.assertIsNotNone(model.keys.weight.grad)
        self.assertGreater(float(model.keys.weight.grad.abs().sum()), 0)

    def test_identity_ablation_and_shared_feature_initialization(self):
        torch.manual_seed(42)
        matcha = maps.LayerMap(**architecture())
        torch.manual_seed(42)
        identity = maps.LayerMap(**architecture(True))
        for left, right in zip(matcha.projection.parameters(), identity.projection.parameters()):
            self.assertTrue(torch.equal(left, right))
        predicted, alpha = identity(self.x[:2], return_alpha=True)
        expected = identity.projection(self.x[:2])
        expected += identity.ff(expected)
        torch.testing.assert_close(predicted, expected)
        torch.testing.assert_close(alpha, torch.eye(3).expand(2, -1, -1))
        self.assertFalse(any(name.startswith(("queries", "keys")) for name, _ in identity.named_parameters()))

    def test_epoch_resume_is_bitwise_equal_and_completed_runs_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            full = self.train(root / "full")
            def interrupt(item):
                if item["epoch"] == 2:
                    raise KeyboardInterrupt
            with self.assertRaises(KeyboardInterrupt):
                self.train(root / "resumed", interrupt)
            resumed = self.train(root / "resumed")
            self.assertEqual(full["history"], resumed["history"])
            self.assertEqual(full["best_epoch"], resumed["best_epoch"])
            a = torch.load(root / "full/best.pt", weights_only=True)
            b = torch.load(root / "resumed/best.pt", weights_only=True)
            for name in a["state_dict"]:
                self.assertTrue(torch.equal(a["state_dict"][name], b["state_dict"][name]), name)
            before = {p.name: (trainer.sha(p), p.stat().st_mtime_ns) for p in (root / "full").iterdir()}
            self.train(root / "full")
            self.assertEqual(before, {p.name: (trainer.sha(p), p.stat().st_mtime_ns) for p in (root / "full").iterdir()})
            loaded = maps.load_aligned_map(root / "full/best.pt")
            loaded_output = loaded(self.x[:2])
            native = maps.LayerMap(**a["architecture"])
            native.load_state_dict(a["state_dict"])
            torch.testing.assert_close(loaded_output, native(self.x[:2]))

    def test_cursor_recovers_orphan_slot_and_detects_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            def interrupt(item):
                raise KeyboardInterrupt
            with self.assertRaises(KeyboardInterrupt):
                self.train(out, interrupt)
            cursor = trainer.read_json(out / "resume.json")
            self.assertEqual(cursor["file"], "resume_0.pt")
            (out / "resume_1.pt").write_bytes(b"uncommitted orphan")
            completed = self.train(out)
            self.assertTrue(completed["complete"])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            with self.assertRaises(KeyboardInterrupt):
                self.train(out, interrupt)
            cursor = trainer.read_json(out / "resume.json")
            with (out / cursor["file"]).open("ab") as f:
                f.write(b"corrupt")
            with self.assertRaisesRegex(RuntimeError, "Resume checkpoint checksum"):
                self.train(out)

    def test_patience_and_first_epoch_tie_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = settings(10)
            config["early_stopping_patience_epochs"] = 2
            with patch.object(trainer, "validation_mse", return_value=1.0):
                result = self.train(Path(tmp) / "run", config=config)
            self.assertEqual(result["epochs_run"], 3)
            self.assertEqual(result["best_epoch"], 1)
        self.assertAlmostEqual(trainer.lr_factor(1, 20), 0.5)
        self.assertEqual(trainer.lr_factor(2, 20), 1.0)
        self.assertEqual(trainer.lr_factor(20, 20), 0.0)

    def test_ridge_matches_primal_closed_form_and_validation_selection(self):
        x, y, xv, yv = self.x[:8, 0].double(), self.y[:8].double(), self.x[12:16, 0].double(), self.y[12:16].double()
        penalties = [0.01, 1.0, 10.0]
        factor = maps.ridge_fit_source(x, y, xv, yv, penalties)
        xm, ym = x.mean(0), y.mean(0)
        losses, predictions = [], []
        for penalty in penalties:
            w = torch.linalg.solve((x-xm).T @ (x-xm) + penalty * torch.eye(4, dtype=torch.float64),
                                   (x-xm).T @ (y-ym).flatten(1))
            predicted = ((xv-xm) @ w).reshape(yv.shape) + ym
            predictions.append(predicted)
            losses.append((predicted-yv).square().mean((0, 2)))
        loss_grid = torch.stack(losses)
        torch.testing.assert_close(factor["validation_mse_grid"], loss_grid, rtol=1e-9, atol=1e-10)
        best = loss_grid.argmin(0)
        predicted = maps.ridge_predict_source(xv, x, y, factor)
        expected = torch.stack([predictions[int(best[layer])][:, layer] for layer in range(3)], dim=1).float()
        torch.testing.assert_close(predicted, expected)
        shifted = maps.ridge_fit_source(x+100, y-40, xv+100, yv-40, penalties)
        torch.testing.assert_close(shifted["validation_mse_grid"], loss_grid, rtol=1e-8, atol=1e-9)
        tied = maps.ridge_fit_source(x, torch.zeros_like(y), xv, torch.zeros_like(yv), penalties)
        torch.testing.assert_close(tied["selected_penalties"], torch.full((3,), 0.01, dtype=torch.float64))

    def test_metrics_and_explicit_undefined_cases(self):
        actual = self.y[:4]
        for layer in maps.layer_metrics(actual, actual):
            self.assertAlmostEqual(layer["r2"], 1)
            self.assertAlmostEqual(layer["cosine"], 1)
            self.assertEqual(layer["retrieval_r1"], 1)
        zero = torch.zeros(4, 1, 5)
        result = maps.layer_metrics(zero, zero)[0]
        self.assertIsNone(result["r2"])
        self.assertIsNone(result["cosine"])
        self.assertIsNone(result["retrieval_r1"])
        self.assertEqual(result["n_prompts"], 4)
        tied = maps.layer_metrics(torch.ones_like(zero), torch.ones_like(zero))[0]
        self.assertEqual(tied["retrieval_r1"], 0.25)

    def test_synthetic_end_to_end_fit_select_evaluate_and_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, states = Path(tmp) / "maps", Path(tmp) / "states"
            out.mkdir(); states.mkdir()
            # Storage dtype matches collection; use only synthetic data.
            np.save(states / "gemma.npy", self.x.numpy().astype(np.float16))
            np.save(states / "ministral.npy", self.y.numpy().astype(np.float16))
            x = torch.from_numpy(np.load(states / "gemma.npy").astype(np.float32))
            y = torch.from_numpy(np.load(states / "ministral.npy").astype(np.float32))
            configs, selected = [], {}
            for kind, same in [("matcha", False), ("same_layer", True)]:
                config = {"id": kind, "kind": kind, "architecture": architecture(same)}
                configs.append(config)
                complete = trainer.train_configuration(out/"learned"/kind, kind, config["architecture"], 0.01,
                    settings(2), self.norm, x[:12], y[:12], x[12:16], y[12:16], "binding")
                selected[kind] = {"config_id": kind, "best_validation_mse": complete["best_validation_mse"],
                                  "best_epoch": complete["best_epoch"], "best_sha256": complete["best_sha256"]}
            trainer.train_ridge(out, x[:12], y[:12], x[12:16], y[12:16], self.norm, [1,2,3], [0.1,1.0], "binding")
            trainer.atomic_json(out/"selected.json", {"manifest_sha256":"binding", "learned":selected,
                "selection_split":"LIMA validation only", "official_test_seen_for_selection":False})
            trainer.verify_selections(out, configs, [1,2,3], "binding")
            result = trainer.evaluate(out, states, [16,17,18,19], selected, [1,2,3], "cpu", "binding", False)
            self.assertEqual(result["n_prompts"], 4)
            self.assertEqual(len(result["ridge"]), 3)
            bank = maps.RidgeBank(out / "ridge")
            prediction = bank.predict(x[16:], 1)
            torch.testing.assert_close(torch.tensor([r["mse"] for r in maps.layer_metrics(prediction, y[16:])]),
                                       torch.tensor([r["mse"] for r in result["ridge"][0]["per_target_layer"]]))
            with self.assertRaises(RuntimeError):
                bank.predict(x[16:], 0)
            trainer.figures(out, states, [12,13,14,15], selected, "cpu", result)
            self.assertTrue((out/"matcha_alpha.png").is_file())
            self.assertTrue((out/"ridge_r2.png").is_file())
            self.assertEqual(trainer.read_json(out/"matcha_alpha_validation.json")["split"], "LIMA validation")
            altered = copy.deepcopy(selected)
            altered["matcha"]["best_validation_mse"] = -1
            trainer.atomic_json(out/"selected.json", {"manifest_sha256":"binding", "learned":altered,
                "selection_split":"LIMA validation only", "official_test_seen_for_selection":False})
            with self.assertRaisesRegex(RuntimeError, "validation argmin"):
                trainer.verify_selections(out, configs, [1,2,3], "binding")


if __name__ == "__main__":
    unittest.main(verbosity=2)
