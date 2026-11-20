"""Activation maps, train-only normalization, and held-out metrics. No base LLM loading."""
import math
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def fit_statistics(array, train_indices, std_floor=1e-6, chunk_size=32):
    """Merge float64 population moments over training prompts and hidden coordinates only."""
    require(len(train_indices) > 0, "Empty statistics training set")
    count, mean, m2 = 0, np.zeros(array.shape[1], dtype=np.float64), np.zeros(array.shape[1], dtype=np.float64)
    for start in range(0, len(train_indices), chunk_size):
        batch = np.asarray(array[train_indices[start:start + chunk_size]], dtype=np.float64)
        require(bool(np.isfinite(batch).all()), "Non-finite training states")
        n = batch.shape[0] * batch.shape[2]
        local_mean = batch.mean(axis=(0, 2))
        local_m2 = np.square(batch - local_mean[None, :, None]).sum(axis=(0, 2))
        delta = local_mean - mean
        m2 += local_m2 + delta * delta * count * n / (count + n)
        mean += delta * n / (count + n)
        count += n
    raw_std = np.sqrt(np.maximum(m2 / count, 0))
    return {"mean": torch.from_numpy(mean), "std": torch.from_numpy(np.maximum(raw_std, std_floor)),
            "raw_std": torch.from_numpy(raw_std), "coordinates_per_layer": count,
            "training_prompts": len(train_indices), "std_floor": std_floor}


class LayerNormalizer(nn.Module):
    def __init__(self, statistics):
        super().__init__()
        self.register_buffer("mean", statistics["mean"].detach().clone().to(torch.float64))
        self.register_buffer("std", statistics["std"].detach().clone().to(torch.float64))

    def forward(self, states):
        require(states.shape[-2] == len(self.mean), "Wrong layer dimension")
        states = states.float()
        return (states - self.mean.float()[:, None]) / self.std.float()[:, None]

    def inverse(self, normalized):
        return normalized.float() * self.std.float()[:, None] + self.mean.float()[:, None]


class LayerMap(nn.Module):
    """MATCHA or identity-layer ablation, operating on normalized states."""
    def __init__(self, source_layers, target_layers, source_hidden, target_hidden, ff_width,
                 same_layer=False, temperature=1.0, key_hidden=None):
        super().__init__()
        self.architecture = {"source_layers": source_layers, "target_layers": target_layers,
                             "source_hidden": source_hidden, "target_hidden": target_hidden,
                             "ff_width": ff_width, "same_layer": same_layer,
                             "temperature": temperature, "key_hidden": key_hidden or source_hidden}
        self.same_layer, self.temperature = same_layer, float(temperature)
        self.key_hidden = key_hidden or source_hidden
        require(self.temperature > 0, "Temperature must be positive")
        # Construct the feature map first: seed 42 yields identical initial feature maps
        # across MATCHA temperatures and the identity-layer ablation.
        self.projection = nn.Linear(source_hidden, target_hidden)
        self.ff = nn.Sequential(nn.Linear(target_hidden, ff_width), nn.GELU(approximate="none"),
                                nn.Linear(ff_width, target_hidden))
        if same_layer:
            require(source_layers == target_layers, "Identity map requires equal layer counts")
            self.register_buffer("identity", torch.eye(source_layers, dtype=torch.float32))
        else:
            self.keys = nn.Linear(source_hidden, self.key_hidden, bias=False)
            self.queries = nn.Parameter(torch.empty(target_layers, self.key_hidden))
            nn.init.normal_(self.queries, mean=0.0, std=1.0)

    def forward(self, source, return_alpha=False):
        require(source.ndim == 3 and tuple(source.shape[1:]) ==
                (self.architecture["source_layers"], self.architecture["source_hidden"]), "Wrong source state shape")
        if self.same_layer:
            alpha = self.identity.expand(source.shape[0], -1, -1)
            mixed = source
        else:
            keys = self.keys(source)
            alpha = torch.softmax(torch.matmul(self.queries, keys.transpose(-1, -2)) /
                                  (math.sqrt(self.key_hidden) * self.temperature), dim=-1)
            mixed = torch.matmul(alpha, source)
        projected = self.projection(mixed)
        predicted = projected + self.ff(projected)
        return (predicted, alpha) if return_alpha else predicted


class AlignedMap(nn.Module):
    """Inference interface: native raw Gemma stack -> denormalized Ministral stack, float32."""
    def __init__(self, model, normalization):
        super().__init__()
        self.map = model
        self.source_norm = LayerNormalizer(normalization["source"])
        self.target_norm = LayerNormalizer(normalization["target"])

    def forward(self, raw_source, return_alpha=False):
        output = self.map(self.source_norm(raw_source), return_alpha=return_alpha)
        if return_alpha:
            predicted, alpha = output
            return self.target_norm.inverse(predicted), alpha
        return self.target_norm.inverse(output)


def load_aligned_map(path, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    require(payload["schema_version"] == 1 and payload["kind"] in ("matcha", "same_layer"), "Unknown map checkpoint")
    model = LayerMap(**payload["architecture"])
    model.load_state_dict(payload["state_dict"], strict=True)
    return AlignedMap(model, payload["normalization"]).to(device).eval()


def ridge_fit_source(x_train, y_train, x_validation, y_validation, penalties):
    """All target layers for one source layer. Dual float64 eigensolve; never an inverse.

    x: [N, Ds], y: [N, Lt, Dt]. Validation selects a penalty independently per target layer.
    The returned factorization plus shared training data represents every fitted cell exactly.
    """
    with torch.inference_mode():
        x, y = x_train.double(), y_train.double()
        xv, yv = x_validation.double(), y_validation.double()
        x_mean, y_mean = x.mean(0), y.mean(0)
        xc, yc = x - x_mean, y - y_mean
        eigenvalues, eigenvectors = torch.linalg.eigh(xc @ xc.T)
        require(bool(torch.isfinite(eigenvalues).all()), "Non-finite ridge factorization")
        require(float(eigenvalues.min()) + min(penalties) > 0, "Ridge Gram matrix is not numerically positive definite")
        transformed_y = eigenvectors.T @ yc.flatten(1)
        validation_basis = (xv - x_mean) @ xc.T @ eigenvectors
        losses = []
        for penalty in penalties:
            predicted = (validation_basis @ (transformed_y / (eigenvalues[:, None] + penalty))).reshape(yv.shape) + y_mean
            losses.append((predicted - yv).square().mean(dim=(0, 2)))
        loss_grid = torch.stack(losses)
        require(bool(torch.isfinite(loss_grid).all()), "Non-finite ridge validation loss")
        best = loss_grid.argmin(dim=0)  # torch chooses the first index on ties.
        penalty_values = torch.tensor(penalties, dtype=torch.float64, device=x.device)
        selected = penalty_values[best]
        return {"eigenvalues": eigenvalues, "eigenvectors": eigenvectors,
                "selected_penalties": selected, "validation_mse_grid": loss_grid,
                "selected_validation_mse": loss_grid.gather(0, best[None])[0]}


def ridge_predict_source(x_source, x_train, y_train, factor):
    """Predict every target layer for one source layer; inputs/outputs are normalized."""
    with torch.inference_mode():
        x, y, source = x_train.double(), y_train.double(), x_source.double()
        xm, ym = x.mean(0), y.mean(0)
        u, e = factor["eigenvectors"], factor["eigenvalues"]
        projected_y = (u.T @ (y - ym).flatten(1)).reshape(y.shape)
        scaled_y = projected_y / (e[:, None, None] + factor["selected_penalties"][None, :, None])
        predicted = (((source - xm) @ (x - xm).T @ u) @ scaled_y.flatten(1)).reshape(
            source.shape[0], *y.shape[1:]) + ym
        return predicted.float()


class RidgeBank:
    """Factorized ridge inference. Public layer arguments are 1-based."""
    def __init__(self, directory, device="cpu"):
        self.directory, self.device = Path(directory), torch.device(device)
        shared = torch.load(self.directory / "shared.pt", map_location="cpu", weights_only=True)
        require(shared["schema_version"] == 1, "Unknown ridge checkpoint")
        self.binding = shared["manifest_sha256"]
        self.x_train = shared["x_train"].to(device)
        self.y_train = shared["y_train"].to(device)
        self.source_norm = LayerNormalizer(shared["normalization"]["source"]).to(device)
        self.target_norm = LayerNormalizer(shared["normalization"]["target"]).to(device)

    def predict(self, raw_source, source_layer):
        require(1 <= source_layer <= self.x_train.shape[1], "Ridge source layer must be 1-based")
        factor = torch.load(self.directory / f"source_{source_layer:02d}.pt", map_location=self.device, weights_only=True)
        require(factor["manifest_sha256"] == self.binding and factor["source_layer"] == source_layer,
                "Ridge factor belongs to another fit or source layer")
        normalized = self.source_norm(raw_source.to(self.device))
        prediction = ridge_predict_source(normalized[:, source_layer - 1], self.x_train[:, source_layer - 1],
                                          self.y_train, factor)
        return self.target_norm.inverse(prediction)


def layer_metrics(predicted, actual):
    """Raw-space float64 metrics; retain every prompt; undefined metrics get explicit reasons."""
    require(predicted.shape == actual.shape and predicted.ndim == 3, "Metric shapes differ")
    result = []
    for layer in range(actual.shape[1]):
        p, y = predicted[:, layer].double(), actual[:, layer].double()
        require(bool(torch.isfinite(p).all()) and bool(torch.isfinite(y).all()), "Non-finite metric input")
        sse = (p - y).square().sum()
        sst = (y - y.mean(0)).square().sum()
        pn, yn = p.norm(dim=-1), y.norm(dim=-1)
        invalid = (pn == 0) | (yn == 0)
        zero_norms = int(invalid.sum().item())
        entry = {"layer": layer + 1, "n_prompts": y.shape[0], "mse": float((p - y).square().mean().item()),
                 "r2": None if float(sst) == 0 else float((1 - sse / sst).item()),
                 "cosine": None, "retrieval_r1": None, "undefined_reasons": {}}
        if float(sst) == 0:
            entry["undefined_reasons"]["r2"] = "Zero per-feature-centered target SST"
        if zero_norms:
            reason = f"Zero norm for {zero_norms} prompt(s); no prompts dropped"
            entry["undefined_reasons"].update(cosine=reason, retrieval_r1=reason)
        else:
            p, y = p / pn[:, None], y / yn[:, None]
            entry["cosine"] = float((p * y).sum(-1).mean().item())
            nearest = (p @ y.T).argmax(-1)
            entry["retrieval_r1"] = float((nearest == torch.arange(len(y), device=y.device)).double().mean().item())
        result.append(entry)
    return result
