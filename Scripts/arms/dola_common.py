"""DoLa math shared by the DoLa arms (Chuang et al., DoLa).

At one decoding step, with q_N the final-layer distribution and q_M an early layer's:
  plausible set  V = {x : q_N(x) >= alpha * max_w q_N(w)}      (adaptive plausibility constraint)
  score(x)       = log q_N(x) - log q_M(x)  for x in V, -inf otherwise
  token          = argmax score                                 (greedy over the contrast)
Early layers are read out through the final norm and the tied output head (load_model.readout),
the same logit lens as the reference study. Log-softmax is computed in float32.
"""
import math

import torch

from load_model import readout


def final_log_probs(logits):
    """Final-layer log-probabilities [V] (float32) from model logits [1, 1, V]."""
    return torch.log_softmax(logits[0, -1].float(), dim=-1)


def layer_log_probs(lm, states, layer):
    """Logit-lens log-probabilities [V] (float32) for 1-based decoder layer `layer`."""
    return torch.log_softmax(readout(lm, states[layer - 1])[0, -1].float(), dim=-1)


def pick(lp_final, lp_early, alpha, greedy_token, use_contrast=True):
    """DoLa token choice. use_contrast=False keeps the mask but scores by lp_final only (a check).
    `changed` records whether DoLa picked something other than the greedy rule at this step."""
    keep = lp_final >= lp_final.max() + math.log(alpha)
    score = (lp_final - lp_early) if use_contrast else lp_final
    token = int(score.masked_fill(~keep, float("-inf")).argmax().item())
    return token, {"n_plausible": int(keep.sum().item()), "changed": token != greedy_token}


def jsd(lp_p, lp_q):
    """Jensen-Shannon divergence between two distributions given as float32 log-probabilities."""
    log_m = torch.logaddexp(lp_p, lp_q) - math.log(2.0)
    kl_pm = (lp_p.exp() * (lp_p - log_m)).sum()
    kl_qm = (lp_q.exp() * (lp_q - log_m)).sum()
    return float((0.5 * (kl_pm + kl_qm)).item())


def parse_range(text, n_layers, what):
    """'a-b' -> (a, b) with 1 <= a <= b < n_layers (the final layer is never an early layer)."""
    try:
        low, high = (int(x) for x in text.split("-"))
    except ValueError:
        raise SystemExit(f"ERROR: {what} must look like 13-18, got {text!r}")
    if not 1 <= low <= high < n_layers:
        raise SystemExit(f"ERROR: {what} {text} must satisfy 1 <= a <= b < {n_layers}")
    return low, high


def check_layer(layer, n_layers):
    if layer is None or not 1 <= layer < n_layers:
        raise SystemExit(f"ERROR: --layer must be an early layer, 1 <= layer < {n_layers}; got {layer}")
    return layer


def check_alpha(alpha):
    if not 0 < alpha <= 1:
        raise SystemExit(f"ERROR: --alpha must be in (0, 1], got {alpha}")
    return alpha
