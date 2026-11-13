"""DoLa as in the paper: at each step, contrast against the bucket layer whose distribution
diverges most (Jensen-Shannon) from the final layer. Ties go to the lowest layer.

The chosen layer and its divergence are logged per step, so the distribution of
DoLa's choices can be compared with the causal and lens-rise layers.
"""
from arms.dola_common import check_alpha, final_log_probs, jsd, layer_log_probs, parse_range, pick
from arms.greedy import greedy_choice


class DolaDynamic:
    needs_layers = True

    def __init__(self, bucket, alpha):
        self.bucket, self.alpha = bucket, alpha

    def config(self):
        return {"arm": "dola-dynamic", "bucket": list(self.bucket), "alpha": self.alpha,
                "selection": "argmax JSD(final || layer) over bucket, per step; ties -> lowest layer"}

    def tag(self):
        return f"dola-dynamic-{self.bucket[0]}-{self.bucket[1]}"

    def start_prompt(self, question_id, variant_id):
        pass

    def choose(self, lm, logits, states):
        lp_final = final_log_probs(logits)
        best_layer, best_jsd, best_lp = None, None, None
        for layer in range(self.bucket[0], self.bucket[1] + 1):
            lp = layer_log_probs(lm, states, layer)
            d = jsd(lp_final, lp)
            if best_jsd is None or d > best_jsd:
                best_layer, best_jsd, best_lp = layer, d, lp
        token, info = pick(lp_final, best_lp, self.alpha, greedy_choice(logits)[0])
        info.update(layer=best_layer, jsd=best_jsd)
        return token, info


def build(config, n_layers):
    if config.bucket is None:
        raise SystemExit("ERROR: dola-dynamic needs --bucket a-b, e.g. --bucket 13-18")
    return DolaDynamic(parse_range(config.bucket, n_layers, "--bucket"), check_alpha(config.alpha))
