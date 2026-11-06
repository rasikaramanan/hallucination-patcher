"""DoLa with one fixed early layer M for every step and every prompt (static DoLa).

Used for the fixed-causal, fixed-lens-rise and fixed-best arms; they differ only in
which --layer is passed. Layer numbering: 1-based decoder blocks, as in the reference tables.
"""
from arms.dola_common import check_alpha, check_layer, final_log_probs, layer_log_probs, pick
from arms.greedy import greedy_choice


class DolaFixed:
    needs_layers = True

    def __init__(self, layer, alpha, use_contrast=True):
        self.layer, self.alpha, self.use_contrast = layer, alpha, use_contrast

    def config(self):
        return {"arm": "dola-fixed", "layer": self.layer, "alpha": self.alpha, "contrast": self.use_contrast}

    def tag(self):
        return f"dola-fixed-L{self.layer}" + ("" if self.use_contrast else "-nocontrast")

    def start_prompt(self, question_id, variant_id):
        pass

    def choose(self, lm, logits, states):
        lp_final = final_log_probs(logits)
        lp_early = layer_log_probs(lm, states, self.layer)
        token, info = pick(lp_final, lp_early, self.alpha, greedy_choice(logits)[0], self.use_contrast)
        info["layer"] = self.layer
        return token, info


def build(config, n_layers):
    return DolaFixed(check_layer(config.layer, n_layers), check_alpha(config.alpha))
