"""Control arm: fixed-layer DoLa with a random early layer per question.

The layer is drawn uniformly from --layer-range (default 2 to final-1, skipping layer 1 as
Hugging Face's DoLa does for tied embeddings) with a generator seeded by (seed, question_id),
so all 6 wordings of a question share one layer and the draw doesn't depend on run order.
"""
import random

from arms.dola_common import check_alpha, parse_range
from arms.dola_fixed import DolaFixed

SEED = 42


class DolaRandom(DolaFixed):
    def __init__(self, layer_range, alpha, seed=SEED):
        super().__init__(layer=None, alpha=alpha)
        self.layer_range, self.seed = layer_range, seed

    def config(self):
        return {"arm": "dola-random", "layer_range": list(self.layer_range), "alpha": self.alpha,
                "seed": self.seed, "draw": "random.Random(f'{seed}:{question_id}').randint(a, b)"}

    def tag(self):
        return f"dola-random-{self.layer_range[0]}-{self.layer_range[1]}"

    def start_prompt(self, question_id, variant_id):
        self.layer = random.Random(f"{self.seed}:{question_id}").randint(*self.layer_range)


def build(config, n_layers):
    layer_range = parse_range(config.layer_range or f"2-{n_layers - 1}", n_layers, "--layer-range")
    return DolaRandom(layer_range, check_alpha(config.alpha))
