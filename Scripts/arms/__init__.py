"""Decoding arms. Each arm lives in its own file and exposes build(config, n_layers),
where config is the Config object from config.py (it reads config.layer, .bucket, .layer_range, .alpha).

Every arm object has:
  needs_layers               capture all decoder-layer residuals at each step?
  config() -> dict           settings recorded in the run manifest
  tag() -> str               short name used for the output folder
  start_prompt(qid, variant) called once before each prompt
  choose(lm, logits, states) -> (token_id, step_info)
"""
from arms import dola_dynamic, dola_fixed, dola_random, greedy

ARMS = {
    "greedy": greedy.build,
    "dola-fixed": dola_fixed.build,
    "dola-dynamic": dola_dynamic.build,
    "dola-random": dola_random.build,
}
