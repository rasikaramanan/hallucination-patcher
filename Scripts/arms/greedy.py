"""Greedy arm: the final layer's top token, computed the same way as the reference run.

The reference CUDA run took argmax over a native-BF16 log-softmax of the final logits,
so this arm does exactly that (it is what answers.csv was produced with). The DoLa arms
call greedy_choice() too, to log at each step whether DoLa picked something else.
"""
import torch


def greedy_choice(logits):
    """(token, logprob) by the reference rule: argmax of native-BF16 log-softmax, first index on ties."""
    lp = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    token = int(torch.argmax(lp[0, -1]).item())
    return token, float(lp[0, -1, token].item())


class Greedy:
    needs_layers = False

    def config(self):
        return {"arm": "greedy", "rule": "argmax of native-BF16 log-softmax of final logits"}

    def tag(self):
        return "greedy"

    def start_prompt(self, question_id, variant_id):
        pass

    def choose(self, lm, logits, states):
        token, logprob = greedy_choice(logits)
        return token, {"logprob": logprob}


def build(config, n_layers):
    return Greedy()
