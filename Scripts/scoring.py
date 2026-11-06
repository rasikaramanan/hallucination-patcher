"""Exact-match scoring, reimplemented so labels are identical to the reference runs.

Rules (same as the reference answers.csv):
- normalize: lowercase; "_" -> space; delete (not replace) ASCII punctuation and ‘ ’ ´ `;
  remove the words a/an/the; collapse whitespace.
- strict_exact_match: normalize(answer) equals one normalized form of the canonical value,
  its aliases, or TriviaQA's normalized_aliases. Whole-string equality, not containment.
- clean_exact_match: same, after stripping a leading "answer:" / "the answer is".
- alias_contains / matched_aliases: containment, a review aid only, never accuracy.

Standard library only.
"""
import re
import string

_DELETE = set(string.punctuation + "‘’´`")
_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PREAMBLE = re.compile(r"^\s*(?:answer|the answer is)\s*[:：]?\s*", flags=re.I)


def normalize(text):
    text = text.lower().replace("_", " ")
    text = "".join(c for c in text if c not in _DELETE)
    return " ".join(_ARTICLES.sub(" ", text).split())


def accepted_forms(answer):
    forms = {normalize(s) for s in [answer["value"], *answer["aliases"], *answer["normalized_aliases"]]}
    forms.discard("")
    return forms


def score_answer(text, answer):
    forms = accepted_forms(answer)
    normalized = normalize(text)
    hits = sorted(a for a in forms if f" {a} " in f" {normalized} ")
    return {"strict_exact_match": normalized in forms,
            "clean_exact_match": normalize(_PREAMBLE.sub("", text)) in forms,
            "alias_contains": bool(hits), "matched_aliases": hits}
