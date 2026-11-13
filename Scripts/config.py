"""Every command-line setting for the pipeline, defined once.

Each script asks for the argument sections it needs and gets back one Config object:

    from config import parse_config
    config = parse_config(["model", "run", "dola"], description=__doc__)
    config.layer, config.alpha, config.numerical, ...

Defaults live only in the Config dataclass; argparse leaves unset options as None so the
dataclass default applies. Pinned protocol values (template hash, layer count, stop IDs)
are not settings and stay in load_model.py. Standard library only, so split.py can run anywhere.
"""
import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "mistralai/Ministral-3-3B-Instruct-2512-BF16"
REVISION = "b6d637bef2393152b3da2b2fde72eecdee30557e"
ARM_NAMES = ["greedy", "dola-fixed", "dola-dynamic", "dola-random"]
SETS = ["tuning", "test", "mixed", "mixed_unpatched", "always_correct", "always_wrong",
        "always_wrong_sample_300", "all"]


@dataclass
class Config:
    # paths
    data: Path = ROOT / "data"
    numerical: Path = ROOT / "Numerical"
    runs: Path = ROOT / "Runs"
    # model
    model: str = MODEL_ID
    revision: str = REVISION
    device: str = "cuda"
    local_files_only: bool = False
    allow_version_mismatch: bool = False
    # run
    arm: str = None
    question_set: str = None
    question_ids: str = None
    out: Path = None
    limit: int = None
    check: bool = False
    # DoLa
    layer: int = None
    bucket: str = None
    layer_range: str = None
    alpha: float = 0.1
    # load_model.py smoke test
    question: str = "Which element is mixed with gold to make red gold?"
    # evaluate.py
    stage: str = None
    draws: int = 2000

    @property
    def settings_file(self):
        return self.numerical / "experiment_settings.json"

    @property
    def split_file(self):
        return self.numerical / "split.json"

    @property
    def reference_answers(self):
        return self.numerical / "answers.csv"

    @property
    def strict_versions(self):
        return not self.allow_version_mismatch

    def to_dict(self):
        return {k: str(v) if isinstance(v, Path) else v for k, v in asdict(self).items()}

    def check_run(self):
        """Argument combinations generate.py accepts."""
        if (self.question_set is None) == (self.question_ids is None):
            raise SystemExit("ERROR: give exactly one of --set or --question-ids.")
        if not self.check and self.arm is None:
            raise SystemExit("ERROR: give --arm (or --check).")
        if self.question_ids is not None and self.out is None and not self.check:
            raise SystemExit("ERROR: --question-ids needs an explicit --out.")
        return self


D = Config()  # defaults, for help text

ARGUMENTS = {
    "paths": [
        (["--data"], dict(type=Path, help=f"Frozen dataset folder (default {D.data}).")),
        (["--numerical"], dict(type=Path, help=f"Reference tables and split.json (default {D.numerical}).")),
        (["--runs"], dict(type=Path, help=f"Where run outputs go (default {D.runs}).")),
    ],
    "model": [
        (["--model"], dict(help=f"Hub ID or local snapshot directory (default {D.model}).")),
        (["--revision"], dict(help="Pinned commit (default: the reference revision).")),
        (["--device"], dict(help=f"Torch device (default {D.device}).")),
        (["--local-files-only"], dict(action="store_true", default=None, help="Never contact the Hub.")),
        (["--allow-version-mismatch"], dict(action="store_true", default=None,
                                            help="Warn instead of stopping when packages differ from the pins.")),
    ],
    "run": [
        (["--arm"], dict(choices=ARM_NAMES, help="Decoding arm.")),
        (["--set"], dict(dest="question_set", choices=SETS, help="Question set from split.json (6 wordings each).")),
        (["--question-ids"], dict(help="Comma-separated IDs instead of --set (needs --out).")),
        (["--out"], dict(type=Path, help="Output folder (default <runs>/<arm tag>/<set>).")),
        (["--limit"], dict(type=int, help="Only the first N prompts (smoke runs; resumable later).")),
        (["--check"], dict(action="store_true", default=None,
                           help="Run the sanity checks on the first --limit prompts (default 12) and exit.")),
    ],
    "dola": [
        (["--layer"], dict(type=int, help="dola-fixed: the early layer M (1-based).")),
        (["--bucket"], dict(help="dola-dynamic: candidate layers a-b, e.g. 13-18.")),
        (["--layer-range"], dict(help="dola-random: layers to draw from (default 2 to final-1).")),
        (["--alpha"], dict(type=float, help=f"DoLa plausibility threshold (default {D.alpha}).")),
    ],
    "smoke": [
        (["--question"], dict(help="Question used by the load_model.py smoke test.")),
    ],
    "lens": [
        (["--set"], dict(dest="question_set", choices=["tuning", "test"],
                         help="Which half's pairs to measure (layer choice uses tuning only).")),
        (["--out"], dict(type=Path, help="Output folder (default <runs>/lens_rise/<set>).")),
        (["--limit"], dict(type=int, help="Only the first N pairs (smoke runs).")),
    ],
    "patch": [
        (["--out"], dict(type=Path, help="Output folder (default <runs>/patching/all).")),
        (["--limit"], dict(type=int, help="Only the first N pairs in pair_id order (pilot; use its own --out).")),
    ],
    "analysis": [
        (["--draws"], dict(type=int, help=f"Bootstrap draws (default {D.draws}).")),
    ],
    "evaluate": [
        (["--stage"], dict(choices=["select", "compare"], help="select: layers from tuning runs; compare: final runs.")),
        (["--set"], dict(dest="question_set", choices=SETS, help="compare: which set to evaluate (default test).")),
        (["--draws"], dict(type=int, help=f"Bootstrap draws (default {D.draws}).")),
    ],
}


def build_parser(sections, description=None):
    lines = (description or "").strip().splitlines()
    parser = argparse.ArgumentParser(description=lines[0] if lines else None,
                                     epilog="\n".join(lines[1:]) or None,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in sections:
        group = parser.add_argument_group(name)
        for flags, kwargs in ARGUMENTS[name]:
            group.add_argument(*flags, **kwargs)
    return parser


def parse_config(sections, description=None, argv=None):
    """Parse only the requested sections; anything not given keeps its Config default."""
    args = build_parser(sections, description).parse_args(argv)
    return Config(**{k: v for k, v in vars(args).items() if v is not None})
