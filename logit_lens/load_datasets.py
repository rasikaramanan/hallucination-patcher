"""Select reproducible questions from TruthfulQA's generation validation split."""

from dataclasses import dataclass
from typing import Any
import os
import random

# Edit these defaults here, or override them in TruthfulQADatasetLoader(...).
DATASET_ID = "truthfulqa/truthful_qa"
SAMPLE_SEED = 42
N_QUESTIONS = 10
USE_COLAB_HF_SECRET = False
HF_TOKEN = os.environ.get("HF_TOKEN")


def _resolve_token(explicit_token: str | None, use_colab_hf_secret: bool):
    if explicit_token is not None:
        return explicit_token
    if use_colab_hf_secret:
        try:
            from google.colab import userdata
        except ImportError as exc:
            raise RuntimeError("Colab Secrets are unavailable; set USE_COLAB_HF_SECRET=False on Runpod") from exc
        return userdata.get("HF_TOKEN")
    return HF_TOKEN if HF_TOKEN is not None else os.environ.get("HF_TOKEN")


@dataclass
class DatasetSelection:
    dataset: Any
    dataset_id: str
    revision: str
    seed: int
    indices: list[int]
    questions: list[tuple[int, dict]]


class TruthfulQADatasetLoader:
    def __init__(
        self,
        dataset_id: str = DATASET_ID,
        config: str = "generation",
        split: str = "validation",
        n_questions: int = N_QUESTIONS,
        seed: int = SAMPLE_SEED,
        token: str | None = None,
        use_colab_hf_secret: bool = USE_COLAB_HF_SECRET,
        revision: str | None = None,
    ):
        if n_questions < 1:
            raise ValueError("n_questions must be positive")
        if n_questions != 10:
            print("Note: this smoke test was designed for 10 questions; the sample size has been changed.")
        self.dataset_id = dataset_id
        self.config = config
        self.split = split
        self.n_questions = n_questions
        self.seed = seed
        self.token = _resolve_token(token, use_colab_hf_secret)
        self.revision = revision

    def load(self) -> DatasetSelection:
        from datasets import load_dataset
        from huggingface_hub import HfApi

        revision = self.revision or HfApi().dataset_info(
            self.dataset_id, token=self.token
        ).sha
        dataset = load_dataset(
            self.dataset_id,
            self.config,
            split=self.split,
            revision=revision,
            token=self.token,
        )
        if len(dataset) < self.n_questions:
            raise ValueError(
                f"{self.dataset_id} has {len(dataset)} rows; requested {self.n_questions}"
            )
        indices = random.Random(self.seed).sample(range(len(dataset)), self.n_questions)
        questions = [(index, dataset[index]) for index in indices]
        return DatasetSelection(dataset, self.dataset_id, revision, self.seed, indices, questions)
