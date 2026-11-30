from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from bayes_spam_filter.preprocessing import BodyFormat
from bayes_spam_filter.records import Email, Label, LabeledEmail


@dataclass(frozen=True)
class TrainingCounts:
    emails_by_class: dict[Label, int]
    tokens_by_class: dict[Label, Counter[str]]


class SpamFilterModel(BaseModel):
    format_version: Literal[1] = 1
    class_priors: dict[Label, float]
    token_weights: dict[str, float]
    bias: float
    alpha: float
    threshold: float
    body_format: BodyFormat


@dataclass(frozen=True)
class Prediction:
    label: Label
    spam_probability: float
    log_odds: float
    recognized_tokens: int
    total_tokens: int


def tally_training_counts(
    records: Iterable[LabeledEmail], *, body_format: BodyFormat = "auto"
) -> TrainingCounts:
    """Count training emails and pool repeated token occurrences by class."""
    raise NotImplementedError


def build_vocabulary(counts: TrainingCounts) -> tuple[str, ...]:
    """Return the sorted union of the two classes' training tokens."""
    raise NotImplementedError


def estimate_class_priors(counts: TrainingCounts) -> dict[Label, float]:
    """Estimate class priors from the number of training emails in each class."""
    raise NotImplementedError


def estimate_token_probabilities(
    counts: TrainingCounts, vocabulary: Sequence[str], *, alpha: float = 1.0
) -> dict[Label, dict[str, float]]:
    """Estimate each class's token probabilities using additive smoothing."""
    raise NotImplementedError


def compute_log_odds_weights(
    token_probabilities: Mapping[Label, Mapping[str, float]],
) -> dict[str, float]:
    """Compute the log ratio of spam and ham probabilities for each word."""
    raise NotImplementedError


def fit(
    training_records: Iterable[LabeledEmail],
    *,
    alpha: float = 1.0,
    threshold: float = 0.5,
    body_format: BodyFormat = "auto",
) -> SpamFilterModel:
    """Fit the priors and token weights using only the training partition."""
    raise NotImplementedError


def score_log_odds(model: SpamFilterModel, token_counts: Mapping[str, int]) -> float:
    """Add recognized token weights to the prior log-odds, counting repeats."""
    raise NotImplementedError


def probability_from_log_odds(log_odds: float) -> float:
    """Convert log-odds to a spam probability using a stable sigmoid."""
    raise NotImplementedError


def classify_log_odds(log_odds: float, *, threshold: float = 0.5) -> Label:
    """Apply the probability threshold in log-odds space, with ties going to spam."""
    raise NotImplementedError


def predict(model: SpamFilterModel, email: Email) -> Prediction:
    """Preprocess and score one email using the fitted model's settings."""
    raise NotImplementedError


def save_model(model: SpamFilterModel, path: Path) -> None:
    """Write the fitted model and its settings as versioned JSON."""
    raise NotImplementedError


def load_model(path: Path) -> SpamFilterModel:
    """Read and validate a saved model."""
    raise NotImplementedError
