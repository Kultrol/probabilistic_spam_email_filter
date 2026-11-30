from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import fsum, isclose, isfinite, log
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.special import expit, logit

from bayes_spam_filter.data import write_json
from bayes_spam_filter.preprocessing import (
    BodyFormat,
    count_known_tokens,
    preprocess_email,
)
from bayes_spam_filter.records import Email, Label, LabeledEmail


@dataclass(frozen=True)
class TrainingCounts:
    emails_by_class: dict[Label, int]
    tokens_by_class: dict[Label, Counter[str]]


class SpamFilterModel(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    format_version: Literal[1] = 1
    class_priors: dict[Label, float]
    token_weights: dict[str, float]
    bias: float
    alpha: float = Field(gt=0)
    threshold: float = Field(gt=0, lt=1)
    body_format: BodyFormat

    @model_validator(mode="after")
    def check_distributions(self) -> Self:
        if set(self.class_priors) != set(Label) or not all(
            0 < p < 1 for p in self.class_priors.values()
        ):
            raise ValueError("A model needs a positive prior for each class.")
        if not isclose(sum(self.class_priors.values()), 1.0) or not self.token_weights:
            raise ValueError(
                "A model needs normalized priors and a nonempty vocabulary."
            )
        return self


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
    email_counts = Counter()
    token_counts = {label: Counter() for label in Label}
    for email in records:
        # Each message casts one vote for its class prior. Every occurrence
        # of a word contributes to the separate token counts (report §5).
        email_counts[email.label] += 1
        token_counts[email.label].update(
            preprocess_email(email, body_format=body_format)
        )
    return TrainingCounts(dict(email_counts), token_counts)


def build_vocabulary(counts: TrainingCounts) -> tuple[str, ...]:
    """Return the sorted union of the two classes' training tokens."""
    vocabulary = set().union(*counts.tokens_by_class.values())
    if not vocabulary:
        raise ValueError("Training produced an empty vocabulary.")
    return tuple(sorted(vocabulary))


def estimate_class_priors(counts: TrainingCounts) -> dict[Label, float]:
    """Estimate class priors from the number of training emails in each class."""
    total = sum(counts.emails_by_class.values())
    if any(counts.emails_by_class.get(label, 0) <= 0 for label in Label):
        raise ValueError("Training needs both spam and ham emails.")
    return {label: counts.emails_by_class[label] / total for label in Label}


def estimate_token_probabilities(
    counts: TrainingCounts, vocabulary: Sequence[str], *, alpha: float = 1.0
) -> dict[Label, dict[str, float]]:
    """Estimate each class's token probabilities using additive smoothing."""
    if not isfinite(alpha) or alpha <= 0 or not vocabulary:
        raise ValueError(
            "Smoothing needs positive finite alpha and a nonempty vocabulary."
        )
    probabilities = {}
    for label in Label:
        words = counts.tokens_by_class[label]
        # Eq. (6.1) gives every training word alpha extra occurrences in each
        # class. A word seen only in ham can then still occur in spam.
        denominator = words.total() + alpha * len(vocabulary)
        probabilities[label] = {
            word: (words[word] + alpha) / denominator for word in vocabulary
        }
    return probabilities


def compute_log_odds_weights(
    token_probabilities: Mapping[Label, Mapping[str, float]],
) -> dict[str, float]:
    """Compute the log ratio of spam and ham probabilities for each word."""
    spam = token_probabilities[Label.SPAM]
    ham = token_probabilities[Label.HAM]
    return {word: log(spam[word]) - log(ham[word]) for word in spam}


def fit(
    training_records: Iterable[LabeledEmail],
    *,
    alpha: float = 1.0,
    threshold: float = 0.5,
    body_format: BodyFormat = "auto",
) -> SpamFilterModel:
    """Fit the priors and token weights using only the training partition."""
    counts = tally_training_counts(training_records, body_format=body_format)
    priors = estimate_class_priors(counts)
    vocabulary = build_vocabulary(counts)
    probabilities = estimate_token_probabilities(counts, vocabulary, alpha=alpha)
    return SpamFilterModel(
        class_priors=priors,
        token_weights=compute_log_odds_weights(probabilities),
        bias=float(logit(priors[Label.SPAM])),
        alpha=alpha,
        threshold=threshold,
        body_format=body_format,
    )


def score_log_odds(model: SpamFilterModel, token_counts: Mapping[str, int]) -> float:
    """Add recognized token weights to the prior log-odds, counting repeats."""
    # In §7, a word that occurs twice adds its weight twice. An email with
    # no recognized words keeps the starting score (the prior log-odds).
    return model.bias + fsum(
        count * model.token_weights[word]
        for word, count in token_counts.items()
        if word in model.token_weights
    )


def probability_from_log_odds(log_odds: float) -> float:
    """Convert log-odds to a spam probability using a stable sigmoid."""
    return float(expit(log_odds))


def classify_log_odds(log_odds: float, *, threshold: float = 0.5) -> Label:
    """Apply the probability threshold in log-odds space, with ties going to spam."""
    if not 0 < threshold < 1:
        raise ValueError("The probability threshold must be between zero and one.")
    return Label.SPAM if log_odds >= logit(threshold) else Label.HAM


def predict(model: SpamFilterModel, email: Email) -> Prediction:
    """Preprocess and score one email using the fitted model's settings."""
    tokens = preprocess_email(email, body_format=model.body_format)
    counts = count_known_tokens(tokens, model.token_weights.keys())
    score = score_log_odds(model, counts)
    return Prediction(
        label=classify_log_odds(score, threshold=model.threshold),
        spam_probability=probability_from_log_odds(score),
        log_odds=score,
        recognized_tokens=counts.total(),
        total_tokens=len(tokens),
    )


def save_model(model: SpamFilterModel, path: Path) -> None:
    """Write the fitted model and its settings as versioned JSON."""
    write_json(path, model.model_dump(mode="json"))


def load_model(path: Path) -> SpamFilterModel:
    """Read and validate a saved model."""
    return SpamFilterModel.model_validate_json(path.read_bytes())
