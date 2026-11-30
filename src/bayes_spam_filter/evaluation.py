from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from bayes_spam_filter.model import Prediction, SpamFilterModel
from bayes_spam_filter.records import Label, LabeledEmail


@dataclass(frozen=True)
class ConfusionMatrix:
    true_positive: int
    false_negative: int
    false_positive: int
    true_negative: int


@dataclass(frozen=True)
class ClassificationMetrics:
    confusion: ConfusionMatrix
    accuracy: float | None
    precision: float | None
    recall: float | None
    f1: float | None
    false_positive_rate: float | None


@dataclass(frozen=True)
class VocabularyCoverage:
    emails_with_tokens: int
    emails_with_no_recognized_tokens: int
    mean_recognized_fraction: float | None


@dataclass(frozen=True)
class EvaluationReport:
    classifier: ClassificationMetrics
    baseline: ClassificationMetrics
    coverage: VocabularyCoverage


def confusion_matrix(
    actual: Sequence[Label], predicted: Sequence[Label]
) -> ConfusionMatrix:
    """Count prediction outcomes for aligned labels, with spam as positive."""
    raise NotImplementedError


def compute_metrics(confusion: ConfusionMatrix) -> ClassificationMetrics:
    """Compute the report's five metrics and use None for zero denominators."""
    raise NotImplementedError


def majority_label(training_priors: Mapping[Label, float]) -> Label:
    """Choose the majority training class, with ties going to spam."""
    raise NotImplementedError


def summarize_coverage(predictions: Sequence[Prediction]) -> VocabularyCoverage:
    """Average per-email recognized fractions over emails with at least one token."""
    raise NotImplementedError


def evaluate(
    model: SpamFilterModel, records: Sequence[LabeledEmail]
) -> EvaluationReport:
    """Compare the frozen classifier and baseline on the same labeled emails."""
    raise NotImplementedError


def save_evaluation_report(report: EvaluationReport, path: Path) -> None:
    """Write aggregate metrics and vocabulary coverage as JSON."""
    raise NotImplementedError
