from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from bayes_spam_filter.data import write_json
from bayes_spam_filter.model import Prediction, SpamFilterModel, predict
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
    per_email_fractions: tuple[float | None, ...] = ()


@dataclass(frozen=True)
class EvaluationReport:
    classifier: ClassificationMetrics
    baseline: ClassificationMetrics
    coverage: VocabularyCoverage


def confusion_matrix(
    actual: Sequence[Label], predicted: Sequence[Label]
) -> ConfusionMatrix:
    """Count prediction outcomes for aligned labels, with spam as positive."""
    # Table 3 reads across each row from the actual label to the prediction.
    cells = Counter(zip(actual, predicted, strict=True))
    return ConfusionMatrix(
        true_positive=cells[Label.SPAM, Label.SPAM],
        false_negative=cells[Label.SPAM, Label.HAM],
        false_positive=cells[Label.HAM, Label.SPAM],
        true_negative=cells[Label.HAM, Label.HAM],
    )


def compute_metrics(confusion: ConfusionMatrix) -> ClassificationMetrics:
    """Compute the report's five metrics and use None for zero denominators."""
    tp, fn = confusion.true_positive, confusion.false_negative
    fp, tn = confusion.false_positive, confusion.true_negative

    def fraction(numerator: int, denominator: int) -> float | None:
        # With no predicted spam, for example, precision has no denominator.
        return numerator / denominator if denominator else None

    return ClassificationMetrics(
        confusion=confusion,
        accuracy=fraction(tp + tn, tp + fn + fp + tn),
        precision=fraction(tp, tp + fp),
        recall=fraction(tp, tp + fn),
        f1=fraction(2 * tp, 2 * tp + fp + fn),
        false_positive_rate=fraction(fp, fp + tn),
    )


def majority_label(training_priors: Mapping[Label, float]) -> Label:
    """Choose the majority training class, with ties going to spam."""
    return (
        Label.SPAM
        if training_priors[Label.SPAM] >= training_priors[Label.HAM]
        else Label.HAM
    )


def summarize_coverage(predictions: Sequence[Prediction]) -> VocabularyCoverage:
    """Average per-email recognized fractions over emails with at least one token."""
    fractions = [
        p.recognized_tokens / p.total_tokens if p.total_tokens else None
        for p in predictions
    ]
    defined = [fraction for fraction in fractions if fraction is not None]
    return VocabularyCoverage(
        emails_with_tokens=len(defined),
        emails_with_no_recognized_tokens=sum(
            p.recognized_tokens == 0 for p in predictions
        ),
        mean_recognized_fraction=sum(defined) / len(defined) if defined else None,
        per_email_fractions=tuple(fractions),
    )


def evaluate(
    model: SpamFilterModel, records: Sequence[LabeledEmail]
) -> EvaluationReport:
    """Compare the frozen classifier and baseline on the same labeled emails."""
    actual = [email.label for email in records]
    predictions = [predict(model, email) for email in records]
    labels = [p.label for p in predictions]
    # The baseline has access to exactly the same training class proportions.
    baseline = [majority_label(model.class_priors)] * len(records)
    return EvaluationReport(
        classifier=compute_metrics(confusion_matrix(actual, labels)),
        baseline=compute_metrics(confusion_matrix(actual, baseline)),
        coverage=summarize_coverage(predictions),
    )


def save_evaluation_report(
    report: EvaluationReport, path: Path, *, coverage_path: Path | None = None
) -> None:
    """Write the shareable summary and optionally the local §10.3 coverage record."""
    summary = asdict(report)
    fractions = summary["coverage"].pop("per_email_fractions")
    summary["evaluated_emails"] = len(fractions)
    write_json(path, summary)
    if coverage_path is not None:
        # Entries follow the accepted CSV rows in order. A null value means
        # the message contained no words, so its fraction has no denominator.
        write_json(coverage_path, fractions)
