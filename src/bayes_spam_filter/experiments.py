from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

from bayes_spam_filter.data import (
    deduplicate_emails,
    read_corpus,
    save_split,
    stratified_split,
    write_json,
)
from bayes_spam_filter.evaluation import (
    EvaluationReport,
    evaluate,
    save_evaluation_report,
)
from bayes_spam_filter.model import fit, load_model, save_model


def _checksum(path: Path) -> str:
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


@contextmanager
def _run_directory(destination: Path) -> Iterator[Path]:
    """Make the split, model, and report visible together after a successful run."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        staged = Path(temporary) / "run"
        staged.mkdir()
        yield staged
        staged.rename(destination)


def run_historical_experiment(
    dataset_path: Path,
    output_directory: Path,
    *,
    seed: int = 42,
    test_fraction: float = 0.2,
    expected_sha256: str | None = None,
) -> EvaluationReport:
    """Run Experiment A (§10.2) and publish its artifacts in a fresh directory."""
    checksum = _checksum(dataset_path)
    if expected_sha256 is not None and checksum != expected_sha256:
        raise ValueError(
            "The dataset checksum differs from the documented Enron dataset."
        )

    # §9.1. Remove unresolved labels and repeated messages before drawing the
    # holdout. Otherwise, a copy of a training email might appear on the test.
    corpus = read_corpus(dataset_path, exclude_unknown_labels=True)
    cleaned = deduplicate_emails(corpus.records)
    split = stratified_split(
        corpus.records,
        eligible_indices=cleaned.kept_indices,
        test_fraction=test_fraction,
        seed=seed,
    )
    training = [corpus.records[i] for i in split.train_indices]
    test = [corpus.records[i] for i in split.test_indices]

    # §9.2. Only the training emails determine the vocabulary, class priors
    # and word weights. Fix smoothing and the decision threshold before testing.
    model = fit(training, alpha=1.0, threshold=0.5, body_format="auto")

    # §§9.3 and 10.1. Predict each test label once. Compare both methods with
    # the same known answers, treating spam as the positive class.
    report = evaluate(model, test)
    with _run_directory(output_directory) as directory:
        save_split(split, directory / "split.json", dataset_sha256=checksum)
        save_model(model, directory / "model.json")
        save_evaluation_report(report, directory / "evaluation.json")
        write_json(
            directory / "preparation.json",
            {
                "dataset": dataset_path.name,
                "dataset_sha256": checksum,
                "raw_rows": corpus.raw_rows,
                "empty_subject_and_body": corpus.empty_text_rows,
                "invalid_label_rows": corpus.invalid_label_rows,
                "duplicate_rows_removed": cleaned.duplicate_rows_removed,
                "conflicting_rows_removed": cleaned.conflicting_rows_removed,
                "split_index_basis": "Zero-based record positions after excluding invalid labels, before deduplication",
                "train_class_counts": Counter(e.label for e in training),
                "test_class_counts": Counter(e.label for e in test),
                "vocabulary_size": len(model.token_weights),
            },
        )
    return report


def run_contemporary_experiment(
    dataset_path: Path,
    model_path: Path,
    output_directory: Path,
    *,
    sampling_rule: str | None = None,
    date_range: str | None = None,
) -> EvaluationReport:
    """Run Experiment B (§10.3) on sanitized emails labeled before scoring."""
    # Load the historical model so both experiments use identical word weights,
    # preprocessing and threshold. The contemporary labels are for evaluation.
    model = load_model(model_path)
    corpus = read_corpus(dataset_path, exclude_unknown_labels=True)
    if not corpus.records:
        raise ValueError("Contemporary evaluation needs at least one labeled email.")
    report = evaluate(model, corpus.records)
    with _run_directory(output_directory) as directory:
        save_evaluation_report(
            report,
            directory / "evaluation.json",
            coverage_path=directory / "coverage.json",
        )
        write_json(
            directory / "sample.json",
            {
                "dataset_sha256": _checksum(dataset_path),
                "model_sha256": _checksum(model_path),
                "sampling_rule": sampling_rule,
                "date_range": date_range,
                "raw_rows": corpus.raw_rows,
                "invalid_label_rows": corpus.invalid_label_rows,
                "class_counts": Counter(e.label for e in corpus.records),
            },
        )
    return report
