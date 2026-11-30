from pathlib import Path

from bayes_spam_filter.evaluation import EvaluationReport


def run_historical_experiment(
    dataset_path: Path,
    output_directory: Path,
    *,
    seed: int = 42,
    test_fraction: float = 0.2,
) -> EvaluationReport:
    """Deduplicate and split Enron-Spam, fit on training, and save held-out results."""
    raise NotImplementedError


def run_contemporary_experiment(
    dataset_path: Path, model_path: Path, output_directory: Path
) -> EvaluationReport:
    """Score a sanitized contemporary corpus with the saved historical model."""
    raise NotImplementedError
