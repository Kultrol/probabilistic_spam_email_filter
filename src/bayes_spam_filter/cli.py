from collections import Counter
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from bayes_spam_filter.data import load_labeled_csv
from bayes_spam_filter.evaluation import EvaluationReport
from bayes_spam_filter.experiments import (
    run_contemporary_experiment,
    run_historical_experiment,
)
from bayes_spam_filter.model import Prediction, fit, load_model, predict, save_model
from bayes_spam_filter.preprocessing import tokenize
from bayes_spam_filter.records import Email, Label

app = typer.Typer(
    help="Train, score, and evaluate a multinomial spam filter.",
    pretty_exceptions_show_locals=False,
)


@app.command()
def inspect_data(
    csv_path: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, readable=True)
    ],
) -> None:
    """Validate a labeled CSV and report its class counts."""
    try:
        records = load_labeled_csv(csv_path)
    except (OSError, ValueError) as exc:
        Console(stderr=True).print(f"Could not read the CSV: {exc}", markup=False)
        raise typer.Exit(1) from exc

    class_counts = Counter(email.label for email in records)
    empty_count = sum(
        not (email.subject.strip() or email.body.strip()) for email in records
    )

    table = Table(title="Dataset summary")
    table.add_column("Measure")
    table.add_column("Count", justify="right")
    table.add_row("Emails", str(len(records)))
    table.add_row("Spam", str(class_counts[Label.SPAM]))
    table.add_row("Ham", str(class_counts[Label.HAM]))
    table.add_row("Empty subject and body", str(empty_count))
    Console().print(table)


@app.command()
def tokens(
    subject: Annotated[str, typer.Option(help="Email subject.")] = "",
    body: Annotated[str, typer.Option(help="Email body.")] = "",
    html: Annotated[bool, typer.Option(help="Extract text from an HTML body.")] = False,
) -> None:
    """Print the normalized tokens of one email in order."""
    words = tokenize(Email(subject=subject, body=body), body_is_html=html)
    Console().print(" ".join(words) or "(no tokens)", markup=False, highlight=False)


class Dataset(StrEnum):
    EXAMPLE = "example"
    ENRON = "enron"


def _run_path(parent: Path, name: str) -> Path:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    return parent / f"{name}-{timestamp}"


def _show_prediction(result: Prediction) -> None:
    console = Console()
    console.print(
        f"Recognized tokens: {result.recognized_tokens} of {result.total_tokens}"
    )
    console.print(f"Log-odds: {result.log_odds:.6f}")
    console.print(f"Estimated spam probability: {result.spam_probability:.8f}")
    console.print(f"Predicted label: {result.label.value}")


def _show_evaluation(report: EvaluationReport) -> None:
    table = Table(title="Evaluation with spam as the positive class")
    table.add_column("Measure")
    table.add_column("Classifier", justify="right")
    table.add_column("Majority baseline", justify="right")
    evaluated = str(len(report.coverage.per_email_fractions))
    table.add_row("Evaluated emails", evaluated, evaluated)
    for measure in (
        "true_positive",
        "false_negative",
        "false_positive",
        "true_negative",
    ):
        table.add_row(
            measure.replace("_", " ").title(),
            *(
                str(getattr(result.confusion, measure))
                for result in (report.classifier, report.baseline)
            ),
        )
    for measure in ("accuracy", "precision", "recall", "f1", "false_positive_rate"):
        rates = [
            getattr(result, measure) for result in (report.classifier, report.baseline)
        ]
        table.add_row(
            measure.replace("_", " ").title(),
            *("undefined" if rate is None else f"{rate:.2%}" for rate in rates),
        )
    console = Console()
    console.print(table)
    coverage = report.coverage.mean_recognized_fraction
    console.print(
        "Mean vocabulary coverage:",
        "undefined" if coverage is None else f"{coverage:.2%}",
    )


@app.command("run")
def run_pipeline(
    dataset: Annotated[
        Dataset,
        typer.Option(help="Use the report example or Enron historical holdout."),
    ] = Dataset.EXAMPLE,
    data_path: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            dir_okay=False,
            readable=True,
            help="Local labeled CSV or single-CSV ZIP.",
        ),
    ] = None,
    output_dir: Annotated[
        Path, typer.Option(help="Parent folder for a new run.")
    ] = Path("artifacts"),
    seed: Annotated[int, typer.Option(help="Random seed for the Enron split.")] = 42,
) -> None:
    """Run the worked calculation (§8) or the historical experiment (§§9–10)."""
    data_dir = Path("data")
    if not data_dir.is_dir():
        data_dir = Path(__file__).resolve().parents[2] / "data"
    directory = _run_path(output_dir, dataset.value)
    console = Console()
    if dataset == Dataset.EXAMPLE:
        # §8 uses all five labeled examples to learn four words. The sixth
        # message is the independent calculation that the reader can do by hand.
        path = data_path or data_dir / "example.csv"
        if data_path is None and not path.is_file():
            path = Path(__file__).with_name("example.csv")
        training = load_labeled_csv(path)
        model = fit(training, body_format="text")
        email = Email(subject="FREE offer?", body="Free meeting today.")
        result = predict(model, email)
        save_model(model, directory / "model.json")
        console.print("Training emails:", len(training))
        console.print("Training vocabulary size:", len(model.token_weights))
        console.print("Training spam prior:", f"{model.class_priors[Label.SPAM]:.4f}")
        words = tokenize(email)
        console.print("Query tokens:", " ".join(words))
        # Eq. (8.2). Show each term added to the starting score. The two
        # appearances of "free" contribute twice its learned weight.
        console.print("Starting log-odds:", f"{model.bias:.6f}")
        table = Table("Word", "Occurrences", "Weight", "Added log-odds")
        for word, count in sorted(Counter(words).items()):
            weight = model.token_weights.get(word)
            if weight is None:
                table.add_row(word, str(count), "unseen", "0")
            else:
                table.add_row(
                    word, str(count), f"{weight:.5f}", f"{count * weight:.5f}"
                )
        console.print(table)
        _show_prediction(result)
    else:
        # §9.1. Prefer the published ZIP and also accept the extracted CSV.
        path = data_path or data_dir / "enron_spam_data.zip"
        if data_path is None and not path.is_file():
            path = data_dir / "enron_spam_data.csv"
        if not path.is_file():
            raise typer.BadParameter(
                "Supply a downloaded Enron CSV or ZIP with --data-path."
            )
        expected_sha256 = None
        if data_path is None:
            expected_sha256 = {
                ".zip": "e994ad3c09fd7528b397e1f921742da5dd59f19695bc25cdb3617eb3ded17634",
                ".csv": "009c86359b5bd6ec142a9b9ca85075ec864fd8c7c1c378c9a430e9427d0f7d57",
            }[path.suffix]
        report = run_historical_experiment(
            path, directory, seed=seed, expected_sha256=expected_sha256
        )
        _show_evaluation(report)
    console.print(f"Run artifacts: {directory}", markup=False)


@app.command("predict")
def predict_email(
    model_path: Annotated[Path, typer.Option("--model", exists=True, dir_okay=False)],
    subject: Annotated[str, typer.Option()] = "",
    body: Annotated[str, typer.Option()] = "",
) -> None:
    """Score a new email with a previously fitted model (§9.3)."""
    _show_prediction(predict(load_model(model_path), Email(subject=subject, body=body)))


@app.command("evaluate-contemporary")
def evaluate_contemporary(
    dataset_path: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    model_path: Annotated[Path, typer.Option("--model", exists=True, dir_okay=False)],
    sampling_rule: Annotated[
        str, typer.Option(help="How you selected, labeled and sanitized the sample.")
    ],
    date_range: Annotated[
        str, typer.Option(help="Date range of the sampled messages.")
    ],
    output_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
) -> None:
    """Evaluate a labeled, sanitized contemporary sample using a frozen model (§10.3)."""
    directory = _run_path(output_dir, "contemporary")
    report = run_contemporary_experiment(
        dataset_path,
        model_path,
        directory,
        sampling_rule=sampling_rule,
        date_range=date_range,
    )
    _show_evaluation(report)
    Console().print(f"Run artifacts: {directory}", markup=False)
