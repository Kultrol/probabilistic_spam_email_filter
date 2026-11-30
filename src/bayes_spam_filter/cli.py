from collections import Counter
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from bayes_spam_filter.data import load_labeled_csv
from bayes_spam_filter.preprocessing import tokenize
from bayes_spam_filter.records import Email, Label

app = typer.Typer(help="Inspect labeled email data and preview tokenization.")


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
