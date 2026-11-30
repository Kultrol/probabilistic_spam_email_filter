from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from bayes_spam_filter.records import LabeledEmail


@dataclass(frozen=True)
class DeduplicationResult:
    kept_indices: tuple[int, ...]
    duplicate_rows_removed: int
    conflicting_rows_removed: int


@dataclass(frozen=True)
class DatasetSplit:
    train_indices: tuple[int, ...]
    test_indices: tuple[int, ...]
    seed: int
    test_fraction: float


def load_labeled_csv(path: Path) -> list[LabeledEmail]:
    """Read the project CSV schema or the Enron-Spam CSV schema."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    columns = ("subject", "body", "label")
    if not set(columns).issubset(frame.columns):
        columns = ("Subject", "Message", "Spam/Ham")
    if not set(columns).issubset(frame.columns):
        raise ValueError(
            "Expected columns subject, body, label or Subject, Message, Spam/Ham."
        )
    if not frame.index.identical(pd.RangeIndex(len(frame))):
        raise ValueError("A CSV record has more fields than the header.")

    records = []
    rows = frame.loc[:, list(columns)].itertuples(index=False, name=None)
    for row_number, (subject, body, label) in enumerate(rows, start=1):
        try:
            record = LabeledEmail.model_validate(
                {"subject": subject, "body": body, "label": label}
            )
        except ValidationError as exc:
            raise ValueError(
                f"Record {row_number} must have a spam or ham label."
            ) from exc
        records.append(record)
    return records


def deduplicate_emails(records: Sequence[LabeledEmail]) -> DeduplicationResult:
    """Keep the first exact subject–body match and exclude every conflicting group."""
    raise NotImplementedError


def stratified_split(
    records: Sequence[LabeledEmail],
    *,
    eligible_indices: Sequence[int],
    test_fraction: float = 0.2,
    seed: int = 42,
) -> DatasetSplit:
    """Split eligible records by label and return indices into the input sequence."""
    raise NotImplementedError


def save_split(split: DatasetSplit, path: Path, *, dataset_sha256: str) -> None:
    """Write the split as JSON with the source dataset checksum."""
    raise NotImplementedError


def load_split(path: Path, *, dataset_sha256: str) -> DatasetSplit:
    """Read the saved split and verify it belongs to the supplied dataset."""
    raise NotImplementedError
