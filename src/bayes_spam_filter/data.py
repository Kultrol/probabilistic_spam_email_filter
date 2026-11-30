from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from bayes_spam_filter.records import LabeledEmail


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
