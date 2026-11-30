import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile

import pandas as pd
from pydantic import TypeAdapter

from bayes_spam_filter.records import Label, LabeledEmail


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


@dataclass(frozen=True)
class Corpus:
    records: list[LabeledEmail]
    raw_rows: int
    empty_text_rows: int
    invalid_label_rows: int


def read_corpus(path: Path, *, exclude_unknown_labels: bool) -> Corpus:
    """Read a plain or zipped CSV and count the rows affected by cleaning (§9.1)."""
    # A blank cell means an empty piece of text. Literal words such as "NA"
    # should survive exactly as they appear in the original message.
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
    empty_rows = 0
    invalid_labels = 0
    for row_number, (subject, body, label) in enumerate(
        frame.loc[:, list(columns)].itertuples(index=False, name=None), start=1
    ):
        if not (subject.strip() or body.strip()):
            empty_rows += 1
        label = label.strip().lower()
        if label not in Label:
            if exclude_unknown_labels:
                invalid_labels += 1
                continue
            raise ValueError(f"Record {row_number} must have a spam or ham label.")
        records.append(LabeledEmail(subject=subject, body=body, label=Label(label)))
    return Corpus(records, len(frame), empty_rows, invalid_labels)


def load_labeled_csv(path: Path) -> list[LabeledEmail]:
    """Read labeled messages, reporting the first unrecognized label."""
    return read_corpus(path, exclude_unknown_labels=False).records


def deduplicate_emails(records: Sequence[LabeledEmail]) -> DeduplicationResult:
    """Keep one copy of each consistent group and exclude every conflicting group."""
    first_row = {}
    sizes = Counter()
    conflicts = set()
    for index, email in enumerate(records):
        key = (email.subject, email.body)
        first = first_row.setdefault(key, index)
        sizes[key] += 1
        if email.label != records[first].label:
            conflicts.add(key)

    # A contradictory label on the last copy also disqualifies the first copy.
    kept = tuple(index for key, index in first_row.items() if key not in conflicts)
    conflicting = sum(sizes[key] for key in conflicts)
    return DeduplicationResult(
        kept, len(records) - len(kept) - conflicting, conflicting
    )


def stratified_split(
    records: Sequence[LabeledEmail],
    *,
    eligible_indices: Sequence[int],
    test_fraction: float = 0.2,
    seed: int = 42,
) -> DatasetSplit:
    """Randomly hold out roughly the same fraction from each class (§9.1)."""
    if not 0 < test_fraction < 1:
        raise ValueError("The test fraction must be between zero and one.")
    if len(set(eligible_indices)) != len(eligible_indices):
        raise ValueError("Eligible indices must be unique.")
    groups = defaultdict(list)
    for index in eligible_indices:
        if not 0 <= index < len(records):
            raise ValueError("A split index is outside the dataset.")
        groups[records[index].label].append(index)

    rng = Random(seed)
    train, test = [], []
    for label in Label:
        group = groups[label]
        if not group:
            raise ValueError(f"Training needs at least one {label.value} email.")
        rng.shuffle(group)
        # Keep a singleton in training. With two or more, represent both
        # partitions even if rounding 20 percent would give zero test emails.
        n_test = min(len(group) - 1, max(1, round(len(group) * test_fraction)))
        test.extend(group[:n_test])
        train.extend(group[n_test:])
    if not test:
        raise ValueError("Too few eligible emails for a held-out test.")
    return DatasetSplit(tuple(sorted(train)), tuple(sorted(test)), seed, test_fraction)


def write_json(path: Path, value: object) -> None:
    """Publish one complete JSON file, even when replacing an older result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(
            json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_split(split: DatasetSplit, path: Path, *, dataset_sha256: str) -> None:
    write_json(path, {"dataset_sha256": dataset_sha256, **asdict(split)})


def load_split(path: Path, *, dataset_sha256: str) -> DatasetSplit:
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved.pop("dataset_sha256") != dataset_sha256:
        raise ValueError("This split belongs to a different dataset.")
    split = TypeAdapter(DatasetSplit).validate_python(saved)
    indices = split.train_indices + split.test_indices
    if len(indices) != len(set(indices)) or any(i < 0 for i in indices):
        raise ValueError("Saved split indices must be distinct and nonnegative.")
    return split
