from pathlib import Path

import pytest

from bayes_spam_filter.data import load_labeled_csv
from bayes_spam_filter.records import Label, LabeledEmail


def test_enron_csv_preserves_text_and_accepts_blank_fields(tmp_path: Path) -> None:
    csv_path = tmp_path / "enron.csv"
    csv_path.write_text(
        "Subject,Message,Spam/Ham,Date\nNA,, SPAM ,\n", encoding="utf-8"
    )

    assert load_labeled_csv(csv_path) == [LabeledEmail(subject="NA", label=Label.SPAM)]


def test_labeled_csv_reports_the_record_with_an_invalid_label(tmp_path: Path) -> None:
    csv_path = tmp_path / "invalid.csv"
    csv_path.write_text("subject,body,label\n,a,ham\n,b,unknown\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"Record 2 must have a spam or ham label"):
        load_labeled_csv(csv_path)
