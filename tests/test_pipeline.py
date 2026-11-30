import json
from hashlib import sha256
from importlib.resources import files
from math import log
from pathlib import Path

import pytest

from bayes_spam_filter.data import load_labeled_csv, load_split, read_corpus
from bayes_spam_filter.evaluation import ConfusionMatrix, compute_metrics
from bayes_spam_filter.experiments import (
    run_contemporary_experiment,
    run_historical_experiment,
)
from bayes_spam_filter.model import (
    build_vocabulary,
    classify_log_odds,
    estimate_token_probabilities,
    fit,
    load_model,
    predict,
    probability_from_log_odds,
    tally_training_counts,
)
from bayes_spam_filter.preprocessing import preprocess_email
from bayes_spam_filter.records import Email, Label

EXAMPLE = Path(__file__).resolve().parents[1] / "data" / "example.csv"


def test_hand_calculation_from_section_eight():
    assert (
        files("bayes_spam_filter").joinpath("example.csv").read_bytes()
        == EXAMPLE.read_bytes()
    )
    emails = load_labeled_csv(EXAMPLE)
    counts = tally_training_counts(emails)
    vocabulary = build_vocabulary(counts)
    assert vocabulary == ("free", "meeting", "offer", "report")
    assert [counts.tokens_by_class[Label.SPAM][w] for w in vocabulary] == [3, 0, 3, 0]
    assert [counts.tokens_by_class[Label.HAM][w] for w in vocabulary] == [1, 4, 0, 3]
    likelihoods = estimate_token_probabilities(counts, vocabulary)
    assert list(likelihoods[Label.SPAM].values()) == pytest.approx(
        [4 / 10, 1 / 10, 4 / 10, 1 / 10]
    )
    assert list(likelihoods[Label.HAM].values()) == pytest.approx(
        [2 / 12, 5 / 12, 1 / 12, 4 / 12]
    )

    model = fit(emails)
    result = predict(model, Email(subject="FREE offer?", body="Free meeting today."))
    assert (result.recognized_tokens, result.total_tokens) == (4, 5)
    assert result.log_odds == pytest.approx(log(13824 / 3125))
    assert result.spam_probability == pytest.approx(13824 / 16949)
    assert result.label == Label.SPAM
    for body in ("", "unseen words"):
        fallback = predict(model, Email(body=body))
        assert fallback.recognized_tokens == 0
        assert fallback.spam_probability == pytest.approx(2 / 5)
        assert fallback.label == Label.HAM


def test_threshold_extreme_scores_and_undefined_metrics():
    assert classify_log_odds(0.0) == Label.SPAM
    assert probability_from_log_odds(10_000) == 1.0
    assert probability_from_log_odds(-10_000) == 0.0
    metrics = compute_metrics(ConfusionMatrix(0, 0, 0, 3))
    assert metrics.accuracy == 1.0
    assert metrics.precision is metrics.recall is metrics.f1 is None
    assert metrics.false_positive_rate == 0.0


def test_html_fields_preserve_word_boundaries_and_ignore_hidden_text():
    email = Email(
        subject="<b>Café</b>", body="<p>Free</p><b>offer</b><style>hide</style>"
    )
    assert preprocess_email(email) == ["café", "free", "offer"]
    assert preprocess_email(Email(subject="<pat@example.org>")) == [
        "pat",
        "example",
        "org",
    ]


def test_experiments_keep_test_vocabulary_out_of_training_and_reuse_frozen_model(
    tmp_path,
):
    dataset = tmp_path / "emails.csv"
    dataset.write_text(
        "subject,body,label\n"
        "one,offer,spam\ntwo,offer,spam\nthree,offer,spam\n"
        "four,meeting,ham\nfive,meeting,ham\nsix,meeting,ham\n"
        "one,offer,spam\nconflict,body,spam\nconflict,body,ham\nbad,,unknown\n",
        encoding="utf-8",
    )
    digest = sha256(dataset.read_bytes()).hexdigest()
    historical = tmp_path / "historical"
    run_historical_experiment(dataset, historical, seed=17, expected_sha256=digest)
    audit = json.loads((historical / "preparation.json").read_text())
    assert (
        audit["invalid_label_rows"],
        audit["duplicate_rows_removed"],
        audit["conflicting_rows_removed"],
    ) == (1, 1, 2)
    assert audit["train_class_counts"] == {"spam": 2, "ham": 2}
    assert audit["test_class_counts"] == {"spam": 1, "ham": 1}
    split = load_split(historical / "split.json", dataset_sha256=digest)
    with pytest.raises(ValueError, match="different dataset"):
        load_split(historical / "split.json", dataset_sha256="different")
    assert set(split.train_indices).isdisjoint(split.test_indices)
    assert set(split.train_indices + split.test_indices) == set(range(6))
    repeat = tmp_path / "repeat"
    run_historical_experiment(dataset, repeat, seed=17)
    assert (repeat / "split.json").read_bytes() == (
        historical / "split.json"
    ).read_bytes()
    model_path = historical / "model.json"
    original_model = model_path.read_bytes()
    model = load_model(model_path)
    corpus = read_corpus(dataset, exclude_unknown_labels=True)
    for index in split.test_indices:
        assert corpus.records[index].subject not in model.token_weights

    sample = tmp_path / "sample.csv"
    sample.write_text(
        "subject,body,label\n,offer novel,spam\n,,ham\n", encoding="utf-8"
    )
    contemporary = tmp_path / "contemporary"
    report = run_contemporary_experiment(
        sample,
        model_path,
        contemporary,
        date_range="Nov 1",
        sampling_rule="Two synthetic messages",
    )
    assert model_path.read_bytes() == original_model
    assert report.baseline.confusion == ConfusionMatrix(1, 0, 1, 0)
    assert report.coverage.mean_recognized_fraction == 0.5
    assert json.loads((contemporary / "coverage.json").read_text()) == [0.5, None]
    assert (
        json.loads((contemporary / "evaluation.json").read_text())["evaluated_emails"]
        == 2
    )
    assert (
        json.loads((contemporary / "sample.json").read_text())["date_range"] == "Nov 1"
    )
