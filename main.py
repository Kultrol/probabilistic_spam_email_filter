"""Follow the Enron-Spam workflow from the theory report (§§8–10)."""

from pathlib import Path

from rich.console import Console
from rich.traceback import install

from bayes_spam_filter.data import load_labeled_csv
from bayes_spam_filter.preprocessing import tokenize
from bayes_spam_filter.records import Email


def main() -> None:
    console = Console()
    project_root = Path(__file__).resolve().parent

    # 1. Load the labeled dataset (§9.1).
    # Each record has a subject, a body, and one class label (spam or ham).
    # The loader accepts the bundled ZIP and fills blank text fields with "".
    # Verify the input checksum against the README and count fully empty emails.
    dataset_path = project_root / "data" / "enron_spam_data.zip"
    records = load_labeled_csv(dataset_path)
    console.print(f"Loaded {len(records):,} labeled Enron-Spam emails.")

    # 2. Deduplicate and partition the data (§9.1).
    # Group identical subject–body pairs before splitting. Keep one copy of
    # each consistent group. Exclude conflicting groups and record the removals.
    # Split roughly 80/20 within each class using a fixed seed. Save the split
    # indices and input checksum with save_split, and log each partition's class
    # totals. load_split can reuse the same indices on later runs.
    #
    # cleaned = deduplicate_emails(records)
    # split = stratified_split(records, eligible_indices=cleaned.kept_indices,
    #                          test_fraction=0.2, seed=42)
    # training_records = [records[index] for index in split.train_indices]
    # test_records = [records[index] for index in split.test_indices]

    # 3. Fit the multinomial model on the training partition (§9.2).
    # Use preprocess_email to handle HTML, lowercase the text, and tokenize the
    # subject and body. Keep repeated tokens. Apply the same rules at inference.
    # tally_training_counts records emails per class (M_C) and word occurrences
    # per class (N_j,C). build_vocabulary gives V from the training tokens alone.
    # Check that V is nonempty and both classes have at least one training email.
    # estimate_class_priors uses M_C / M (Eq. 5.2). estimate_token_probabilities
    # applies (N_j,C + alpha) / (N_C + alpha * |V|), where N_C is the total number
    # of tokens in class C (Eq. 6.1). Use alpha = 1 for Laplace smoothing.
    # Store b = log(pi_spam / pi_ham), the weights a_j from
    # compute_log_odds_weights (Eq. 7.3), and the settings. Use save_model to
    # persist the fitted model under artifacts/ and load_model to reuse it.
    #
    # model = fit(training_records, alpha=1.0, threshold=0.5, body_format="auto")

    # 4. Score a new email (§9.3), then check the hand-worked result (§8).
    # predict uses count_known_tokens to get x_j for words in V. score_log_odds
    # computes z = b + sum(x_j * a_j). With zero known tokens, z = b.
    # probability_from_log_odds applies the sigmoid (Eq. 7.5). classify_log_odds
    # compares z with log(tau / (1 - tau)). A tie is spam, and tau = 0.5 gives a
    # log-odds threshold of zero.
    example_email = Email(subject="FREE offer?", body="Free meeting today.")
    console.print(f"§8.4 token preview: {' '.join(tokenize(example_email))}")
    # Fit a separate model on the five fictional emails to reproduce §8.
    # In that vocabulary, "today" is unknown, so the count vector is (2, 1, 1, 0)
    # in the order (free, meeting, offer, report). Expect spam with probability
    # 13824 / 16949 (about 0.81562).
    #
    # example_records = load_labeled_csv(project_root / "data" / "example.csv")
    # example_model = fit(example_records, body_format="text")
    # example_prediction = predict(example_model, example_email)

    # 5. Evaluate both datasets with the frozen Enron model (§10).
    # Experiment A scores the historical test partition once. Any tuning belongs
    # inside the training partition. Experiment B scores a separately labeled
    # and sanitized contemporary sample with the same model and threshold.
    # Record the contemporary sample's date range and sampling rule.
    # For both, evaluate compares the classifier with majority_label from the
    # training priors. Treat spam as positive. Use confusion_matrix and
    # compute_metrics for accuracy, precision, recall, F1, and false-positive
    # rate. Keep undefined rates as None. summarize_coverage averages the share
    # of recognized tokens across emails with at least one processed token.
    # Use save_evaluation_report for the aggregate results in Table 4.
    #
    # historical_report = evaluate(model, test_records)
    # contemporary_records = load_labeled_csv(project_root / "data" / "contemporary.csv")
    # contemporary_report = evaluate(model, contemporary_records)
    #
    # Once these steps work, put the two workflows in run_historical_experiment
    # and run_contemporary_experiment so this script can call them directly.


if __name__ == "__main__":
    install(console=Console(stderr=True), show_locals=False)
    main()
