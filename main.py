"""Run the paper's worked example or its historical experiment with --dataset enron."""

import typer
from rich.console import Console
from rich.traceback import install

from bayes_spam_filter.cli import run_pipeline


def main() -> None:
    # Choose which question to answer. The example asks whether the calculation
    # agrees with §8. Enron asks how well the model predicts labels on new mail.
    #
    # 1. Read messages (§9.1, data.py). Each row supplies the subject, body and
    #    known label. For Enron, count blank messages, remove duplicates and
    #    reserve about 20% of each class for the final test.
    # 2. Learn from the training messages (§§5–6, model.fit). Count emails for
    #    the class priors, then count word occurrences for the likelihoods.
    #    Add one occurrence per vocabulary word per class for Laplace smoothing.
    # 3. Score an email (§9.3, model.predict). Start at the prior log-odds.
    #    Each recognized word adds its weight once per occurrence. Convert that
    #    sum to a probability. A probability of at least 0.5 gives the spam label.
    # 4. Check the worked result (§8.4). In the default example, "today" falls
    #    outside the four-word vocabulary. The expected probability is 13824/16949.
    # 5. Measure the result (§10, experiments.py). On Enron, compare predictions
    #    with the held-out labels and a majority-class baseline. Experiment B uses
    #    the saved model on a separately labeled, sanitized contemporary sample.
    #
    # The same function powers "spam-filter run" and this script, so both
    # commands apply the same preprocessing and mathematical rules.
    app = typer.Typer(add_completion=False, pretty_exceptions_show_locals=False)
    app.command()(run_pipeline)
    app()


if __name__ == "__main__":
    install(console=Console(stderr=True), show_locals=False)
    main()
