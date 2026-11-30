# Bayes Spam Filter

Python scaffold for an upper-division mathematical modeling project on email
spam classification. It follows *A Probabilistic Approach to Email Spam
Classification* in using subject and body text and preserving repeated words.

## Get started

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run
these commands from the repository root. The project defaults to Python 3.14.

```sh
uv sync --locked
uv run main.py
uv run spam-filter --help
uv run spam-filter inspect-data data/example.csv
uv run spam-filter tokens --subject "FREE offer?" --body "Free meeting today."
```

Start with [main.py](main.py) for a step-by-step guide to §§8–10 of the report.
Its preview loads Enron-Spam and tokenizes the worked example. The commented
calls show where the remaining functions fit as you implement them.

The example CSV contains the five fictional training emails from the report.
The data command accepts `subject,body,label` or the Enron-Spam CSV columns
`Subject,Message,Spam/Ham`. Labels are `spam` or `ham`, with case and surrounding
whitespace normalized. Blank subject and body cells become empty strings. The
command reports empty emails and stops at the first invalid label so any
exclusions can be documented during dataset preparation.

The tokenizer lowercases subject and body text and keeps each contiguous run of
letters, including repetitions. Use `--html` to extract text from an HTML body.
The tokenizer keeps every word it finds. Vocabulary filtering will happen when
the fitted classifier scores an email.

Store local datasets under `data/` and generated models and results under
`artifacts/`. Git tracks the fictional example, the bundled Enron-Spam archive,
and its license notice.

## Enron-Spam dataset

The historical experiment uses the original
[`data/enron_spam_data.zip`](data/enron_spam_data.zip) from
[MWiechmann's CSV repackaging](https://github.com/MWiechmann/enron_spam_data/tree/e73c300263040f84b954e969ac06821c31cff47a).
It contains 33,716 emails (17,171 spam and 16,545 ham). The CLI can read the ZIP
directly.

```sh
uv run spam-filter inspect-data data/enron_spam_data.zip
```

To work with the extracted CSV, run
`uv run python -m zipfile -e data/enron_spam_data.zip data`.

| File | SHA-256 |
| --- | --- |
| Bundled ZIP | `e994ad3c09fd7528b397e1f921742da5dd59f19695bc25cdb3617eb3ded17634` |
| Extracted CSV | `009c86359b5bd6ec142a9b9ca85075ec864fd8c7c1c378c9a430e9427d0f7d57` |

### Dataset attribution

Vangelis Metsis, Ion Androutsopoulos, and Georgios Paliouras assembled the
[original Enron-Spam datasets](https://www2.aueb.gr/users/ion/data/enron-spam/)
and described them in [*Spam Filtering with Naive Bayes – Which Naive Bayes?*](https://userweb.cs.txstate.edu/~v_m137/assets/pdf/Metsis2006-Spam_filtering.pdf),
Proceedings of the Third Conference on Email and Anti-Spam (CEAS), 2006.
MWiechmann packaged the datasets into a single CSV. The upstream repackaging
repository's [GNU GPL v3 license text](data/LICENSE.enron-spam.txt) is included
with the archive.

## Development

```sh
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

The CLI uses Typer and Rich, CSV loading uses pandas, and record validation
uses Pydantic. NumPy and SciPy are available for the split and numerical model.

## Implementation roadmap

The remaining pipeline functions have typed signatures and docstrings. Each
raises `NotImplementedError` until its implementation is ready.

| Module | Functions to implement |
| --- | --- |
| `data.py` | Deduplicate emails, make a stratified split, and save or load its record indices. |
| `preprocessing.py` | Select body parsing per email and count in-vocabulary tokens. |
| `model.py` | Pool training counts, build the vocabulary, fit and score the model, and save or load its parameters. |
| `evaluation.py` | Calculate metrics, compare against the majority baseline, and summarize vocabulary coverage. |
| `experiments.py` | Run the historical holdout and separately labeled contemporary evaluation. |

1. **Prepare data (§9.1).** Record the dataset revision and cleaning counts.
   Deduplicate subject–body pairs and document conflicting labels. Use a seeded,
   stratified 80/20 holdout and save the split identifiers and class totals.
2. **Fit the multinomial model (§9.2).** Count emails and pool token counts per
   class from the training partition. Build a deterministic training vocabulary.
   Use the class proportions by email for the priors and additive smoothing
   with `alpha = 1` for token probabilities. Save the log-odds coefficients,
   prior, vocabulary, and preprocessing and threshold settings.
3. **Predict (§9.3).** Sum the prior log-odds and the weights for recognized
   tokens, counting repeats. Convert the score to an estimated spam probability
   with a stable sigmoid. Use the prior for an all-unknown email and classify as
   spam at or above a probability threshold of `0.5`. Use the worked example as a
   numerical check. Its estimated spam probability is `13824 / 16949`.
4. **Evaluate (§10).** Compare the classifier with a majority-class baseline on
   the historical holdout and a separately labeled, sanitized contemporary
   dataset using the same fitted model. Treat spam as positive and report the
   confusion matrix, accuracy, precision, recall, F1, false-positive rate, and
   vocabulary coverage. Report metrics with zero denominators as undefined.
