# Bayes Spam Filter

Python scaffold for an upper-division mathematical modeling project on email
spam classification. It follows *A Probabilistic Approach to Email Spam
Classification* in using subject and body text and preserving repeated words.

## Get started

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run
these commands from the repository root. The project defaults to Python 3.14.

```sh
uv sync --locked
uv run spam-filter --help
uv run spam-filter inspect-data data/example.csv
uv run spam-filter tokens --subject "FREE offer?" --body "Free meeting today."
```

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
`artifacts/`. Git ignores those paths except for the fictional example CSV.

## Development

```sh
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

The CLI uses Typer and Rich, CSV loading uses pandas, and record validation
uses Pydantic. NumPy and SciPy are available for the split and numerical model.

## Implementation roadmap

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
