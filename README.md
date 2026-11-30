# Bayes Spam Filter

A Python implementation of the multinomial Naive Bayes classifier in *A Probabilistic Approach to Email Spam Classification*. Start in [main.py](main.py). Its numbered comments map the program to the report.

## Reproduce the worked example (§8)

From the repository root, install the locked dependencies with [uv](https://docs.astral.sh/uv/getting-started/installation/) and run the example. The project uses Python 3.14.

```sh
uv sync --locked
uv run main.py
```

The default run trains on the five messages in [data/example.csv](data/example.csv) and scores the report’s query, “FREE offer? Free meeting today.” Two of the training emails are spam, giving a starting probability of 2/5. The output shows how each word changes the log-odds. `free` contributes twice, `meeting` favors ham, and the unseen word `today` contributes zero. The estimated spam probability is **13824/16949 ≈ 0.81562334**, so the prediction is **spam**.

## Run the Enron experiment (§§9–10)

```sh
# Read the Enron-Spam ZIP included in this repository.
uv run main.py --dataset enron

# Or supply your own local copy of the CSV or single-CSV ZIP.
uv run main.py --dataset enron --data-path /path/to/enron_spam_data.csv
```

The command prints a confusion matrix and accuracy, precision, recall, F1 and false-positive rate for the classifier and the majority-class baseline. It also prints the average fraction of each email’s words recognized by the model. The default split uses seed 42. Pass `--seed` to reproduce a different split or `--output-dir` to choose a results folder. `uv run spam-filter run` accepts the same options as `uv run main.py`.

Each run prints the directory it created under `artifacts/`. The example saves `model.json`. The Enron experiment also saves `preparation.json` (source checksum, cleaning counts, class totals and vocabulary size), `split.json` (seed and record indices), and `evaluation.json` (counts, metrics and vocabulary coverage).

## Follow the calculation in code

| Report | Code | What happens |
| --- | --- | --- |
| §9.1 | [data.py](src/bayes_spam_filter/data.py) | Accept either CSV header layout shown below. Count empty emails, exclude unknown labels, keep one copy of each exact subject–body pair and discard all copies with conflicting labels. Reserve about 20% of each class for testing. |
| §§2, 8.1, 9.1 | [preprocessing.py](src/bayes_spam_filter/preprocessing.py) | Extract text from HTML, lowercase the subject and body and count each run of letters as a word. Repeated words count each time. |
| §§5–7, 9.2 | [model.py](src/bayes_spam_filter/model.py) | Learn the vocabulary from training emails only. Count messages for the class priors and word occurrences for the likelihoods. Add one to each word count in each class, then calculate its log-odds weight. |
| §§8.4, 9.3 | [predict](src/bayes_spam_filter/model.py) | Start at the prior log-odds, add a weight for each recognized word and convert the total to a probability. An email with no recognized words keeps the prior. A probability of at least 0.5 means spam. |
| §10 | [experiments.py](src/bayes_spam_filter/experiments.py) and [evaluation.py](src/bayes_spam_filter/evaluation.py) | Compare each predicted label with the known answer. Score the training majority class on the same messages. A metric with a zero denominator appears as `undefined` in the terminal and `null` in JSON. |

A labeled CSV can use `subject,body,label` or the Enron headers `Subject,Message,Spam/Ham`. Each label is `spam` or `ham` (legitimate mail). Case and surrounding spaces are ignored for labels. Missing subject and body cells become empty strings.

## Score new mail with a saved model

Replace the sample model path with the one printed by your run.

```sh
uv run spam-filter predict --model /path/to/model.json --subject "Meeting" --body "Please send the report."
```

For Experiment B (§10.3), prepare a separate CSV of sanitized contemporary messages. Assign labels before scoring and record the sampling dates, the inclusion rule for ambiguous messages and how you redacted the text. Supply the model saved by the historical Enron run.

```sh
uv run spam-filter evaluate-contemporary data/contemporary.csv --model /path/to/enron/model.json --date-range "2026-11-01 to 2026-11-07" --sampling-rule "First ten messages each day, labeled by content. Ambiguous messages excluded and names removed."
```

This command keeps the Enron model fixed. It writes an aggregate `evaluation.json`, a `sample.json` with your sampling notes, and a local `coverage.json` with one recognized-word fraction per accepted message in CSV order. A message with no words has undefined coverage. Share the aggregate report for a personal sample.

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
uv run spam-filter --help
uv run spam-filter inspect-data data/example.csv
uv run spam-filter tokens --subject "FREE offer?" --body "Free meeting today."
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

`inspect-data` reports the first invalid label for anyone auditing an input file. The experiment commands count and exclude such rows. To inspect HTML tokenization by itself, pass `--html` to `tokens`.
