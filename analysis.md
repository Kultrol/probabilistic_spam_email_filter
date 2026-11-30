# How well did the Bayes spam filter work?

The multinomial Naive Bayes classifier correctly labeled **6,024 of 6,099 held-out Enron emails (98.77%)**. It caught 2,877 spam messages, missed 40, and sent 35 legitimate messages to spam. Always choosing the most common training label, legitimate mail (“ham”), achieved **52.17% accuracy**. Word counts clearly helped separate the two classes in this corpus. Two questions matter for using the filter elsewhere. How much confidence should we place in an individual score, and how well will the learned vocabulary transfer to another inbox?

## From the hand calculation to the historical test

The report’s five-email example (§8) checks the implementation against an answer we can calculate by hand. For “FREE offer? Free meeting today.” the model starts from a spam prior of 2/5. It counts `free` twice, counts `offer` and `meeting` once each, and skips the unfamiliar `today`. The result, **13,824/16,949 ≈ 0.81562334**, reproduces equation (8.3). This verifies the arithmetic for that message. Predictive accuracy requires a collection of previously unseen, labeled messages.

For Experiment A (§10.2), removing 3,222 exact subject–body duplicates from 33,716 Enron records left 30,494 emails. A seeded, class-stratified split assigned 24,395 to training and 6,099 to testing. Only training emails determined the 127,352-word vocabulary, the word weights and the 47.83% spam prior. We used add-one smoothing and classified a message as spam when its estimated probability reached 0.5.

| On the same 6,099 test emails | Naive Bayes | Always predict ham |
| --- | ---: | ---: |
| Spam caught / spam missed | 2,877 / 40 | 0 / 2,917 |
| Ham flagged / ham correctly delivered | 35 / 3,147 | 0 / 3,182 |
| Accuracy | 98.77% | 52.17% |
| Precision among spam predictions | 98.80% | Undefined |
| Recall among actual spam | 98.63% | 0.00% |
| F1 score | 98.71% | 0.00% |
| False-positive rate among actual ham | 1.10% | 0.00% |

The baseline’s precision is undefined because it never predicted spam. Its zero false positives came at the cost of delivering every spam message. For Naive Bayes, the 1.10% false-positive rate means that roughly 11 out of every 1,000 legitimate emails in this test were sent to spam. Whether that trade-off is acceptable depends on the cost of losing a legitimate message compared with delivering junk.

## What does word independence leave out? (§§4, 7)

The independence assumption applies **within each class**. Imagine we already know that an email is spam. The model still uses the same probability for the next word being `card` whether the preceding word was `credit` or anything else. We can check that assumption directly by counting neighboring words in the Enron training emails.

| Training class | How often was the next word `card` across all adjacent pairs? | How often was the next word `card` immediately after `credit`? |
| --- | ---: | ---: |
| Spam | 572 / 2,263,849 (0.025%) | 156 / 840 (18.57%) |
| Ham | 221 / 3,164,631 (0.007%) | 76 / 3,131 (2.43%) |

Each pair comes from two adjacent tokens in the same preprocessed email. In both classes, seeing `credit` changes what we should expect next. The size of that change also differs by class. Our classifier gives `credit` and `card` their individual weights wherever they occur. It has no separate weight for the phrase `credit card`. It can therefore miss evidence carried by a phrase, or count related clues several times when they all point to the same conclusion.

A promotion that repeats the same offer in its subject, body and footer illustrates the second possibility. On 5,931 test messages, the model assigned at least 99% probability to its chosen label. Summing the model’s individual probabilities of being wrong gives **0.34 expected mistakes** in that group. We observed **36**. Dependence is one possible explanation for that gap. To test whether modeling phrases helps, we could train a second classifier that also counts adjacent word pairs. On the same validation emails, do its probability estimates better match observed outcomes? Does it flag fewer legitimate messages at the same spam recall?

## What else can we learn from the errors?

**Familiar words can still convey unfamiliar meanings (§§2, 9.3).** Every test email had at least one recognized word. Mean word coverage was 97.63% overall, 97.67% for correct predictions and 94.94% for mistakes. Even the errors usually contained familiar words. Consider “the supplier paid the customer” and “the customer paid the supplier.” Both produce the same counts even though they reverse who paid whom. The model also pools subject and body text, so a word in a quoted reply has the same weight as that word in the subject. Lower coverage among errors is a clue worth investigating, alongside the context these counts discard.

**Distinct records can look identical to the classifier (§9.1).** We compared each test email’s recognized word counts with those of the training emails. Despite exact-text deduplication, **363 of 6,099 (5.95%)** had a training match after preprocessing. Among the 5,736 without a match, accuracy was still **98.76%** (5,665 correct). Removing those matches from the calculation barely changed the result. Related threads and near-identical campaigns can still have different count vectors and span both partitions. A single random split cannot measure how the classifier handles entirely new campaigns.

**Precision depends on the inbox (§11).** Spam made up 47.83% of the holdout. Consider a hypothetical inbox with 5% spam. If recall and the false-positive rate stayed at their Enron values, then per 10,000 messages the model would flag about 493 actual spam messages and 104 legitimate ones. Its precision would be about **82.5%**. That is an illustration of changing the class proportions. Vocabulary, senders and message formats could also change both error rates. Experiment B (§10.3) still needs a separately labeled contemporary sample before we can report real transfer performance.

## Which improvements should we test first?

1. **Measure performance across time and sources.** For a new historical split, keep whole threads or campaigns together, or train on earlier mail and test on later mail. For Experiment B, use the existing Enron model. Record sampling dates, how messages were selected and how ambiguous cases such as newsletters were labeled. Label messages before scoring and document any redactions that change the words the model sees. Report class totals, false positives, recall and coverage alongside accuracy.
2. **Check confidence and choose a threshold for the intended use.** Within the training data, set aside validation messages. Group predictions by their estimated probability and compare each group’s average estimate with its observed spam fraction. Fit a probability correction on validation data if needed. Separately, choose a threshold that meets an agreed false-positive limit and report the resulting recall. Raising the threshold can protect legitimate mail while allowing more spam through.
3. **Test one change to the word representation at a time.** Compare the current counts with counting each word only once per email, then test adjacent word pairs and separate subject and body counts. Include a comparison with logistic regression on the same word counts to see whether changing the classifier itself helps. Select features and smoothing strength using the same training-only validation splits. Judge the selected model once on a fresh test set, using false positives and missed spam as the deciding outcomes.

## Reproducing the analysis

Run `uv run main.py` for the hand example and `uv run main.py --dataset enron --seed 42` for Experiment A. The latter saves the fitted model, the split indices, cleaning counts and evaluation metrics. For the error checks above, we rescored the saved test rows without refitting. Confidence is the probability assigned to the predicted label. Word coverage is the share of a message’s word occurrences found in the training vocabulary. A training match requires exactly the same recognized words with exactly the same counts. The corpus checksum and attribution appear in the [project README](README.md#enron-spam-dataset).
