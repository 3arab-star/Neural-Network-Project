# Interpretation of the Milestone 4 experiments

## Tuning and ablations

The reference MLP has two hidden layers of 32 and 16 units, ReLU, dropout 0.15, L2 0.0001, Adam, learning rate 0.001 and batch size 256. All tuning and ablation runs change one factor from this reference. Each run uses seed 42 and the same data split. The validation F1 differences are small, so the ranking should be treated as provisional.

Batch size 128 scored 0.489 validation F1 versus 0.486 for 256 and 0.476 for 512. Learning rate 0.0003 scored 0.466 and 0.003 scored 0.485. RMSprop scored 0.484. SGD at the same learning rate scored 0.212. Its validation PR-AUC stayed near the positive prevalence, suggesting underfitting within the training budget. This comparison does not establish the best possible learning rate for SGD. Depths 1 and 3 scored 0.478 and 0.481.

Four ablation questions were tested against the reference.

| Question | Validation evidence | Interpretation |
| --- | --- | --- |
| Does dropout help? | With 0.15 F1 0.486, without 0.482 | The difference is small. Without dropout, validation PR-AUC peaked at 0.4410 at epoch 15 and fell to 0.4383 at epoch 19 while training PR-AUC rose to 0.4665. This suggests mild overfitting. |
| Which hidden activation works best? | ReLU 0.486, tanh 0.470, sigmoid 0.439 | ReLU performed best in this single-seed comparison. |
| Do balanced class weights help? | Without 0.486, with 0.484 | Weighting gave no validation F1 improvement here. Its score scale also changed, so each run used its own validation-selected cutoff. |
| Does L2 help? | With 0.0001 F1 0.486, without 0.484 | The difference is too small to establish a reliable benefit. |

The selected batch-128 run reached its best validation PR-AUC at epoch 20, the training limit. Its validation loss declined from 0.3189 to 0.2912 and validation PR-AUC rose from 0.3751 to 0.4542. There is no clear late overfitting in this run, and longer training might help. The budget was fixed for the study. Curves show epoch metrics with regularization included in the loss.

## Review of failures

The 24 reviewed cases in `evaluation/final_seed_42/review_examples.csv` include 12 false positives and 12 false negatives, ranked by distance from the decision cutoff within each type. They are deliberately extreme examples and do not represent a random sample. The category counts for all errors are in the adjacent `failure_categories.csv`.

* **Previous success** often appears in confident false positives. Rows 43340 and 43317 have previous campaign success and predicted subscription probabilities 0.774 and 0.771, yet both labels are no. A plausible explanation is that prior success is an imperfect proxy for the current decision.
* **No previous contact** accounts for 255 false positives and 222 false negatives under the grouping rules. Row 18072 has no previous contact and a probability of 0.023 despite a yes label. Without history, the available fields may not separate subscribers from non-subscribers well.
* **Unknown contact channel** accounts for 77 false negatives. Rows 9134 and 7916 have unknown contact and probabilities 0.016 and 0.018. Missing channel and history may leave the model with weak evidence for these positive cases.
* **Repeated contacts** accounts for 37 false negatives and 22 false positives. Contact counts can reflect campaign decisions as well as customer behavior, so a high count alone does not establish intent. Other campaign history accounts for 65 false negatives and 121 false positives.

The categories are mutually exclusive descriptive flags, assigned in the order previous success, unknown channel, at least five contacts, no previous contact, then other history. They suggest hypotheses about the errors. The data cannot establish why a customer subscribed or declined, or whether a label is wrong.

## Tested correction

False positives were the most common error, with 492 versus 401 false negatives. An exploratory correction raises the cutoff from 0.1822 to 0.2923, selected by maximizing F0.5 on validation data. On the same test set, false positives fell to 277 and precision rose from 0.443 to 0.532. False negatives rose to 478, recall fell from 0.494 to 0.397, and F1 fell from 0.468 to 0.455. The deployed cutoff remains the original F1 cutoff. The alternative could be useful if unnecessary calls cost more than missed subscriptions. This follow-up used an already inspected holdout and needs fresh data for confirmation.

The full comparison is in `evaluation/threshold_fix.json`. The diagnostic does not retrain the network.
