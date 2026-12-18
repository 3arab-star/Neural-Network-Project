# Milestone 4 results

## Protocol

The fixed stratified split uses seed 42 (70/15/15). Preprocessing is fit on training only. The Week 13 project already evaluated this same holdout, so it is not a newly blinded test set. This study locks the configuration using validation F1, with validation PR-AUC as a tie-breaker. Thresholds maximize validation F1. Ablations are diagnostic and excluded from selection.

Selected tuning run: **tune_batch_size_128**.

## Validation experiments

| Run | Role | Val F1 | Val PR-AUC | Epoch | Seconds |
| --- | --- | ---: | ---: | ---: | ---: |
| reference | reference | 0.486 | 0.446 | 20 | 4.9 |
| tune_learning_rate_0.0003 | tuning | 0.466 | 0.418 | 20 | 4.9 |
| tune_learning_rate_0.003 | tuning | 0.485 | 0.456 | 14 | 4.5 |
| tune_batch_size_128 | tuning | 0.489 | 0.454 | 20 | 7.1 |
| tune_batch_size_512 | tuning | 0.476 | 0.435 | 20 | 3.7 |
| tune_optimizer_rmsprop | tuning | 0.484 | 0.448 | 20 | 4.7 |
| tune_optimizer_sgd | tuning | 0.212 | 0.123 | 1 | 1.6 |
| tune_depth_1 | tuning | 0.478 | 0.442 | 20 | 4.6 |
| tune_depth_3 | tuning | 0.481 | 0.448 | 18 | 5.1 |
| ablate_dropout_0.0 | ablation | 0.482 | 0.441 | 15 | 4.5 |
| ablate_activation_tanh | ablation | 0.470 | 0.439 | 20 | 4.8 |
| ablate_activation_sigmoid | ablation | 0.439 | 0.413 | 20 | 5.0 |
| ablate_class_weights_True | ablation | 0.484 | 0.445 | 15 | 4.9 |
| ablate_l2_0.0 | ablation | 0.484 | 0.443 | 20 | 4.8 |
| final_seed_42 | final_seed | 0.489 | 0.454 | 20 | 9.0 |
| final_seed_123 | final_seed | 0.487 | 0.448 | 20 | 8.4 |
| final_seed_2026 | final_seed | 0.494 | 0.456 | 20 | 8.8 |

Each run has a history CSV and learning curves in its run directory. Loss includes L2 during training; the logged restored loss is unregularized binary cross-entropy.

## Held-out test

| Run | Accuracy | Macro F1 | Yes F1 | Precision | Recall | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dummy | 0.883 | 0.469 | 0.000 | 0.000 | 0.000 | 0.500 |
| logistic | 0.857 | 0.669 | 0.420 | 0.398 | 0.444 | 0.759 |
| final_seed_42 | 0.868 | 0.696 | 0.468 | 0.443 | 0.494 | 0.785 |
| final_seed_123 | 0.876 | 0.699 | 0.468 | 0.468 | 0.468 | 0.786 |
| final_seed_2026 | 0.862 | 0.691 | 0.461 | 0.425 | 0.503 | 0.785 |

Per-class precision, recall, F1, support, confusion matrices and ROC plots are in each evaluation directory. The positive class is yes.

## Three-seed test results

Sample standard deviation uses n-1.

| Metric | Mean ± SD |
| --- | ---: |
| accuracy | 0.8687 ± 0.0066 |
| precision | 0.4454 ± 0.0215 |
| recall | 0.4884 ± 0.0184 |
| f1 | 0.4654 ± 0.0040 |
| macro_f1 | 0.6953 ± 0.0040 |
| roc_auc | 0.7851 ± 0.0004 |
| average_precision | 0.4201 ± 0.0075 |

## Error analysis

Seed 42 errors include 492 false positives and 401 false negatives. The larger count is the most frequent confusion. Review the 24 selected examples and descriptive groups in evaluation/final_seed_42/review_examples.csv and failure_categories.csv. Categories flag observed attributes and do not establish causal explanations.

## Inference

Mean raw-row inference: 60.05 ms over 20 samples after warm-up. Model: 54398 bytes. Preprocessor: 11073 bytes. Model loading is excluded.

The deployed model uses seed 42 by convention. No seed was chosen using test scores.
