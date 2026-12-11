# Bank Marketing with Neural Networks

AIE231 · Week 13 model training

Predict whether a bank customer will subscribe to a term deposit, using the information available at the start of a planned outreach call. The target is `y` (`yes` or `no`). The [UCI Bank Marketing dataset](https://doi.org/10.24432/C5K306) contains 45,211 records, with 11.7% positive labels.

## Run the project

Run these from the project root. The Week 13 run uses Python 3.14 on Windows x64 with TensorFlow on CPU.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe data/download.py
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m src.predict app/example.csv
.\.venv\Scripts\python.exe -m app.demo
```

The demo is at <http://127.0.0.1:8000/>. Use `--model-dir models/cnn` with either prediction command to try a specific model. For the notebooks, select the same Python environment as the kernel in your notebook editor. See [the dataset guide](data/README.md) for the schema and [the checklist](TODO.md) for the project scope.

## Training and evaluation

- Stratify the dataset into 70% training, 15% validation, and 15% test using seed 42. Remove call `duration`, which only becomes available after the call. Fit scaling, missing-value handling, and one-hot encoding on training rows.
- The MLP takes the 50 encoded values directly. The CNN and SimpleRNN read three fixed groups (profile, finances, campaign) padded to 23 values each. The CNN scans adjacent group pairs. The RNN carries a hidden state across groups. The order of the groups is a modeling choice for tabular data.
- All three networks use Adam and binary cross-entropy. Early stopping restores the epoch with the best validation PR-AUC. Each learned model's classification threshold is set on validation to maximize F1 for `yes`. The majority baseline always predicts `no`.
- Pick the saved neural network by validation F1. Test F1, precision, and recall show how the selected thresholds handle the minority class. ROC-AUC and average precision measure ranking quality across thresholds. The random holdout measures performance on records from the same dataset.

See the [manual parameter counts](report/parameter_counts.md) for the layer-by-layer calculations.

## Week 13 results

Week 13 test set (6,782 records). The validation score selects the saved neural model.

| Model | Parameters | Validation F1 | Test F1 | Test precision | Test recall | Test ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority baseline | — | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic regression | — | 0.449 | 0.420 | 0.398 | 0.444 | 0.759 |
| **MLP (selected)** | 2,177 | 0.486 | 0.464 | 0.472 | 0.456 | 0.787 |
| 1D CNN | 1,297 | 0.484 | 0.462 | 0.451 | 0.473 | 0.779 |
| SimpleRNN | 1,569 | 0.476 | 0.458 | 0.459 | 0.456 | 0.779 |

The local demo uses **MLP**, which had the highest validation F1 among the networks.
See the [selected model's training curves](experiments/mlp/learning_curves.png), [Week 13 report](report/week13_report.pdf), and [discussion slides](report/week13_slides.pptx).

The [experiment log](experiments/experiment_log.csv) records settings, epochs, thresholds, and metrics. Each run in `experiments/` contains its test metrics, confusion matrix, ROC curve, and error examples. Neural runs also include an epoch CSV and learning curves.

## Project layout

| Path | Purpose |
| --- | --- |
| `configs/` | One JSON configuration per neural experiment |
| `data/` | Dataset notes and download script |
| `notebooks/` | EDA and results notebooks; earlier work under `legacy/` |
| `src/data.py` | Load, split, and preprocess customer records |
| `src/models.py` | Define the three Keras networks |
| `src/train.py` | Fit the baselines and neural networks and write the run log |
| `src/evaluate.py` | Calculate metrics and save test diagnostics |
| `src/predict.py` | Score raw customer rows with a saved model |
| `experiments/` | Experiment log, training curves, and evaluation results |
| `models/` | Trained networks, fitted preprocessors, and selected model pointer |
| `app/` | Local prediction form and example CSV |
| `report/` | Manual counts, Week 13 report and slides, and earlier course documents |
