# Phishing Link Detection

A supervised machine learning classifier that uses only the text of a URL. It compares character TF-IDF logistic regression with a hybrid model using 24 structural features. It never opens input URLs.

## Setup

Use the Python and package versions recorded in `model_metadata.json` where possible. From the project directory (Windows PowerShell):

```bash
py -m pip install -r requirements.txt
py predict.py
py predict.py "https://example.com"
```

Training is optional when the saved model is available. The training script can fetch UCI dataset 967 if a local CSV is absent. Alternatively, download the ZIP from the [official dataset page](https://archive.ics.uci.edu/dataset/967/phiusil+phishing+url+dataset), extract it, and place the CSV at `data/PhiUSIIL_Phishing_URL_Dataset.csv`, then run:

```powershell
py -u train.py train --csv "data/PhiUSIIL_Phishing_URL_Dataset.csv"
```

Using a local CSV avoids repeated downloads.

## Method

- Remove invalid URLs, duplicate strings and URLs with contradictory labels. Preserve path and query case.
- Map original UCI labels (0 phishing, 1 legitimate) to 1 phishing, 0 legitimate.
- Use a bundled Public Suffix List with private suffixes to group domains. Use GroupShuffleSplit with ten candidate splits per stage, selecting the closest match to target sample size and class balance without using model scores. Split into approximately 60% training, 20% validation and 20% final test; actual proportions depend on groups.
- Compare TF-IDF and hybrid features with logistic regression C=1 and C=4. All preprocessing is fitted on the training subset. Select using validation F1, refit on training plus validation, and evaluate on the held-out test once.
- Report accuracy, precision, recall, F1, ROC-AUC, average precision, and a majority-class baseline. The milestone requires strictly greater than 80% test accuracy.

## Dataset and split statistics

| Partition | URLs | Domain groups | Phishing proportion |
|---|---:|---:|---:|
| Cleaned dataset | 235,370 | 197,709 | 42.71% |
| Training | 141,240 | 118,625 | 42.88% |
| Validation | 46,767 | 39,542 | 42.13% |
| Held-out test | 47,363 | 39,542 | 42.76% |

Reported domain-group overlap: **0**.

## Model selection

The four configurations were compared using validation F1-score. The selected model was **Hybrid C=4**, which combines character-level TF-IDF (3–5 character n-grams) with 24 structural URL features and Logistic Regression.

| Configuration | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| **Hybrid C=4** | 99.73% | 99.98% | 99.37% | **99.67%** |
| TF-IDF C=4 | 99.64% | 99.99% | 99.15% | 99.57% |
| Hybrid C=1 | 99.60% | 99.98% | 99.08% | 99.53% |
| TF-IDF C=1 | 99.55% | 100.00% | 98.94% | 99.47% |

## Final held-out test results

| Metric | Value |
|---|---:|
| Accuracy | **99.70%** |
| Phishing precision | 100.00% (rounded) |
| Phishing recall | 99.30% |
| Phishing F1-score | 99.65% |
| ROC-AUC | 0.9986 |
| Average precision | 0.9990 |
| Majority-class baseline accuracy | 57.24% |
| Test samples | 47,363 |

**Milestone 1 accuracy KPI (>80%): PASS**, by 19.70 percentage points. These are reported results on the held-out PhiUSIIL test partition, not estimates of accuracy on arbitrary internet URLs. Values are rounded as in the supplied evaluation output.

### Evaluation plots

![Confusion matrix](confusion_matrix.png)

![Validation model comparison](model_comparison.png)

Additional plots: [ROC curve](roc_curve.png) and [precision-recall curve](precision_recall_curve.png).

## Generated outputs

`phishing_model.pkl`, `test_results.txt`, `validation_results.csv`, `model_metadata.json`, `confusion_matrix.png`, `roc_curve.png`, `precision_recall_curve.png`, `model_comparison.png`.

See [test_results.txt](test_results.txt) for the actual held-out metrics and KPI status, [validation_results.csv](validation_results.csv) for model comparison, and [model_metadata.json](model_metadata.json) for the selected configuration and versions. Include the model, reports, plots, source code and this README in the public repository. Do not upload the dataset or virtual environment. Keep `url_features.py` alongside `train.py` when loading the model, and use matching package versions (recorded in model_metadata.json). Only load trusted joblib files. If the model is over GitHub's file limits, use Git LFS or a release asset and document the location.

## Interactive checker

Run `python predict.py` from the project folder. Enter one URL at a time and type `exit` to quit. The saved pipeline is loaded once and produces a class, estimated phishing probability and local inference time for every valid input. No network requests are made to the input URL. No retraining is required. For a single prediction use `python predict.py "https://example.com"`.

## Defense

See [defense.pdf](defense.pdf) for the six-slide project presentation. The interactive checker and presentation are the deliverables for Milestone 2.

## Dataset and limitations

Prasad, A. & Chandra, S. (2024). PhiUSIIL Phishing URL (Website), UCI Machine Learning Repository, dataset 967. [Dataset](https://archive.ics.uci.edu/dataset/967/phiusil+phishing+url+dataset). CC BY 4.0. Related paper DOI: 10.1016/j.cose.2023.103545.

This is an experimental URL-only classifier, not a production security service. A manual test classified a GitHub URL as phishing, demonstrating that legitimate websites can be incorrectly flagged despite high held-out accuracy. Dataset collection and URL-format biases may contribute to this behavior; this cause has not been independently verified. Future work includes more diverse and recent data, independent external testing, and improved robustness to URL formats. It does not inspect page content, verify domain reputation, or guarantee safety. Domain separation reduces leakage but does not guarantee separation of phishing campaigns or generalization to future attacks. Probabilities are model estimates, not independently calibrated confidence scores.
