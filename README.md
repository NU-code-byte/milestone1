# Phishing Link Detection

A supervised machine learning classifier that uses only the text of a URL. It compares character TF-IDF logistic regression with a hybrid model using 24 structural features. It never opens input URLs.

## Setup

Python 3.10+ recommended. From the project directory:

```bash
python -m pip install -r requirements.txt
python train.py train
python train.py predict "https://example.com"
```

The training script fetches UCI dataset 967 if a local CSV is absent. Alternatively, download the ZIP from the [official dataset page](https://archive.ics.uci.edu/dataset/967/phiusil+phishing+url+dataset), extract it, and place the CSV at `data/PhiUSIIL_Phishing_URL_Dataset.csv`, or use `python train.py train --csv PATH_TO_CSV`.

## Method

- Remove invalid URLs, duplicate strings and URLs with contradictory labels. Preserve path and query case.
- Map original UCI labels (0 phishing, 1 legitimate) to 1 phishing, 0 legitimate.
- Use a bundled Public Suffix List with private suffixes to group domains. Split into approximately 60% training, 20% validation and 20% final test; actual proportions depend on groups.
- Compare TF-IDF and hybrid features with logistic regression C=1 and C=4. All preprocessing is fitted on the training subset. Select using validation F1, refit on training plus validation, and evaluate on the held-out test once.
- Report accuracy, precision, recall, F1, ROC-AUC, average precision, and a majority-class baseline. The milestone requires strictly greater than 80% test accuracy.

## Generated outputs

`phishing_model.pkl`, `test_results.txt`, `validation_results.csv`, `model_metadata.json`, `confusion_matrix.png`, `roc_curve.png`, `precision_recall_curve.png`, `model_comparison.png`.

Results are not pre-populated: run training to generate actual metrics. Include the model, reports, plots, source code and this README in the public repository. Do not upload the dataset or virtual environment. Keep `url_features.py` alongside `train.py` when loading the model, and use matching package versions (recorded in model_metadata.json). Only load trusted joblib files. If the model is over GitHub's file limits, use Git LFS or a release asset and document the location.

## Dataset and limitations

Prasad, A. & Chandra, S. (2024). PhiUSIIL Phishing URL (Website), UCI Machine Learning Repository, dataset 967. [Dataset](https://archive.ics.uci.edu/dataset/967/phiusil+phishing+url+dataset). CC BY 4.0. Related paper DOI: 10.1016/j.cose.2023.103545.

This is an experimental URL-only classifier, not a production security service. It does not inspect page content, verify domain reputation, or guarantee safety. Domain separation reduces leakage but does not guarantee separation of phishing campaigns or generalization to future attacks. Probabilities are model estimates, not independently calibrated confidence scores.
