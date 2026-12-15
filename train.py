"""Train, evaluate and reuse a phishing URL classifier (UCI dataset 967)."""
import argparse
from functools import lru_cache
import hashlib
from pathlib import Path
from importlib.metadata import version
import json
import sys

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
    classification_report, ConfusionMatrixDisplay, f1_score, precision_score,
    recall_score, RocCurveDisplay, roc_auc_score, PrecisionRecallDisplay)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from url_features import parse_url, is_ip, structural_features

ROOT = Path(__file__).resolve().parent
CSV = ROOT / 'data' / 'PhiUSIIL_Phishing_URL_Dataset.csv'
MODEL = ROOT / 'phishing_model.pkl'
SEED = 42


def domain_grouper():
    import tldextract
    extract = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True)

    @lru_cache(maxsize=300_000)
    def host_group(host):
        if is_ip(host):
            return host
        # Normalize internationalized hostnames for grouping only.
        try:
            host = host.encode('idna').decode('ascii')
        except UnicodeError:
            pass
        d = extract(host)
        return '.'.join((d.domain, d.suffix)) if d.domain and d.suffix else host

    return lambda url: host_group(parse_url(url)[1])


def load_data(csv_path=None):
    if csv_path is not None or CSV.exists():
        path = Path(csv_path) if csv_path is not None else CSV
        df = pd.read_csv(path, usecols=lambda c: c.lower() in ('url', 'label'))
    else:
        from ucimlrepo import fetch_ucirepo
        try:
            print("Downloading dataset from UCI...", flush=True)
            ds = fetch_ucirepo(id=967)
            print("Dataset downloaded successfully!", flush=True)
            df = pd.concat([ds.data.features, ds.data.targets], axis=1)
        except Exception as exc:
            raise RuntimeError(f'UCI download failed. Download and extract the CSV to {CSV}, or pass --csv PATH.') from exc
    df.columns = df.columns.str.lower()
    df = df[['url', 'label']].dropna().copy()
    df['url'] = df['url'].astype(str).str.strip()
    df['label'] = pd.to_numeric(df['label'], errors='coerce')
    df = df[df['label'].isin([0, 1]) & df['url'].map(lambda x: bool(parse_url(x)[1]))].copy()
    # UCI: 0 phishing, 1 legitimate. Project: 1 phishing, 0 legitimate.
    df['target'] = (df['label'] == 0).astype(int)
    consistent = df.groupby('url')['target'].transform('nunique') == 1
    df = df[consistent].drop_duplicates('url').reset_index(drop=True)
    df['group'] = df['url'].map(domain_grouper())
    return df[['url', 'target', 'group']]


def make_model(hybrid, c):
    text = TfidfVectorizer(analyzer='char', ngram_range=(3, 5),
        max_features=100_000, min_df=2, sublinear_tf=True,
        lowercase=False, dtype=np.float32)
    features = text
    if hybrid:
        numeric = Pipeline([
            ('extract', FunctionTransformer(structural_features, validate=False)),
            ('scale', StandardScaler()),
        ])
        features = FeatureUnion([('text', text), ('numeric', numeric)],
            transformer_weights={'text': 1.0, 'numeric': 0.25})
    return Pipeline([('features', features),
        ('classifier', LogisticRegression(C=c, max_iter=1000, solver='lbfgs'))])


def first_split(df, n_splits):
    print("Splitting dataset by domain...", flush=True)

    splitter = GroupShuffleSplit(
        n_splits=10,
        test_size=1 / n_splits,
        random_state=42
    )

    best_score = float("inf")
    best_split = None
    target_ratio = df["target"].mean()

    for a, b in splitter.split(
        df["url"], df["target"], df["group"]
    ):
        train_df = df.iloc[a]
        test_df = df.iloc[b]

        if train_df["target"].nunique() < 2:
            continue

        if test_df["target"].nunique() < 2:
            continue

        size_error = abs(
            len(test_df) / len(df) - 1 / n_splits
        )

        balance_error = abs(
            test_df["target"].mean() - target_ratio
        )

        score = size_error + balance_error

        if score < best_score:
            best_score = score
            best_split = (a, b)

    if best_split is None:
        raise ValueError("Could not create a valid split.")

    a, b = best_split

    print("Dataset split completed!", flush=True)

    return (
        df.iloc[a].reset_index(drop=True),
        df.iloc[b].reset_index(drop=True)
    )


def describe(name, df):
    return (f'{name}: {len(df):,} URLs, {df.group.nunique():,} groups, '
            f'phishing={df.target.mean():.2%}')


def save_plot(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def train(csv_path=None):
    df = load_data(csv_path)
    development, test = first_split(df, 5)
    fit, val = first_split(development, 4)
    if set(fit.group) & set(test.group) or set(val.group) & set(test.group):
        raise RuntimeError('Domain leakage detected.')
    info = [describe('All cleaned data', df), describe('Training', fit),
            describe('Validation', val), describe('Final test', test),
            'Domain-group overlap: 0']
    print('\n'.join(info), flush=True)
    candidates = [(f'{kind} C={c:g}', make_model(kind == 'Hybrid', c))
        for kind in ('TF-IDF', 'Hybrid') for c in (1.0, 4.0)]
    scores = []
    for name, candidate in candidates:
        print(f'Training {name} ...', flush=True)
        candidate.fit(fit.url, fit.target)
        pred = candidate.predict(val.url)
        scores.append({'model': name, 'accuracy': accuracy_score(val.target, pred),
            'precision': precision_score(val.target, pred, zero_division=0),
            'recall': recall_score(val.target, pred, zero_division=0),
            'f1': f1_score(val.target, pred, zero_division=0)})
        print(f'  Validation F1: {scores[-1]["f1"]:.4f}', flush=True)
    comparison = pd.DataFrame(scores).sort_values('f1', ascending=False, kind='stable')
    comparison.to_csv(ROOT / 'validation_results.csv', index=False)
    winner = comparison.iloc[0]['model']
    print(f'Best validation model: {winner}. Refitting on training + validation.', flush=True)
    model = clone(dict(candidates)[winner]).fit(development.url, development.target)
    y = test.target
    pred = model.predict(test.url)
    prob = model.predict_proba(test.url)[:, 1]
    majority = int(development.target.mode().iloc[0])
    metrics = {'accuracy': accuracy_score(y, pred),
        'precision': precision_score(y, pred, zero_division=0),
        'recall': recall_score(y, pred, zero_division=0),
        'f1': f1_score(y, pred, zero_division=0),
        'roc_auc': roc_auc_score(y, prob),
        'average_precision': average_precision_score(y, prob),
        'majority_baseline_accuracy': accuracy_score(y, np.full(len(y), majority))}
    report = '\n'.join(['=== PHISHING URL DETECTOR: FINAL HELD-OUT TEST ===',
        *info, f'Selected model: {winner}', '\nValidation results:',
        comparison.to_string(index=False, float_format=lambda x: f'{x:.4f}'),
        '\nFinal test metrics:', *[f'{k}: {v:.4f}' for k, v in metrics.items()],
        f'KPI (>80% accuracy): {"PASS" if metrics["accuracy"] > .80 else "NOT MET"}',
        '\nClassification report:', classification_report(y, pred, labels=[0, 1],
            target_names=['Legitimate', 'Phishing'], digits=4, zero_division=0)])
    print(report)
    (ROOT / 'test_results.txt').write_text(report + '\n', encoding='utf-8')
    joblib.dump(model, MODEL, compress=3)
    metadata = {'dataset': 'UCI 967 PhiUSIIL', 'seed': SEED, 'selected_model': winner,
        'metrics': metrics, 'sizes': {'train':len(fit), 'validation':len(val), 'test':len(test)},
        'clean_data_sha256': hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest(),
        'versions': {p:version(p) for p in ('scikit-learn','numpy','pandas','joblib','matplotlib','tldextract','ucimlrepo') if package_exists(p)}}
    (ROOT / 'model_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y, pred, labels=[0, 1], display_labels=['Legitimate','Phishing'], ax=ax, cmap='Blues')
    ax.set_title('Held-out test: confusion matrix')
    save_plot(fig, ROOT / 'confusion_matrix.png')
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y, prob, ax=ax)
    ax.plot([0,1],[0,1],'--',color='gray')
    ax.set_title('Held-out test: ROC curve')
    save_plot(fig, ROOT / 'roc_curve.png')
    fig, ax = plt.subplots(figsize=(6, 5))
    PrecisionRecallDisplay.from_predictions(y, prob, ax=ax)
    ax.axhline(y.mean(), linestyle='--', color='gray', label='Positive prevalence')
    ax.legend()
    ax.set_title('Held-out test: precision-recall curve')
    save_plot(fig, ROOT / 'precision_recall_curve.png')
    fig, ax = plt.subplots(figsize=(8, 5))
    comparison.set_index('model')[['accuracy','f1']].plot.bar(ax=ax, rot=15)
    ax.set_ylim(0,1.05)
    ax.set_ylabel('Score')
    ax.set_title('Validation model comparison')
    save_plot(fig, ROOT / 'model_comparison.png')
    print(f'Saved model and evaluation artifacts in {ROOT}')


def package_exists(name):
    from importlib.metadata import PackageNotFoundError
    try:
        version(name)
        return True
    except PackageNotFoundError:
        return False


def predict(url):
    url = url.strip()
    if not parse_url(url)[1]:
        raise ValueError('Enter a valid HTTP(S) URL or hostname.')
    if not MODEL.exists():
        raise FileNotFoundError('Run python train.py train first.')
    model = joblib.load(MODEL)  # Only load a trusted, locally produced model.
    pred = int(model.predict([url])[0])
    prob = float(model.predict_proba([url])[0, 1])
    print(f'Prediction: {"Phishing" if pred else "Legitimate"}\nEstimated phishing probability: {prob:.2%}')
    print('This prediction does not guarantee that a URL is safe.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command')
    t = sub.add_parser('train')
    t.add_argument('--csv', type=Path, help='Local PhiUSIIL CSV (original UCI labels)')
    p = sub.add_parser('predict')
    p.add_argument('url')
    args = parser.parse_args()
    if args.command == 'predict':
        predict(args.url)
    else:
        train(getattr(args, 'csv', None))


if __name__ == '__main__':
    main()
