"""Interactive, offline phishing URL checker. Load only trusted model files."""
from pathlib import Path
from time import perf_counter
import argparse
import joblib
from url_features import parse_url

MODEL = Path(__file__).resolve().parent / 'phishing_model.pkl'


def check_url(model, url):
    url = url.strip()
    if not url or any(c.isspace() or ord(c) < 32 for c in url):
        raise ValueError('Enter a URL without spaces or control characters.')
    parsed, host = parse_url(url)
    if not host or parsed is None:
        raise ValueError('Enter a valid HTTP(S) URL or hostname.')
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ValueError('Invalid URL port.') from exc
    start = perf_counter()
    pred = int(model.predict([url])[0])
    index = list(model.classes_).index(1)
    probability = float(model.predict_proba([url])[0, index])
    elapsed = (perf_counter() - start) * 1000
    print(f'Prediction: {"PHISHING" if pred else "LIKELY LEGITIMATE"}')
    print(f'Estimated phishing probability: {probability:.2%}')
    print(f'Inference time: {elapsed:.2f} ms')
    print('Warning: prediction is not a guarantee of safety.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('url', nargs='?', help='Optional single URL')
    args = parser.parse_args()
    try:
        model = joblib.load(MODEL)
        if set(model.classes_) != {0, 1}:
            raise ValueError('Expected model classes 0 and 1.')
    except Exception as exc:
        parser.exit(1, f'Could not load trusted model: {exc}\nKeep phishing_model.pkl and url_features.py beside this script and use the training environment.\n')
    if args.url is not None:
        try:
            check_url(model, args.url)
        except ValueError as exc:
            parser.exit(2, f'{exc}\n')
        return
    print('=== PHISHING LINK CHECKER ===')
    print('Model loaded. Enter a URL, or type exit to quit.')
    while True:
        try:
            url = input('\nURL > ').strip()
            if url.lower() in {'exit', 'quit'}:
                break
            check_url(model, url)
        except ValueError as exc:
            print(f'Invalid input: {exc}')
        except (KeyboardInterrupt, EOFError):
            break
    print('\nChecker closed.')


if __name__ == '__main__':
    main()
