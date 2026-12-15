"""URL-only feature extraction. No website requests are made."""
from collections import Counter
import ipaddress
import math
import re
from urllib.parse import urlsplit

import numpy as np


def parse_url(url):
    # Add a parsing-only scheme for bare hostnames; preserve original text.
    text = url if re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*://', url) or url.startswith('//') else '//' + url
    try:
        p = urlsplit(text)
        host = (p.hostname or '').rstrip('.').lower()
        if not host or any(c.isspace() for c in host):
            return None, ''
        if p.scheme and p.scheme.lower() not in ('http', 'https'):
            return None, ''
        return p, host
    except ValueError:
        return None, ''


def is_ip(host):
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def entropy(text):
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in Counter(text).values()) if n else 0.0


def structural_features(urls):
    """Return 24 numeric features for each URL; serializable by joblib."""
    rows = []
    for url in urls:
        p, host = parse_url(url)
        path = p.path if p else ''
        query = p.query if p else ''
        n = max(1, len(url))
        digits = sum(c.isdigit() for c in url)
        rows.append([
            math.log1p(len(url)), math.log1p(len(host)),
            math.log1p(len(path)), math.log1p(len(query)),
            digits / n, sum(c.isalpha() for c in url) / n,
            math.log1p(host.count('.')), math.log1p(host.count('-')),
            math.log1p(url.count('.')), math.log1p(url.count('-')),
            math.log1p(url.count('/')), math.log1p(url.count('@')),
            math.log1p(url.count('?')), math.log1p(url.count('=')),
            math.log1p(url.count('&')), math.log1p(url.count('%')),
            math.log1p(url.count('_')), math.log1p(query.count('&')),
            float(is_ip(host)), float(bool(p and p.scheme.lower() == 'https')),
            float(bool(p and p.username is not None)),
            float(host.startswith('xn--') or '.xn--' in host),
            entropy(url), entropy(host),
        ])
    return np.asarray(rows, dtype=np.float32).reshape(-1, 24)
