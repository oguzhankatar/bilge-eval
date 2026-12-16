"""Intervals and tests. Every resampling uses a fixed seed, so repeated runs give identical numbers."""
import math

import numpy as np
from scipy.stats import binomtest

RESAMPLES = 5000


def percentiles(values):
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def bootstrap_mean(d, seed=0):
    """Mean of d with a 95% percentile interval; for paired comparisons pass the differences."""
    n, d, rng = RESAMPLES, np.asarray(d, float), np.random.default_rng(seed)
    out = np.empty(n)
    for s in range(0, n, 250):
        k = min(250, n - s)
        out[s:s + k] = d[rng.integers(0, len(d), size=(k, len(d)))].mean(1)
    return (float(d.mean()), *percentiles(out))


def bootstrap_difference(x, y, seed=0):
    """mean(x) - mean(y) of two independent samples with a 95% interval."""
    n, rng = RESAMPLES, np.random.default_rng(seed)
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = x[rng.integers(0, len(x), (n, len(x)))].mean(1) - y[rng.integers(0, len(y), (n, len(y)))].mean(1)
    return (float(x.mean() - y.mean()), *percentiles(d))


def bootstrap_weights(rng, size, n):
    """n rows of resampling counts for `size` items."""
    return np.array([np.bincount(rng.integers(0, size, size), minlength=size) for _ in range(n)], float)


def mcnemar(a, b):
    """Exact McNemar test for two vectors of 0/1 scores on the same items."""
    a, b = np.asarray(a, float) > .5, np.asarray(b, float) > .5
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    return 1.0 if n10 + n01 == 0 else float(binomtest(n10, n10 + n01, .5).pvalue)


def sign_flip(d, n=100000, seed=0):
    """Paired randomisation test for scores that are not 0/1."""
    d = np.asarray(d, float)
    d, rng = d[d != 0], np.random.default_rng(seed)
    observed, count = abs(d.sum()), 0
    for _ in range(0, n, 2000):
        signs = rng.integers(0, 2, (2000, len(d))) * 2.0 - 1
        count += int((abs(signs @ d) >= observed - 1e-12).sum())
    return (count + 1) / (n + 1)


def holm(p):
    p = np.asarray(p)
    order, adjusted, m, running = np.argsort(p), np.empty(len(p)), len(p), 0
    for i, j in enumerate(order):
        running = max(running, min(1, (m - i) * p[j]))
        adjusted[j] = running
    return adjusted


def benjamini_hochberg(p):
    p = np.asarray(p)
    order, adjusted, m, running = np.argsort(p)[::-1], np.empty(len(p)), len(p), 1
    for i, j in enumerate(order):
        running = min(running, p[j] * m / (m - i))
        adjusted[j] = running
    return adjusted


def wilson(k, n, z=1.959964):
    """95% Wilson interval of k successes in n trials, in percent."""
    p, d = k / n, 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (centre - half), 100 * (centre + half)


def kappa(x, y):
    """Cohen's kappa of two 0/1 vectors."""
    observed, expected = (x == y).mean(), x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
    return float((observed - expected) / (1 - expected))
