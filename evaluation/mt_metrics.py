"""chrF++ and BLEU from sentence-level counts.

The corpus scores are functions of counts that add up over sentences, so the published counts are enough to
recompute every score and every bootstrap interval without redistributing the reference translations.
The definitions follow sacreBLEU 2.6: CHRF(word_order=2) and BLEU(tokenize="13a").
"""
import math
import re
import string
from collections import Counter

PUNCTUATION = set(string.punctuation)
CHAR_ORDER, WORD_ORDER, BETA = 6, 2, 2


def _split_punctuation(text):
    words = []
    for token in text.split():
        if len(token) > 1 and token[-1] in PUNCTUATION:
            words += [token[:-1], token[-1]]
        elif len(token) > 1 and token[0] in PUNCTUATION:
            words += [token[0], token[1:]]
        else:
            words.append(token)
    return words


def _ngrams(sequence, n):
    return Counter(tuple(sequence[i:i + n]) for i in range(len(sequence) - n + 1))


def chrf_statistics(hypothesis, reference):
    """(n-grams in the hypothesis, in the reference, in both) for character orders 1-6 and word orders 1-2."""
    out = []
    for order, hyp, ref in ((CHAR_ORDER, "".join(hypothesis.split()), "".join(reference.split())),
                            (WORD_ORDER, _split_punctuation(hypothesis), _split_punctuation(reference))):
        for n in range(1, order + 1):
            h, r = _ngrams(hyp, n), _ngrams(ref, n)
            # sacreBLEU leaves hypothesis n-grams out when the reference is too short to contain any
            out += [sum(h.values()) if r else 0, sum(r.values()), sum((h & r).values())]
    return out


def chrf_from_statistics(total):
    """F-score (beta = 2) of the mean precision and the mean recall over the n-gram orders."""
    precision, recall, orders = 0.0, 0.0, 0
    for i in range(CHAR_ORDER + WORD_ORDER):
        n_hyp, n_ref, n_match = total[3 * i:3 * i + 3]
        if n_hyp > 0 and n_ref > 0:
            precision, recall, orders = precision + n_match / n_hyp, recall + n_match / n_ref, orders + 1
    if precision + recall == 0:
        return 0.0
    precision, recall = precision / orders, recall / orders
    return 100 * (1 + BETA ** 2) * precision * recall / (BETA ** 2 * precision + recall)


_TOKENIZE_13A = [(re.compile(r"([\{-\~\[-\` -\&\(-\+\:-\@\/])"), r" \1 "), (re.compile(r"([^0-9])([\.,])"), r"\1 \2 "),
                 (re.compile(r"([\.,])([^0-9])"), r" \1 \2"), (re.compile(r"([0-9])(-)"), r"\1 \2 ")]


def tokenize_13a(text):
    text = text.rstrip().replace("<skipped>", "").replace("-\n", "").replace("\n", " ")
    if "&" in text:
        for a, b in (("&quot;", '"'), ("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">")):
            text = text.replace(a, b)
    text = " %s " % text
    for pattern, replacement in _TOKENIZE_13A:
        text = pattern.sub(replacement, text)
    return text.split()


def bleu_statistics(hypothesis, reference):
    """Hypothesis length, reference length, then matches and totals for orders 1-4."""
    h, r = tokenize_13a(hypothesis), tokenize_13a(reference)
    matches, totals = [], []
    for n in range(1, 5):
        a, b = _ngrams(h, n), _ngrams(r, n)
        matches.append(sum((a & b).values()))
        totals.append(sum(a.values()))
    return [len(h), len(r)] + matches + totals


def bleu_from_statistics(total):
    n_hyp, n_ref, matches, totals = total[0], total[1], total[2:6], total[6:10]
    if min(matches) == 0:
        return 0.0
    brevity = 1.0 if n_hyp >= n_ref else math.exp(1 - n_ref / n_hyp)
    return 100 * brevity * math.exp(sum(math.log(m / t) for m, t in zip(matches, totals)) / 4)
