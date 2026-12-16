"""Bits per character of benchmark texts, and how often a model continues a problem word for word."""
import math
from collections import defaultdict

import numpy as np

from . import stats as st
from .data import BILGE, LM, PEERS, RESULTS, rows

HERE = RESULTS / "text_familiarity"
SETS = ["gsm8k_tr_test", "gsm8k_tr_train", "gsm8k_tr_train_random", "gsm8k_en_test", "gsm8k_en_train", "arc_tr_test",
        "hellaswag_tr_val", "piqa_tr_val", "piqa_tr_train", "turkishmmlu", "belebele", "xquad", "include", "gmmlu"]
GAPS = [("GSM8K-TR", "gsm8k_tr_test", "gsm8k_tr_train"), ("GSM8K-TR random", "gsm8k_tr_test", "gsm8k_tr_train_random"),
        ("GSM8K", "gsm8k_en_test", "gsm8k_en_train"), ("PIQA-TR", "piqa_tr_val", "piqa_tr_train")]
ORIGINAL, RANDOM, ROUNDNESS = "changed_numbers_original", "changed_numbers_random", "changed_numbers_same_roundness"


def load(model):
    """{set: (text ids, bits per character)}"""
    ids, values = defaultdict(list), defaultdict(list)
    for r in rows(HERE / "bits_per_character" / (model + ".csv.gz")):
        ids[r["set"]].append(r["text_id"])
        values[r["set"]].append(-float(r["log_probability"]) / math.log(2) / int(r["characters"]))
    return {k: (ids[k], np.array(values[k])) for k in ids}


def ratio(a, b):
    """Ratio of two means with a 95% bootstrap interval."""
    rng = np.random.default_rng(0)
    boot = [a[rng.integers(0, len(a), len(a))].mean() / b[rng.integers(0, len(b), len(b))].mean() for _ in range(st.RESAMPLES)]
    return (float(a.mean() / b.mean()), *st.percentiles(boot))


def tables():
    X = {m: load(m) for m in LM}

    def get(m, s):
        return X[m][s][1]

    shared = {(r["split"], r["index"]) for r in rows(RESULTS / "items" / "include_tr_shared_with_turkishmmlu.csv")}
    summary, single, gaps, changed, compare, excess, everything, clean, continuation = ([] for _ in range(9))
    for m in LM:
        for s in SETS:
            x = get(m, s)
            summary.append([m, s, len(x), float(x.mean()), float(np.median(x))]
                           + [float(np.percentile(x, q)) for q in (25, 75, 5, 95)])
            single += [[m, s, i, float(v)] for i, v in enumerate(x)]
        gaps += [[m, label, *st.bootstrap_difference(get(m, a), get(m, b))] for label, a, b in GAPS]
        for label, s in (("random", RANDOM), ("same_roundness", ROUNDNESS)):
            x, y = get(m, ORIGINAL), get(m, s)
            changed.append([m, label, len(x), float(x.mean()), float(y.mean()), *st.bootstrap_mean(y - x)])
        if m != BILGE:
            own, peer = (get(k, ROUNDNESS) - get(k, ORIGINAL) for k in (BILGE, m))
            compare.append([m, *st.bootstrap_mean(own - peer)])
        a, (ids, b), xquad = get(m, "turkishmmlu_all"), X[m]["include_all"], get(m, "xquad")
        keep = np.array([tuple(i.split("/")[1:]) not in shared for i in ids])
        for out, c in ((everything, b), (clean, b[keep])):
            out.append([m, len(a), float(a.mean()), len(c), float(c.mean()), *ratio(a, c), len(xquad), float(xquad.mean())])
        groups = defaultdict(list)
        for r in rows(HERE / "continuation" / (m + ".csv.gz")):
            groups[r["set"]].append((int(r["matched_prefix_words"]) >= 8, r["any_8_words"] == "1"))
        continuation += [[m, s, len(v), *[100 * float(q) for q in np.mean(v, 0)]] for s, v in groups.items()]
    rng = np.random.default_rng(0)
    for label, a, b in (GAPS[0], GAPS[2]):
        n = len(get(BILGE, a))
        i, j = rng.integers(0, n, (st.RESAMPLES, n)), rng.integers(0, n, (st.RESAMPLES, n))
        for m in PEERS:
            u, w = get(BILGE, a) - get(m, a), get(BILGE, b) - get(m, b)
            excess.append([label, m, float(u.mean() - w.mean()), *st.percentiles(u[i].mean(1) - w[j].mean(1))])
    header = ["model", "n_tmmlu", "bpc_tmmlu", "n_include", "bpc_include", "ratio", "lo", "hi", "n_xquad", "bpc_xquad"]
    return {"bpc_sets": (["model", "set", "n", "mean", "median", "q25", "q75", "p05", "p95"], summary),
            "bpc_items": (["model", "set", "item", "bpc"], single),
            "bpc_gap": (["model", "set", "gap", "lo", "hi"], gaps),
            "bpc_gap_vs_peers": (["set", "peer", "bilge_minus", "lo", "hi"], excess),
            "bpc_changed_numbers": (["model", "variant", "n", "bpc_original", "bpc_changed", "diff", "lo", "hi"], changed),
            "bpc_changed_numbers_vs_peers": (["peer", "bilge_minus", "lo", "hi"], compare),
            "familiarity": (header, everything),
            "familiarity_not_shared": (header, clean),
            "continuation": (["model", "set", "n", "pct_first8", "pct_any8"], continuation)}
