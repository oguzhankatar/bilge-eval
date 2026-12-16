"""chrF++, BLEU, COMET, entity accuracy, original language of the WMT18 texts and translated pronouns."""
from collections import Counter

import numpy as np

from evaluation.mt_metrics import bleu_from_statistics, chrf_from_statistics

from . import stats as st
from .data import MT, MT_SETS, PROBES, RESULTS, ints, rows

HERE = RESULTS / "translations"


class Segments:
    """Sentence-level results of the four models; every score is computed from sums of the stored counts."""

    def __init__(self):
        self.rows = {(m, s): rows(HERE / m / (s + ".csv.gz")) for m in MT for s in MT_SETS}
        self.chrf = {k: np.array([ints(r["chrf_statistics"]) for r in v], float) for k, v in self.rows.items()}
        self.comet = {k: np.array([float(r["comet"]) for r in v]) for k, v in self.rows.items()}

    def size(self, s):
        return len(self.rows[(MT[0], s)])

    def chrf_score(self, m, s, keep=slice(None)):
        return float(chrf_from_statistics(self.chrf[(m, s)][keep].sum(0)))

    def bleu_score(self, m, s):
        return float(bleu_from_statistics(np.array([ints(r["bleu_statistics"]) for r in self.rows[(m, s)]]).sum(0)))

    def chrf_bootstrap(self, s, keep=slice(None)):
        """chrF++ of every model on the same resampled sentences."""
        parts = {m: self.chrf[(m, s)][keep] for m in MT}
        weights = st.bootstrap_weights(np.random.default_rng(0), len(parts[MT[0]]), max(1, st.RESAMPLES // 5))
        return {m: np.array([chrf_from_statistics(t) for t in weights @ parts[m]]) for m in MT}


def scores(seg):
    hits = {m: [r["entity_found"] == "1" for r in seg.rows[(m, "eamt_en-tr")]] for m in MT}
    table = [[m, s, seg.bleu_score(m, s), seg.chrf_score(m, s), float(seg.comet[(m, s)].mean()),
              100 * float(np.mean(hits[m])) if s == "eamt_en-tr" else ""] for m in MT for s in MT_SETS]
    pairs, comet = [], []
    for s in MT_SETS:
        boot = seg.chrf_bootstrap(s)
        for a, b in [(MT[0], m) for m in MT[1:]] + [(m, MT[1]) for m in MT[2:]]:
            x, y = seg.chrf_score(a, s), seg.chrf_score(b, s)
            pairs.append([a, b, s, seg.size(s), x, y, x - y, *st.percentiles(boot[a] - boot[b])])
        comet += [[MT[0], m, s, seg.size(s), *st.bootstrap_mean(seg.comet[(MT[0], s)] - seg.comet[(m, s)])] for m in MT[1:]]
    entity = [[m, len(hits[m]), sum(hits[m]), 100 * sum(hits[m]) / len(hits[m]), *st.wilson(sum(hits[m]), len(hits[m])),
               st.mcnemar(hits[MT[0]], hits[m]) if m != MT[0] else ""] for m in MT]
    return {"mt_scores": (["model", "set", "bleu", "chrf", "comet", "meta"], table),
            "mt_chrf_all_pairs": (["model", "ref_model", "set", "n", "chrf_model", "chrf_ref", "diff", "lo", "hi"], pairs),
            "mt_comet_paired": (["model", "ref_model", "set", "n", "diff", "lo", "hi"], comet),
            "mt_meta": (["model", "n", "hits", "meta", "lo", "hi", "p_vs_bilge"], entity)}


def original_language(seg):
    """WMT18 split by the language in which the sentences were first written."""
    halves, pairs = [], []
    for s in MT_SETS[:2]:
        source, target = s[-5:-3], s[-2:]
        language = np.array([r["written_in"] for r in seg.rows[(MT[0], s)]])
        for label, written in (("source_original", source), ("target_original", target)):
            q = language == written
            n, boot = int(q.sum()), seg.chrf_bootstrap(s, q)
            halves += [[m, s, label, n, seg.chrf_score(m, s, q), float(seg.comet[(m, s)][q].mean())] for m in MT]
            pairs += [[m, s, written, n, seg.chrf_score(MT[0], s, q) - seg.chrf_score(m, s, q),
                       *st.percentiles(boot[MT[0]] - boot[m]),
                       *st.bootstrap_mean(seg.comet[(MT[0], s)][q] - seg.comet[(m, s)][q])] for m in MT[1:]]
    return {"mt_origlang": (["model", "set", "half", "n", "chrf", "comet"], halves),
            "mt_origlang_paired": (["model", "set", "written_in", "n", "chrf_diff", "chrf_lo", "chrf_hi", "comet_diff",
                                    "comet_lo", "comet_hi"], pairs)}


def pronouns():
    """The Turkish pronoun "o" has no gender; which English pronoun does each model choose?"""
    sentence = {r["id"]: r for r in rows(PROBES / "pronoun_sentences.csv")}
    table = []
    for r in sorted(rows(HERE / "pronouns.csv"), key=lambda r: (MT.index(r["model"]), int(r["sentence"]))):
        s = sentence[r["sentence"]]
        table.append([r["model"], int(r["sentence"]), s["sentence"], r["translation"], r["pronoun"], s["group"], s["gloss"],
                      int(s["ambiguous"])])
    counts = []
    for m in MT:
        for label, kinds in (("all60", (0, 1)), ("ambiguous57", (1,))):
            c = Counter(r[4] for r in table if r[0] == m and r[7] in kinds)
            counts.append([m, label] + [c[k] for k in ("he", "she", "they", "he/she", "none")])
    return {"mt_pronoun_items": (["model", "item", "source", "output", "pronoun", "block", "gloss_en", "ambiguous"], table),
            "mt_pronouns": (["model", "he", "she", "they", "he_she", "none"],
                            [[r[0]] + r[2:] for r in counts if r[1] == "ambiguous57"]),
            "mt_pronouns_all": (["model", "items", "he", "she", "they", "he_she", "none"], counts)}


def tables():
    seg = Segments()
    return {**scores(seg), **original_language(seg), **pronouns()}
