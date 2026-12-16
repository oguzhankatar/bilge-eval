"""Scores, ranks, paired differences and question-level analyses of the seven base language models."""
import re
from collections import defaultdict

import numpy as np

from . import stats as st
from .data import (BENCHMARKS, BILGE, BY_NAME, CONFIGS, LM, PEERS, RESULTS, TURKISH, floats, ints, items, left_out,
                   load_json, results, rows, scores)

AVERAGES = [("tr_avg", lambda b: b.family != "en"),
            ("en_avg", lambda b: b.family == "en"),
            ("tr_native_avg", lambda b: b.family == "tr_native"),
            ("tr_xling_avg", lambda b: b.family == "tr_xling"),
            ("tr_bilgem_avg", lambda b: b.family == "tr_bilgem"),
            ("tr12_avg", lambda b: b.family != "en" and b.name != "GSM8K-TR*")]


def benchmark_score(name, values):
    """Percent; the mean over the 16 phenomena for TurBLiMP and the mean over all questions elsewhere."""
    if name == "TurBLiMP":
        groups = defaultdict(list)
        for (task, _), x in values.items():
            groups[task].append(x)
        return 100 * float(np.mean([np.mean(x) for x in groups.values()]))
    return 100 * float(np.mean(list(values.values())))


def score(model, name, metric=None):
    return benchmark_score(name, scores(model, name, metric))


def average(model, keep):
    return float(np.mean([score(model, b.name) for b in BENCHMARKS if keep(b)]))


def mean_of(model, slug, column):
    return 100 * float(np.mean([float(r[column]) for r in results(model, slug)]))


def matrix(name, models=tuple(LM)):
    """models x questions, with the same question order for every model"""
    keys = sorted(scores(models[0], name))
    assert all(len(scores(m, name)) == len(keys) for m in models), name
    return np.array([[scores(m, name)[k] for k in keys] for m in models]), keys


def main_scores():
    table = [[m, b.name, b.family, b.metric, b.shots, len(scores(m, b.name)), score(m, b.name)]
             for m in LM for b in BENCHMARKS]
    averages = [[m] + [average(m, keep) for _, keep in AVERAGES] for m in LM]
    ranks = []
    for b in BENCHMARKS:
        order = sorted(LM, key=lambda m: -score(m, b.name))
        ranks += [[m, b.name, i + 1, score(m, b.name)] for i, m in enumerate(order)]
    other = [[b.name, metric, m, score(m, b.name, metric)] for b in BENCHMARKS if b.metric == "acc_norm"
             for metric in ("acc", "acc_norm") for m in LM]
    return {"lm_scores": (["model", "benchmark", "family", "metric", "shot", "n", "score"], table),
            "lm_avg": (["model"] + [k for k, _ in AVERAGES], averages),
            "lm_ranks": (["model", "benchmark", "rank", "score"], ranks),
            "acc_variants": (["benchmark", "metric", "model", "score"], other)}


def rank_intervals():
    """Questions are resampled within each benchmark, the same questions for all models."""
    rng, samples = np.random.default_rng(0), {}
    for b in BENCHMARKS:
        M, keys = matrix(b.name)
        out, n = np.empty((st.RESAMPLES, len(LM))), len(keys)
        for i in range(st.RESAMPLES):
            out[i] = 100 * (M @ np.bincount(rng.integers(0, n, n), minlength=n)) / n
        samples[b.name] = out
    table = []
    for label, keep in AVERAGES:
        A = np.mean([samples[b.name] for b in BENCHMARKS if keep(b)], 0)
        point = np.array([average(m, keep) for m in LM])
        R, rank = (-A).argsort(1).argsort(1) + 1, (-point).argsort().argsort() + 1
        for i, m in enumerate(LM):
            table.append([label, m, float(point[i]), *st.percentiles(A[:, i]),
                          int(rank[i]), *[int(v) for v in st.percentiles(R[:, i])],
                          float(point[0] - point[i]), *st.percentiles(A[:, 0] - A[:, i])])
    return {"lm_rank_ci": (["average", "model", "score", "lo", "hi", "rank", "rank_lo", "rank_hi",
                            "bilge_minus", "d_lo", "d_hi"], table)}


def paired_differences():
    """Bilge minus each peer on every benchmark: 120 comparisons with Holm and Benjamini-Hochberg corrections."""
    table = []
    for b in BENCHMARKS:
        M, keys = matrix(b.name)
        for i, m in enumerate(PEERS, 1):
            d = M[0] - M[i]
            continuous = b.metric == "f1" or b.slug == "truthfulqa_mc2"
            p = st.sign_flip(d) if continuous else st.mcnemar(M[0], M[i])
            table.append([b.name, b.family, m, len(keys), *[100 * v for v in st.bootstrap_mean(d)], p])
    p = [r[7] for r in table]
    table = [r + [float(h), float(q), int(h < .05), int(r[7] < .05), int(q < .05)]
             for r, h, q in zip(table, st.holm(p), st.benjamini_hochberg(p))]
    return {"paired_diff": (["benchmark", "family", "peer", "n", "diff", "lo", "hi", "p", "p_holm", "p_bh",
                             "sig", "sig_unc", "sig_bh"], table)}


def agreement():
    """Questions that one model alone gets right or wrong, and Cohen's kappa between the models."""
    unique, pooled, per_benchmark = [], [], []
    for b in BENCHMARKS:
        if b.metric == "f1":
            continue
        M = matrix(b.name)[0] > .5
        for i, m in enumerate(LM):
            others = np.delete(M, i, 0)
            unique.append([b.name, b.family, m, M.shape[1], int((M[i] & ~others.any(0)).sum()),
                           int((~M[i] & others.all(0)).sum())])
        if b.family != "en":
            per_benchmark += [[b.name, m, M.shape[1], st.kappa(M[0], M[i])] for i, m in enumerate(PEERS, 1)]
            if b.metric != "exact_match":
                pooled.append(M)
    M, table = np.concatenate(pooled, 1), []
    for i, a in enumerate(LM):
        for j, b in enumerate(LM):
            x, y = M[i], M[j]
            jaccard = float((~x & ~y).sum() / max(1, (~x | ~y).sum()))
            table.append([a, b, M.shape[1], st.kappa(x, y), jaccard, float((x == y).mean())])
    return {"unique_items": (["benchmark", "family", "model", "n", "only_this_right", "only_this_wrong"], unique),
            "item_agreement": (["model_a", "model_b", "n_items", "kappa", "error_jaccard", "agreement"], table),
            "kappa_by_benchmark": (["benchmark", "peer", "n", "kappa_with_bilge"], per_benchmark)}


def subjects():
    out = {}
    for name, file, column, prefix in (("TurkishMMLU", "turkishmmlu_subjects", "subject", "turkishmmlu_"),
                                       ("TurBLiMP", "turblimp", "phenomenon", "turblimp_")):
        table = []
        for m in LM:
            groups = defaultdict(list)
            for (task, _), x in scores(m, name).items():
                groups[task[len(prefix):]].append(x)
            table += [[m, t, len(groups[t]), 100 * float(np.mean(groups[t]))] for t in sorted(groups)]
        out[file] = (["model", column, "n", "acc"], table)
    return out


def culture_labels():
    """Global-MMLU-tr questions that its authors labelled culturally sensitive (CS) or culturally agnostic (CA)."""
    label = np.array([r["culture_label"] for r in items("global_mmlu_tr")])
    V, table = matrix("Global-MMLU-tr")[0], []
    for i, m in enumerate(LM):
        for key, text in (("CA", "culturally_agnostic"), ("CS", "culturally_sensitive"), ("-", "unlabelled")):
            table.append([m, text, int((label == key).sum()), 100 * float(V[i][label == key].mean())])
        table.append([m, "all", len(label), 100 * float(V[i].mean())])
    agnostic, sensitive, rng = V[:, label == "CA"], V[:, label == "CS"], np.random.default_rng(0)
    draw_a = rng.integers(0, agnostic.shape[1], (st.RESAMPLES, agnostic.shape[1]))
    draw_s = rng.integers(0, sensitive.shape[1], (st.RESAMPLES, sensitive.shape[1]))
    boot = [100 * (sensitive[i][draw_s].mean(1) - agnostic[i][draw_a].mean(1)) for i in range(len(LM))]
    gap = 100 * (sensitive.mean(1) - agnostic.mean(1))
    gaps = [[m, float(gap[i]), *st.percentiles(boot[i]), float(gap[0] - gap[i]), *st.percentiles(boot[0] - boot[i])]
            for i, m in enumerate(LM)]
    return {"gmmlu_culture": (["model", "split", "n", "acc"], table),
            "gmmlu_culture_gap": (["model", "gap", "lo", "hi", "bilge_minus", "d_lo", "d_hi"], gaps)}


PAIRS = [("Global-MMLU-tr", "MMLU"), ("ARC-TR*", "ARC-C"), ("PIQA-TR*", "PIQA"), ("GSM8K-TR*", "GSM8K")]


def subject(task):
    return re.sub("^(global_mmlu_full_tr_|mmlu_)", "", task) if "mmlu" in task else ""


def matched_questions(turkish, english):
    """[(Turkish question, English question)] as (task, doc_id); both sets contain the same questions.

    The publisher changed the order of ARC-TR and GSM8K-TR; english_doc_id is the position in the English set.
    """
    other = {(subject(r["task"]), int(r["doc_id"])): (r["task"], int(r["doc_id"])) for r in items(BY_NAME[english].slug)}
    pairs = [((r["task"], int(r["doc_id"])), other[(subject(r["task"]), int(r.get("english_doc_id", r["doc_id"])))])
             for r in items(BY_NAME[turkish].slug)]
    assert len(pairs) == len(other) == len({e for _, e in pairs})
    return pairs


def turkish_english_pairs():
    """Mean Turkish minus English score; the pairs of corresponding questions are resampled."""
    table = [[m, t, e, score(m, t), score(m, e), score(m, t) - score(m, e)] for m in LM for t, e in PAIRS]
    intervals = []
    for m in LM:
        samples, points = [], []
        for t, e in PAIRS:
            x = np.array([[scores(m, t)[i], scores(m, e)[j]] for i, j in matched_questions(t, e)])
            d, rng = 100 * (x[:, 0] - x[:, 1]), np.random.default_rng(1)
            samples.append(np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(st.RESAMPLES)]))
            points.append(d.mean())
            only_tr, only_en = int((d > 0).sum()), int((d < 0).sum())
            intervals.append([m, t, float(d.mean()), *st.percentiles(samples[-1]), int(x.all(1).sum()), only_tr, only_en,
                              int((~x.astype(bool)).all(1).sum()), st.mcnemar(x[:, 0], x[:, 1])])
        for label, keep in (("mean", lambda t: True), ("mean without PIQA", lambda t: t != "PIQA-TR*"),
                            ("mean without GSM8K", lambda t: t != "GSM8K-TR*")):
            chosen = [i for i, (t, _) in enumerate(PAIRS) if keep(t)]
            intervals.append([m, label, float(np.mean([points[i] for i in chosen])),
                              *st.percentiles(np.mean([samples[i] for i in chosen], 0)), "", "", "", "", ""])
    return {"tr_en_pairs": (["model", "tr", "en", "tr_score", "en_score", "diff"], table),
            "tr_en_ci": (["model", "pair", "diff", "lo", "hi", "both_right", "only_tr_right", "only_en_right",
                          "both_wrong", "p"], intervals)}


def passage_intervals():
    """Paired differences when whole passages are resampled instead of single questions."""
    table = []
    for name in ("Belebele-tr", "XQuAD-tr F1"):
        passage = [r["passage"] for r in items(BY_NAME[name].slug)]
        order = {p: i for i, p in enumerate(dict.fromkeys(passage))}
        index, M = np.array([order[p] for p in passage]), matrix(name)[0]
        size = np.bincount(index)
        for i, m in enumerate(PEERS, 1):
            total = np.bincount(index, weights=M[0] - M[i])
            draw = np.random.default_rng(0).integers(0, len(size), (st.RESAMPLES, len(size)))
            sample = total[draw].sum(1) / size[draw].sum(1)
            table.append([name, m, len(size), 100 * float(total.sum() / size.sum()),
                          *[100 * v for v in st.percentiles(sample)]])
    return {"paired_diff_passages": (["benchmark", "peer", "passages", "diff", "lo", "hi"], table)}


def turblimp_length():
    """TurBLiMP on pairs of equal token length and with the mean log-likelihood per token."""
    data = {}
    for m in LM:
        rs = results(m, "turblimp")
        tokens = np.array([ints(r["option_tokens"]) for r in rs])
        ll = np.array([floats(r["log_likelihoods"]) for r in rs])
        per_token = (ll[:, 0] / tokens[:, 0] > ll[:, 1] / tokens[:, 1]).astype(float)
        data[m] = np.array([float(r["acc"]) for r in rs]), tokens, per_token
    task = np.array([r["task"] for r in items("turblimp")])
    equal = {m: data[m][1][:, 0] == data[m][1][:, 1] for m in LM}
    own, common = equal[BILGE], np.all([equal[m] for m in LM], 0)
    table = [[m, score(m, "TurBLiMP"), 100 * float(data[m][0][own].mean()), int(own.sum()),
              100 * float(data[m][0][common].mean()), int(common.sum()),
              100 * float(np.mean([data[m][2][task == t].mean() for t in sorted(set(task))]))] for m in LM]
    return {"turblimp_length": (["model", "sum_ll", "equal_bilge", "n_equal_bilge", "equal_all", "n_equal_all",
                                 "mean_ll"], table)}


SIX = ["argument_structure_transitive", "argument_structure_ditransitive", "nominalization", "anaphor_agreement",
       "subject_agreement", "relative_clauses"]


def turblimp_balanced():
    """TurBLiMP with suffix preferences balanced.

    Pairs that differ in one word are grouped by their two endings (vowels and alternating consonants reduced to
    classes). Each ordered combination of endings is matched with its reverse, so a model that always prefers one
    suffix scores 50%.
    """
    V, cells, groups = matrix("TurBLiMP")[0], {t: [] for t in SIX}, defaultdict(list)
    for i, r in enumerate(items("turblimp")):
        t = r["task"][len("turblimp_"):]
        if t in SIX and (r["ending_good"] or r["ending_bad"]):
            groups[(t, r["ending_good"], r["ending_bad"])].append(i)
    for (t, a, b), v in groups.items():
        if a < b and (t, b, a) in groups:
            cells[t].append((V[:, v], V[:, groups[(t, b, a)]]))

    def estimate(rng=None):
        out = []
        for t in SIX:
            total, weight = np.zeros(len(LM)), 0
            for a, b in cells[t]:
                k = min(a.shape[1], b.shape[1])
                if rng is not None:
                    a = a[:, rng.integers(0, a.shape[1], a.shape[1])]
                    b = b[:, rng.integers(0, b.shape[1], b.shape[1])]
                total, weight = total + k * (a.mean(1) + b.mean(1)), weight + 2 * k
            out.append(100 * total / weight)
        return np.array(out)

    point, rng = estimate(), np.random.default_rng(0)
    boot = np.array([estimate(rng).mean(0) for _ in range(st.RESAMPLES * 2 // 5)])
    table = []
    for j, m in enumerate(LM):
        table += [[m, t, float(point[i, j]), "", "", "", "", ""] for i, t in enumerate(SIX)]
        table.append([m, "mean of six", float(point[:, j].mean()), *st.percentiles(boot[:, j]),
                      float(point[:, 0].mean() - point[:, j].mean()), *st.percentiles(boot[:, 0] - boot[:, j])])
    return {"turblimp_balanced": (["model", "phenomenon", "acc", "lo", "hi", "bilge_minus", "d_lo", "d_hi"], table)}


SETTINGS = [("include_0", "include_tr", "acc"), ("include_fix0", "include_tr_corrected_0shot", "acc"),
            ("include_fix5", "include_tr_corrected_5shot", "acc"), ("hs", "hellaswag_tr", "acc_norm"),
            ("hs_fix", "hellaswag_tr_section_marks", "acc_norm"), ("xnli_val", "xnli_tr", "acc"),
            ("xnli_test", "xnli_tr_test", "acc"), ("gsmtr_384", "gsm8k_tr", "correct"),
            ("gsmtr_768", "gsm8k_tr_768_tokens", "correct"), ("gsmen_256", "gsm8k", "correct"),
            ("gsmen_768", "gsm8k_768_tokens", "correct"), ("gsmtr_flex", "gsm8k_tr", "correct_flexible"),
            ("xquad_em", "xquad_tr", "exact_match"), ("xquad_f1", "xquad_tr", "f1"),
            ("xquad_f1tr", "xquad_tr", "f1_turkish_i")]


def sensitivity():
    """Single benchmarks under other prompts, splits and generation lengths."""
    return {"sensitivity": (["model"] + [s[0] for s in SETTINGS],
                            [[m] + [mean_of(m, slug, column) for _, slug, column in SETTINGS] for m in LM])}


def calibration():
    """Expected calibration error and Brier score from the softmax over the options."""
    bins, summary = [], []
    for name in ("Belebele-tr", "TurkishMMLU"):
        slug = BY_NAME[name].slug
        gold = [int(r["gold"]) for r in items(slug)]
        for m in LM:
            confidence, brier = [], []
            for r, g in zip(results(m, slug), gold):
                ll = np.array(floats(r["log_likelihoods"]))
                p = np.exp(ll - ll.max())
                p /= p.sum()
                confidence.append(p.max())
                brier.append(((p - np.eye(len(p))[g]) ** 2).sum())
            confidence, correct = np.array(confidence), np.array(list(scores(m, name).values()))
            index, n = np.clip(np.ceil(confidence * 10).astype(int) - 1, 0, 9), len(confidence)

            def error(w):
                return 100 * sum(abs((w * (index == b) * (confidence - correct)).sum()) for b in range(10)) / w.sum()

            rng = np.random.default_rng(0)
            boot = [error(np.bincount(rng.integers(0, n, n), minlength=n)) for _ in range(st.RESAMPLES)]
            summary.append([m, name, n, 100 * float(correct.mean()), 100 * float(confidence.mean()),
                            float(error(np.ones(n))), float(np.mean(brier)), *st.percentiles(boot)])
            for b in range(10):
                q = index == b
                mean = [float(confidence[q].mean()), float(correct[q].mean())] if q.any() else ["", ""]
                bins.append([m, name, b, b / 10, (b + 1) / 10, int(q.sum()), *mean])
    return {"calib_bins": (["model", "task", "bin", "lo", "hi", "count", "conf", "acc"], bins),
            "calib_summary": (["model", "task", "n", "acc", "mean_conf", "ece", "brier", "ece_lo", "ece_hi"], summary)}


PRECISION = ["TurkishMMLU", "Belebele-tr", "Global-MMLU-tr", "INCLUDE-tr", "XNLI-tr", "XCOPA-tr", "GlobalPIQA-tr",
             "PIQA-TR*", "TurBLiMP"]


def precision():
    """Accuracy under bf16 and float32 and ties between the two best options under bf16 (means over questions)."""
    table = []
    for m in LM:
        low = {(r["task"], int(r["doc_id"])): r for r in rows(RESULTS / "precision_bf16" / (m + ".csv.gz"))}
        for name in PRECISION:
            high, ties = scores(m, name, "acc"), []
            for k in high:
                top = sorted(floats(low[k]["log_likelihoods"]))[::-1]
                ties.append(top[0] == top[1])
            a, b = np.array([float(low[k]["acc"]) for k in high]), np.array(list(high.values()))
            table.append([m, name, 100 * float(np.mean(ties)), 100 * float(a.mean()), 100 * float(b.mean()),
                          100 * float(b.mean() - a.mean()), int((a != b).sum()), len(high)])
    scale = [[r["model"], float(r["mean_max_logit"]), float(r["max_logit"]), float(r["bf16_spacing"])]
             for r in rows(RESULTS / "precision_bf16" / "logit_scale.csv")]
    return {"precision": (["model", "task", "tie_pct", "acc_bf16", "acc_fp32", "delta", "items_changed", "n"], table),
            "logit_scale": (["model", "mean_max_logit", "max_logit", "bf16_spacing"], scale)}


def reproduction():
    """Scores of the model card next to our scores, and the effect of the repetition penalty on GSM8K-TR."""
    card, table = load_json(CONFIGS / "model_card_scores.json")["scores"], []
    for b in TURKISH:
        if b.family == "tr_bilgem":
            columns = ("correct", "correct_flexible") if b.metric == "exact_match" else ("acc", "acc_norm")
            table.append([b.name.rstrip("*"), card[BILGE][b.name]] + [mean_of(BILGE, b.slug, c) for c in columns])
    penalty = [[label, mean_of(BILGE, slug, "correct"), mean_of(BILGE, slug, "correct_flexible"), len(results(BILGE, slug))]
               for label, slug in (("model card (repetition_penalty 1.1)", "gsm8k_tr_repetition_penalty_1.1"),
                                   ("neutral (repetition_penalty 1.0)", "gsm8k_tr"))]
    return {"reproduction": (["set", "publisher", "ours_acc_or_strict", "ours_accnorm_or_flex"], sorted(table)),
            "repetition_penalty": (["setting", "gsm8k_tr_strict", "gsm8k_tr_flex", "n"], penalty)}


def shared_questions():
    """INCLUDE-tr with and without the 129 test questions that also occur in TurkishMMLU."""
    overlap = [r for r in rows(RESULTS / "items" / "include_tr_shared_with_turkishmmlu.csv") if r["split"] == "test"]
    shared = left_out()
    other_key = {int(r["index"]): int(r["tmmlu_key_in_include_options"]) for r in overlap
                 if r["tmmlu_key_in_include_options"] != ""}
    table = []
    for label, slug in (("released_0", "include_tr"), ("corrected_0", "include_tr_corrected_0shot"),
                        ("corrected_5", "include_tr_corrected_5shot")):
        index = [int(r["test_index"]) for r in items(slug)]
        for m in LM:
            rs = dict(zip(index, results(m, slug)))
            part = [[i for i in sorted(rs) if keep(i)] for keep in
                    (lambda i: True, lambda i: i not in shared, lambda i: i in shared)]
            table.append([label, m] + [100 * float(np.mean([float(rs[i]["acc"]) for i in p])) for p in part]
                         + [100 * float(np.mean([int(rs[i]["prediction"]) == k for i, k in other_key.items()]))])
    return {"include_clean": (["setting", "model", "all_548", "not_shared_419", "shared_129_include_key",
                               "shared_92_tmmlu_key"], table)}


def average_variants(tables):
    """The Turkish average under other scoring choices."""
    plain = {(r[2], r[0]): r[3] for r in tables["acc_variants"][1] if r[1] == "acc"}
    letters = defaultdict(list)
    for r in tables["prompt_templates"][1]:
        if r[1] == "ARC-TR" and r[2] == "s3":
            letters[r[0]].append(r[4])
    per_token = {r[0]: r[6] for r in tables["turblimp_length"][1]}
    complete = {r[1]: r[2] for r in tables["include_clean"][1] if r[0] == "released_0"}
    low = {(r[0], r[1]): r[3] for r in tables["precision"][1]}
    copa, key = {}, [(int(r["gold"]), np.array(ints(r["option_bytes"]), float)) for r in items("xcopa_tr")]
    for m in LM:
        copa[m] = 100 * float(np.mean([int(np.argmax(np.array(floats(r["log_likelihoods"])) / size)) == gold
                                       for r, (gold, size) in zip(results(m, "xcopa_tr"), key)]))
    by_accuracy = {b.name for b in TURKISH if b.metric == "acc"}

    def mean(change=lambda m, b: None, keep=lambda b: True):
        out = []
        for m in LM:
            values = [(change(m, b.name), score(m, b.name)) for b in TURKISH if keep(b)]
            out.append(float(np.mean([y if x is None else x for x, y in values])))
        return out

    def use_plain(m, b):
        return plain.get((m, b))

    def use_letters(m, b):
        return float(np.mean(letters[m])) if b == "ARC-TR*" else None

    def publisher(b):
        return b.family == "tr_bilgem"

    out = [("main", mean()),
           ("ARC letters", mean(use_letters)),
           ("plain acc for 4 normalized", mean(use_plain)),
           ("xcopa norm", mean(lambda m, b: copa[m] if b == "XCOPA-tr" else None)),
           ("turblimp per token", mean(lambda m, b: per_token[m] if b == "TurBLiMP" else None)),
           ("without turblimp", mean(keep=lambda b: b.name != "TurBLiMP")),
           ("without gsm", mean(keep=lambda b: b.name != "GSM8K-TR*")),
           ("without publisher", mean(keep=lambda b: not publisher(b))),
           ("include all", mean(lambda m, b: complete[m] if b == "INCLUDE-tr" else None)),
           ("bf16", mean(lambda m, b: low[(m, b)] if b in by_accuracy else None)),
           ("pub main", mean(keep=publisher)),
           ("pub plain", mean(use_plain, publisher)),
           ("pub letters", mean(use_letters, publisher))]
    return {"average_variants": (["variant"] + LM + ["bilge_rank"],
                                 [[name, *v, 1 + sum(x > v[0] for x in v)] for name, v in out])}


def tables():
    out = {}
    for step in (main_scores, rank_intervals, paired_differences, agreement, subjects, culture_labels,
                 turkish_english_pairs, passage_intervals, turblimp_length, turblimp_balanced, sensitivity, calibration,
                 precision, reproduction, shared_questions):
        out.update(step())
    return out
