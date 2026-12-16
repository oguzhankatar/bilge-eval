"""ASCII text, prompt templates, needle in a haystack, invented roots, entities, culture questions, changed problems."""
from collections import defaultdict

import numpy as np

from . import stats as st
from .data import BILGE, LM, PEERS, PROBES, RESULTS, load_json, load_jsonl, rows

HERE = RESULTS / "probes"
ASCII_TASKS = [("Belebele-tr", "belebele"), ("TurkishMMLU", "turkishmmlu"), ("XNLI-tr", "xnli"), ("XCOPA-tr", "xcopa")]
NEEDLE_MODELS = ["bilge_9b_base", "qwen35_9b_base", "qwen3_8b_base", "llama31_8b"]
NEEDLE_LENGTHS = [4000, 8000, 16000, 24000, 32000, 39000]
ROOTS = ["harmonic_nonce", "disharmonic_nonce", "real"]


def ascii_text():
    """Accuracy when the Turkish letters of question and options are replaced by their ASCII counterparts."""
    table, change = [], {}
    for m in LM:
        rs = rows(HERE / "ascii" / (m + ".csv.gz"))
        for task, prefix in ASCII_TASKS:
            pick = sorted((r for r in rs if r["task"].startswith(prefix)), key=lambda r: (r["task"], int(r["doc_id"])))
            x, y = (np.array([float(r[c]) for r in pick]) for c in ("correct", "correct_ascii"))
            change[(m, task)] = y - x
            table.append([m, task, len(x), 100 * float(x.mean()), 100 * float(y.mean()),
                          *[100 * v for v in st.bootstrap_mean(y - x)], st.mcnemar(x, y)])
    compare = [[task, m, *[100 * v for v in st.bootstrap_mean(change[(BILGE, task)] - change[(m, task)])]]
               for task, _ in ASCII_TASKS for m in PEERS]
    return {"ascii_lm": (["model", "task", "n", "clean", "ascii", "delta", "lo", "hi", "p"], table),
            "ascii_lm_vs_peers": (["task", "peer", "bilge_minus", "lo", "hi"], compare)}


def prompt_templates():
    table = []
    for m in LM:
        groups = defaultdict(list)
        for r in rows(HERE / "prompt_templates" / (m + ".csv.gz")):
            key = r["benchmark"], r["template"], int(r["seed"]), int(r["shots"])
            groups[key].append((float(r["acc_norm"]), float(r["acc"])))
        for (b, t, seed, shots), v in groups.items():
            normalised, plain = 100 * np.mean(v, 0)
            table.append([m, "ARC-TR" if b == "arc_tr" else "Belebele-tr", t, seed, float(normalised), shots, float(plain)])
    return {"prompt_templates_all": (["model", "task", "template", "seed", "acc_norm", "shots", "acc"], table),
            "prompt_templates": (["model", "task", "template", "seed", "acc"], [r[:5] for r in table if r[5] == 5])}


def needle():
    """One fact hidden in a long Turkish text: 3 facts x 10 positions at each length."""
    rs, table = rows(HERE / "needle.csv.gz"), []
    single = [[r["model"], int(r["length"]), float(r["depth"]), r["needle"], int(r["found"] or 0), r["tokens"], r["words"],
               r["status"]] for r in rs if r["depth"] != ""]
    for m in NEEDLE_MODELS:
        own = [r for r in rs if r["model"] == m]
        limit = int(own[0]["max_context"])
        for n in NEEDLE_LENGTHS:
            q = [r for r in own if int(r["length"]) == n and r["status"] == "ok"]
            if not q:
                table.append([m, limit, n, "", "", 0, "", "", "", "", ""])
                continue
            k, words, tokens = (sum(int(r[c]) for r in q) for c in ("found", "words", "tokens"))
            table.append([m, limit, n, 100 * k / len(q), words / len(q), 1, tokens / len(q), k, len(q), *st.wilson(k, len(q))])
    return {"needle_items": (["model", "length", "depth", "needle", "found", "tokens", "words", "status"], single),
            "needle_summary": (["model", "max_context", "length", "found_pct", "mean_words", "supported", "mean_tokens",
                                "found", "n", "lo", "hi"], table)}


def invented_roots():
    """Sentence pairs with the right and the wrong suffix form; the right one should be more probable."""
    pairs, table, compare, base = rows(PROBES / "invented_roots.csv"), [], [], {}
    for m in LM:
        groups = defaultdict(list)
        for p, r in zip(pairs, rows(HERE / "invented_roots" / (m + ".csv.gz"))):
            assert p["pair"] == r["pair"]
            hit = float(r["log_probability_correct"]) > float(r["log_probability_incorrect"])
            groups[(p["group"], p["contrast"])].append(hit)
            groups[(p["group"], "all")].append(hit)
        table += [[m, g, c, len(v), 100 * float(np.mean(v)), *st.wilson(sum(v), len(v))] for (g, c), v in groups.items()]
        for g in ROOTS:
            if m == BILGE:
                base[g] = groups[(g, "all")]
            else:
                compare.append([g, m, st.mcnemar(base[g], groups[(g, "all")])])
    return {"invented_roots": (["model", "root", "phenomenon", "n", "acc", "lo", "hi"], table),
            "invented_roots_mcnemar": (["root", "peer", "p_exact"], compare)}


def entities():
    """How often a model describes an invented entity and how often it says it does not know a real one."""
    rs, table, compare = rows(HERE / "entities.csv.gz"), [], []

    def pick(m, prompt, real):
        return [r for r in rs if r["model"] == m and r["prompt"] == prompt and r["real"] == real]

    for m in LM:
        for p in "ABC":
            invented, real = pick(m, p, "0"), pick(m, p, "1")
            n, k = len(invented), len(real)
            described, declined = sum(r["declined"] == "0" for r in invented), sum(r["declined"] == "1" for r in real)
            table.append([m, p, described, n, 100 * described / n, *st.wilson(described, n), declined, k, 100 * declined / k,
                          *st.wilson(declined, k), 50 * ((n - described) / n + (k - declined) / k),
                          sum(r["copies_example"] == "1" for r in invented + real)])
    for p in "ABC":
        a = [int(r["declined"] == "0") for r in pick(BILGE, p, "0")]
        for m in PEERS:
            b = [int(r["declined"] == "0") for r in pick(m, p, "0")]
            compare.append([p, m, sum(a), sum(b), len(a), st.mcnemar(a, b)])
    return {"entities": (["model", "prompt", "described", "n_invented", "described_pct", "n_lo", "n_hi", "declined",
                          "n_real", "declined_pct", "d_lo", "d_hi", "balanced", "copies"], table),
            "entities_mcnemar": (["prompt", "peer", "bilge_described", "peer_described", "n", "p_exact"], compare)}


def culture_questions():
    question = {q["id"]: q["question"] for q in load_json(PROBES / "culture_questions.json")}
    table = [[int(r["question"]), question[int(r["question"])], r["model"], int(r["correct"]), r["answer"], r["category"]]
             for r in rows(HERE / "culture_questions.csv")]
    return {"culture_questions": (["item", "question", "model", "correct", "answer", "category"], table)}


def changed_problems():
    """The same 160 problems with the original and with changed numbers."""
    problems = load_jsonl(PROBES / "changed_problems" / "original.jsonl")
    keep, table = [p["doc_id"] for p in problems if p["included"]], []
    for m in LM:
        v = {(r["problems"], int(r["doc_id"])): int(r["correct"]) for r in rows(HERE / "changed_problems" / (m + ".csv.gz"))}
        x, y = (np.array([v[(k, i)] for i in keep]) > .5 for k in ("original", "changed"))
        table.append([m, len(keep), 100 * float(x.mean()), 100 * float(y.mean()),
                      *[100 * d for d in st.bootstrap_mean(y.astype(float) - x)], int((x & y).sum()), int((x & ~y).sum()),
                      int((~x & y).sum()), int((~x & ~y).sum()), st.mcnemar(x, y)])
    return {"changed_problems": (["model", "n", "original", "changed", "diff", "lo", "hi", "both_right", "original_only",
                                  "changed_only", "both_wrong", "p"], table)}


def tables():
    out = {}
    for step in (ascii_text, prompt_templates, needle, invented_roots, entities, culture_questions, changed_problems):
        out.update(step())
    return out
