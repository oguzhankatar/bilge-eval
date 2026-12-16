"""Check the published results from the ground up.

    python verify.py            all checks, about one minute
    python verify.py --quick    without recomputing the tables, about 15 seconds

Only numpy and scipy are needed; no model is run and nothing is downloaded. Every check prints PASS or FAIL, and the
exit code is 0 only if all of them pass.
"""
import argparse
import csv
import hashlib
import math
import sys
import time

from analysis import build_tables, latex_tables
from analysis.data import BENCHMARKS, BILGE, BY_NAME, LM, PROBES, RESULTS, ROOT, floats, ints, items, load_json, \
    load_jsonl, results, rows, scores
from analysis.language_models import PAIRS, matched_questions
from evaluation import scoring, turkish_suffixes
from evaluation.changed_answers import changed_answer

ADDITIONAL = ["include_tr_corrected_0shot", "include_tr_corrected_5shot", "hellaswag_tr_section_marks",
              "xnli_tr_test", "gsm8k_tr_768_tokens", "gsm8k_768_tokens"]
QUESTIONS = 73030  # answered by every model
SCORED = 72901  # without the 129 questions of INCLUDE-tr that also occur in TurkishMMLU
failures = 0


def check(name, errors, detail=""):
    """errors: number of differences, or a list that describes them."""
    global failures
    count = len(errors) if isinstance(errors, list) else errors
    failures += count > 0
    print("[%s] %-46s %s" % ("FAIL" if count else "PASS", name, detail if not count else "%d differences" % count))
    for e in (errors if isinstance(errors, list) else [])[:5]:
        print("       ", e)
    sys.stdout.flush()


def section(title):
    print("\n" + title)


def checksums():
    wrong, n = [], 0
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path, n = ROOT / name, n + 1
        if not path.exists():
            wrong.append("missing: " + name)
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            wrong.append("changed: " + name)
    check("SHA-256 of every data file", wrong, "%d files" % n)


def question_counts():
    wrong = []
    for m in LM:
        n = sum(len(results(m, b.slug)) for b in BENCHMARKS)
        if n != QUESTIONS:
            wrong.append("%s: %d questions" % (m, n))
        for b in BENCHMARKS:
            if [(r["task"], r["doc_id"]) for r in results(m, b.slug)] != \
                    [(r["task"], r["doc_id"]) for r in items(b.slug)]:
                wrong.append("%s, %s: other questions than in results/items" % (m, b.name))
    check("same questions for every model", wrong, "%d models x %d questions" % (len(LM), QUESTIONS))


def matched_sets():
    """Corresponding questions of the Turkish and English sets have the same correct answer."""
    wrong, n = [], 0
    for turkish, english in PAIRS:
        a, b = ({(r["task"], int(r["doc_id"])): r["gold"] for r in items(BY_NAME[x].slug)} for x in (turkish, english))
        pairs = matched_questions(turkish, english)
        bad = sum(a[i] != b[j] and not scoring.same_number(a[i], b[j]) for i, j in pairs)
        n += len(pairs)
        if bad:
            wrong.append("%s: %d answers" % (turkish, bad))
    check("Turkish and English questions matched", wrong, "{:,} pairs".format(n))
    wrong = [m for m in LM if sum(len(scores(m, b.name)) for b in BENCHMARKS) != SCORED]
    check("questions in the main analysis", wrong, "{:,} per model".format(SCORED))


def score_errors(slug, key, r):
    """Compare the stored scores of one answer with the scores worked out from the raw model output."""
    if "log_likelihoods" in r:
        ll = floats(r["log_likelihoods"])
        wrong = scoring.prediction(ll) != int(r["prediction"])
        if slug == "truthfulqa_mc2":
            return wrong or abs(scoring.probability_of_true_options(ll, ints(key["gold"])) - float(r["acc"])) > 1e-6
        wrong |= scoring.accuracy(ll, int(key["gold"])) != int(r["acc"])
        if "acc_norm" in r:
            wrong |= scoring.normalized_accuracy(ll, ints(key["option_chars"]), int(key["gold"])) != int(r["acc_norm"])
        return wrong
    text = r["response"]
    if "f1" in r:
        return abs(scoring.token_f1(key["answer"], text) - float(r["f1"])) > 1e-8 or \
            scoring.exact_match(key["answer"], text) != int(r["exact_match"]) or \
            abs(scoring.token_f1(key["answer"], text, scoring.normalize_turkish_answer) - float(r["f1_turkish_i"])) > 1e-8
    return scoring.same_number(scoring.strict_number(text), key["gold"]) != int(r["correct"]) or \
        scoring.same_number(scoring.flexible_number(text), key["gold"]) != int(r["correct_flexible"])


def rescoring():
    for label, slugs in (("20 benchmarks scored again", [b.slug for b in BENCHMARKS]),
                         ("additional settings scored again", ADDITIONAL)):
        wrong, n = [], 0
        for slug in slugs:
            for m in LM:
                bad = sum(bool(score_errors(slug, k, r)) for k, r in zip(items(slug), results(m, slug)))
                n += len(items(slug))
                if bad:
                    wrong.append("%s, %s: %d answers" % (m, slug, bad))
        check(label, wrong, "{:,} answers".format(n))
    name = "gsm8k_tr_repetition_penalty_1.1"
    check("repetition penalty scored again", sum(bool(score_errors(name, k, r)) for k, r in
                                                 zip(items("gsm8k_tr"), results(BILGE, name))), "1,319 answers")


def probe_sets():
    stored = [(r["word"], r["root"], r["suffixes"], r["segmentation"], r["boundaries"])
              for r in rows(PROBES / "suffixed_words.csv")]
    built = [(w, root, names, "|".join(parts), " ".join(map(str, cuts)))
             for w, root, names, parts, cuts in turkish_suffixes.suffixed_words()]
    check("suffixed words follow from the rules", int(stored != built), "%d words" % len(stored))
    pairs = [(r["root"], r["group"], r["contrast"], r["correct"], r["incorrect"])
             for r in rows(PROBES / "invented_roots.csv")]
    roots = list(dict.fromkeys(p[:2] for p in pairs))
    built = [(root, group, *x) for root, group in roots for x in turkish_suffixes.minimal_pairs(root)]
    check("sentence pairs follow from the rules", int(pairs != built), "%d roots, %d pairs" % (len(roots), len(pairs)))
    original, changed = (load_jsonl(PROBES / "changed_problems" / (k + ".jsonl")) for k in ("original", "changed"))
    wrong = [a["doc_id"] for a, b in zip(original, changed) if a["included"] and
             abs(changed_answer(a["question"], a["answer"], b["question"]) - float(b["answer"].split()[-1])) > 1e-6]
    check("answers of the changed problems", wrong, "%d problems" % sum(a["included"] for a in original))


def probe_results():
    gold = {k: [p["answer"] for p in load_jsonl(PROBES / "changed_problems" / (k + ".jsonl"))]
            for k in ("original", "changed")}
    wrong = n = 0
    for m in LM:
        for r in rows(RESULTS / "probes" / "changed_problems" / (m + ".csv.gz")):
            target = gold[r["problems"]][int(r["doc_id"])].split("#### ")[-1]
            wrong += scoring.same_number(scoring.strict_number(r["response"]), target) != int(r["correct"])
            n += 1
    check("changed problems scored again", wrong, "{:,} answers".format(n))
    answers = rows(RESULTS / "probes" / "entities.csv.gz")
    check("declined entities", sum(scoring.declines(r["answer"]) != bool(int(r["declined"])) for r in answers),
          "{:,} answers".format(len(answers)))
    accepted = {q["id"]: q["accepted"] for q in load_json(PROBES / "culture_questions.json")}
    answers = rows(RESULTS / "probes" / "culture_questions.csv")
    check("cultural questions against the key", sum(scoring.contains_any(r["answer"], accepted[int(r["question"])])
                                                    != bool(int(r["matches_key"])) for r in answers),
          "%d answers" % len(answers))
    wrong = n = 0
    for m in LM:
        for r in rows(RESULTS / "text_familiarity" / "continuation" / (m + ".csv.gz")):
            wrong += scoring.shares_word_sequence(r["reference"], r["generated"]) != bool(int(r["any_8_words"])) or \
                scoring.matched_prefix_words(r["reference"], r["generated"]) != int(r["matched_prefix_words"])
            n += 1
    check("continuations compared again", wrong, "{:,} texts".format(n))
    answers = rows(RESULTS / "translations" / "pronouns.csv")
    check("pronouns of the translations", sum(scoring.english_pronoun(r["translation"]) != r["pronoun"]
                                              for r in answers), "%d translations" % len(answers))


def same(a, b):
    if a == b:
        return True
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-6)
    except ValueError:
        return False


def tables():
    start, wrong, cells = time.time(), [], 0
    computed = build_tables.compute()
    for name, (header, table) in computed.items():
        with open(RESULTS / "tables" / (name + ".csv"), encoding="utf-8", newline="") as f:
            stored = list(csv.reader(f))
        new = [list(map(str, header))] + [[build_tables.as_text(v) for v in row] for row in table]
        cells += sum(map(len, new))
        if len(new) != len(stored) or any(len(x) != len(y) or not all(map(same, x, y)) for x, y in zip(new, stored)):
            wrong.append(name)
    stored = {p.stem for p in (RESULTS / "tables").glob("*.csv")}
    wrong += ["not computed: " + n for n in sorted(stored - set(computed))]
    check("tables computed from the results", wrong,
          "{} tables, {:,} cells, {:.0f} s".format(len(computed), cells, time.time() - start))
    wrong = [n for n, text in latex_tables.build().items()
             if (RESULTS / "tables" / "latex" / n).read_text(encoding="utf-8") != text]
    check("LaTeX tables", wrong, "%d tables" % len(latex_tables.build()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="do not recompute the tables")
    quick = parser.parse_args().quick
    section("Files")
    checksums()
    question_counts()
    matched_sets()
    section("Scores from the raw model output")
    rescoring()
    section("Probe sets")
    probe_sets()
    section("Probe results")
    probe_results()
    if not quick:
        section("Statistics")
        tables()
    print("\n" + ("All checks passed." if not failures else "%d checks failed." % failures))
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
