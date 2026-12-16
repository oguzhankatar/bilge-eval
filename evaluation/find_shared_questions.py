"""Questions of INCLUDE-tr that also occur in TurkishMMLU, with the answer keys of both sets.

    python -m evaluation.find_shared_questions

Two questions are the same when their letters and digits agree. "shift" is the position of the INCLUDE-tr answer
among the TurkishMMLU options minus the TurkishMMLU key: 0 if both sets mark the same option.
Output: <out>/items/include_tr_shared_with_turkishmmlu.csv
"""
import re
from collections import defaultdict

from .common import arguments, dataset, write_csv


def letters(text):
    return re.sub(r"\W+", "", text.replace("İ", "i").lower())


def shared_questions(include, turkishmmlu):
    """Rows of the output file; include is {split: questions}, turkishmmlu a list of questions."""
    known, out = defaultdict(list), []
    for t in turkishmmlu:
        known[letters(t["question"])].append(t)
    for split, questions in include.items():
        for index, q in enumerate(questions):
            options, best = [letters(q["option_" + x]) for x in "abcd"], None
            for t in known.get(letters(q["question"]), ()):
                choices = [letters(x) for x in t["choices"]]
                same = len(set(choices) & set(options))
                if best is None or same > best[0]:
                    best = same, t, choices
            if best is None:
                continue
            _, t, choices = best
            answer, key = options[q["answer"]], choices[t["answer"]]
            out.append([split, index, q["subject"], t["subject"], q["answer"], t["answer"],
                        choices.index(answer) - t["answer"] if answer in choices else "",
                        options.index(key) if key in options else ""])
    return out


def main():
    a = arguments(__doc__)
    include = {s: dataset("CohereForAI/include-base-44", "Turkish", s) for s in ("test", "validation")}
    found = shared_questions(include, dataset("AYueksel/TurkishMMLU", "All", "test"))
    write_csv(a.out / "items" / "include_tr_shared_with_turkishmmlu.csv",
              ["split", "index", "subject_include", "subject_tmmlu", "key_include", "key_tmmlu", "shift",
               "tmmlu_key_in_include_options"], found)


if __name__ == "__main__":
    main()
