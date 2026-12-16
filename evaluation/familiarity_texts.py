"""The texts of the familiarity measurements, looked up by the text_id stored in results/text_familiarity/.

Only the ids are distributed; the texts come from the public data sets listed in configs/datasets.json.
"""
import functools
import json
import re

from .common import PROBES, dataset

CHANGED = {"changed_numbers_original": "original", "changed_numbers_random": "random",
           "changed_numbers_same_roundness": "same_roundness"}
TURKISH = {"arc_tr": "BILGEM-AI/ARC-Challenge-TR", "hellaswag_tr": "BILGEM-AI/Hellaswag-TR",
           "piqa_tr": "BILGEM-AI/PIQA-TR", "gsm8k_tr": "BILGEM-AI/GSM8K-TR"}


@functools.lru_cache(maxsize=None)
def _load(name, config, split):
    return dataset(name, config, split)


@functools.lru_cache(maxsize=None)
def _index(name, config, split, key):
    """{value of the key column: first row with this value}"""
    out = {}
    for row in _load(name, config, split):
        out.setdefault(row[key], row)
    return out


@functools.lru_cache(maxsize=None)
def _changed_numbers():
    with open(PROBES / "changed_numbers.jsonl", encoding="utf-8") as f:
        return {x["id"]: x for x in map(json.loads, f)}


def gsm8k_tr(x):
    return x["question translated"].strip() + " " + x["answer translated"].strip()


def arc_tr(x):
    choices = x["choices translated"]
    return (x["question translated"].strip() + " "
            + choices["text"][list(choices["label"]).index(x["answerKey"])].strip())


def hellaswag_tr(x):
    ending = {c["label"]: c["text"] for c in x["choices"]}[x["answer"]]
    return " ".join(re.sub(r"\[.*?\]", "", t).strip() for t in (x["question"], ending))


def piqa_tr(x):
    return x["goal_tr"].strip() + " " + (x["sol1_tr"] if x["label"] == 0 else x["sol2_tr"]).strip()


def turkishmmlu(x):
    return x["question"].strip() + " " + x["choices"]["ABCDE".index(x["answer"].strip())].strip()


def turkishmmlu_as_presented(x):
    options = "\n".join("%s. %s" % pair for pair in zip("ABCDE", x["choices"]))
    return "Soru: %s\n%s\nCevap: %s" % (x["question"].strip(), options, x["answer"].strip())


def include(x):
    return str(x["question"]).strip() + " " + str(x["option_" + "abcd"[x["answer"]]]).strip()


def include_as_presented(x):
    # the space before D is part of the released prompt
    return "%s\nA. %s\nB. %s\nC. %s\n D. %s\nAnswer: %s" % (
        str(x["question"]).strip(), x["option_a"], x["option_b"], x["option_c"], x["option_d"], "ABCD"[x["answer"]])


def global_mmlu(x):
    return x["question"].strip() + " " + str(x["option_" + x["answer"].lower()]).strip()


def text(set_name, text_id):
    if set_name in CHANGED:
        return _changed_numbers()[text_id][CHANGED[set_name]]
    source, rest = text_id.split("/", 1)
    if source in TURKISH:
        split, i = rest.split("/")
        return globals()[source](_load(TURKISH[source], None, split)[int(i)])
    if source == "gsm8k_en":
        split, i = rest.split("/")
        x = _load("openai/gsm8k", "main", split)[int(i)]
        return x["question"].strip() + " " + x["answer"].strip()
    if source == "turkishmmlu":
        subject, split, i = rest.split("/")
        form = turkishmmlu_as_presented if set_name == "turkishmmlu_all" else turkishmmlu
        return form(_load("AYueksel/TurkishMMLU", subject, split)[int(i)])
    if source == "include_tr":
        split, i = rest.split("/")
        form = include_as_presented if set_name == "include_all" else include
        return form(_load("CohereForAI/include-base-44", "Turkish", split)[int(i)])
    if source == "global_mmlu_tr":
        return global_mmlu(_index("CohereForAI/Global-MMLU", "tr", "test", "sample_id")[rest.split("/", 1)[1]])
    if source == "belebele":
        return _index("facebook/belebele", "tur_Latn", "test", "link")[rest]["flores_passage"]
    if source == "xquad_tr":
        return " ".join(_index("google/xquad", "xquad.tr", "validation", "id")[rest]["context"].split()[:120])
    raise ValueError("unknown text: " + text_id)
