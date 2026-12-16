"""Field preparation for the task files in this folder. The wording of every prompt is in the YAML files."""
import json
import re
from pathlib import Path

from evaluation.scoring import exact_match, token_f1

CHANGED_PROBLEMS = Path(__file__).resolve().parents[2] / "probes" / "changed_problems"


def prepare_arc(dataset):
    def fields(doc):
        choices = doc["choices translated"]
        return {"query": doc["question translated"].strip(), "options": [t.strip() for t in choices["text"]],
                "gold": list(choices["label"]).index(doc["answerKey"])}
    return dataset.map(fields)


def _clean(text):
    """The cleaning of the English HellaSwag task, applied to the Turkish texts."""
    text = text.strip().replace(" [başlık]", ". ")
    return re.sub(r"\[.*?\]", "", text).replace("  ", " ").strip()


def _clean_section_marks(text):
    """The Turkish texts mark titles with [bölüm]; end the title with a full stop before the first sentence."""
    text = text.strip()
    if text.startswith("[bölüm] "):
        text = text[len("[bölüm] "):]
    text = text.replace(" [bölüm]", ". ").replace("[başlık]", "")
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(r"\s+\.", ".", text)
    return re.sub(r"\.\.+", ".", text).replace("  ", " ").strip()


def _prepare_hellaswag(dataset, clean):
    def fields(doc):
        return {"query": clean(doc["question"]), "options": [clean(c["text"]) for c in doc["choices"]],
                "gold": [c["label"] for c in doc["choices"]].index(doc["answer"])}
    return dataset.map(fields)


def prepare_hellaswag(dataset):
    return _prepare_hellaswag(dataset, _clean)


def prepare_hellaswag_section_marks(dataset):
    return _prepare_hellaswag(dataset, _clean_section_marks)


def prepare_gsm8k(dataset):
    return dataset.map(lambda doc: {"problem": doc["question translated"].strip(),
                                    "solution": doc["answer translated"].strip()})


def _changed_problems(name):
    """Examples in the prompt from the training split of GSM8K-TR; test problems from probes/changed_problems."""
    from datasets import Dataset, DatasetDict, load_dataset
    with open(CHANGED_PROBLEMS / (name + ".jsonl"), encoding="utf-8") as f:
        problems = [json.loads(line) for line in f]
    train = prepare_gsm8k(load_dataset("BILGEM-AI/GSM8K-TR", split="train")).select_columns(["problem", "solution"])
    test = Dataset.from_list([{"problem": p["question"], "solution": p["answer"]} for p in problems])
    return DatasetDict({"train": train, "test": test})


def load_original_problems(**_):
    return _changed_problems("original")


def load_changed_problems(**_):
    return _changed_problems("changed")


def drop_identical_pairs(dataset):
    """TurBLiMP: leave out pairs whose two sentences are the same."""
    return dataset.filter(lambda doc: doc["sentence_good"].strip() != doc["sentence_bad"].strip())


def score_answer(doc, results):
    reference = doc["answers"]["text"][0]
    return {"f1": token_f1(reference, results[0]), "exact_match": exact_match(reference, results[0])}


def _domain(name):
    return lambda dataset: dataset.filter(lambda doc: doc["domain"] == name)


include_arts_humanities = _domain("Arts & Humanities")
include_business_commerce = _domain("Business & Commerce")
include_social_science = _domain("Social Science")
include_stem = _domain("STEM")
