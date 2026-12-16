"""Model lists, benchmark definitions and loaders for the files in results/ and probes/."""
import csv
import functools
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS, PROBES, CONFIGS = ROOT / "results", ROOT / "probes", ROOT / "configs"

LM = ["bilge_9b_base", "qwen35_9b_base", "qwen3_8b_base", "gemma2_9b", "glm4_9b", "llama31_8b", "cosmos_tr_llama_8b"]
MT = ["bilge_27b_translate", "gemma3_27b_it", "translategemma_27b", "qwen35_27b"]
EMB = ["bilge_embedding_1b", "qwen3_emb_4b", "qwen3_emb_06b", "e5_large_instruct", "turkish_e5_large",
       "embeddinggemma_300m", "bge_m3"]
BILGE, PEERS = LM[0], LM[1:]
MT_SETS = ["wmt18_en-tr", "wmt18_tr-en", "flores_en-tr", "flores_tr-en", "eamt_en-tr"]


class Benchmark:
    """Name in the tables, file name, metric of the main table, family and number of examples in the prompt."""

    def __init__(self, name, slug, metric, family, shots):
        self.name, self.slug, self.metric, self.family, self.shots = name, slug, metric, family, shots


TURKISH = [Benchmark("TurkishMMLU", "turkishmmlu", "acc", "tr_native", 5),
           Benchmark("INCLUDE-tr", "include_tr", "acc", "tr_native", 0),
           Benchmark("GlobalPIQA-tr", "global_piqa_tr", "acc_norm", "tr_native", 0),
           Benchmark("TurBLiMP", "turblimp", "acc", "tr_native", 0),
           Benchmark("Global-MMLU-tr", "global_mmlu_tr", "acc", "tr_xling", 5),
           Benchmark("Belebele-tr", "belebele_tr", "acc", "tr_xling", 5),
           Benchmark("XNLI-tr", "xnli_tr", "acc", "tr_xling", 0),
           Benchmark("XCOPA-tr", "xcopa_tr", "acc", "tr_xling", 0),
           Benchmark("XQuAD-tr F1", "xquad_tr", "f1", "tr_xling", 3),
           Benchmark("ARC-TR*", "arc_tr", "acc_norm", "tr_bilgem", 25),
           Benchmark("HellaSwag-TR*", "hellaswag_tr", "acc_norm", "tr_bilgem", 10),
           Benchmark("PIQA-TR*", "piqa_tr", "acc_norm", "tr_bilgem", 0),
           Benchmark("GSM8K-TR*", "gsm8k_tr", "exact_match", "tr_bilgem", 5)]
ENGLISH = [Benchmark("MMLU", "mmlu", "acc", "en", 5),
           Benchmark("ARC-C", "arc_challenge", "acc_norm", "en", 25),
           Benchmark("HellaSwag", "hellaswag", "acc_norm", "en", 10),
           Benchmark("PIQA", "piqa", "acc_norm", "en", 0),
           Benchmark("WinoGrande", "winogrande", "acc", "en", 5),
           Benchmark("GSM8K", "gsm8k", "exact_match", "en", 5),
           Benchmark("TruthfulQA-mc2", "truthfulqa_mc2", "acc", "en", 0)]
BENCHMARKS = TURKISH + ENGLISH
BY_NAME = {b.name: b for b in BENCHMARKS}
COLUMN = {"exact_match": "correct"}  # metric name in the tables -> column of the result file


def rows(path):
    """All rows of a CSV file (plain or gzip) as dictionaries of strings."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


@functools.lru_cache(maxsize=None)
def results(model, slug):
    """Per-question results of one model on one benchmark."""
    return rows(RESULTS / "language_models" / model / (slug + ".csv.gz"))


@functools.lru_cache(maxsize=None)
def items(slug):
    """Answer keys, option lengths and prompt hashes of one benchmark, in the order of the result files."""
    return rows(RESULTS / "items" / (slug + ".csv.gz"))


@functools.lru_cache(maxsize=None)
def left_out():
    """The 129 test questions of INCLUDE-tr that also occur in TurkishMMLU, 128 of them with a shifted answer key."""
    return {int(r["index"]) for r in rows(RESULTS / "items" / "include_tr_shared_with_turkishmmlu.csv")
            if r["split"] == "test"}


@functools.lru_cache(maxsize=None)
def scores(model, name, metric=None):
    """{(task, doc_id): score} of one model on one benchmark; INCLUDE-tr without the questions of left_out()."""
    b = BY_NAME[name]
    column = COLUMN.get(metric or b.metric, metric or b.metric)
    out = {(r["task"], int(r["doc_id"])): float(r[column]) for r in results(model, b.slug)}
    if b.slug == "include_tr":
        for r in items(b.slug):
            if int(r["test_index"]) in left_out():
                del out[(r["task"], int(r["doc_id"]))]
    return out


def floats(text):
    return [float(x) for x in text.split()]


def ints(text):
    return [int(x) for x in text.split()]
