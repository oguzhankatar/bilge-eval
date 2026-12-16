"""Compute every table of the study from the per-question results.

    python -m analysis.build_tables            write results/tables/*.csv
    python -m analysis.build_tables --out DIR  write them somewhere else
"""
import argparse
import csv
from pathlib import Path

from . import embeddings, familiarity, language_models, probes, tokenizers, translation
from .data import CONFIGS, RESULTS, load_json

PARTS = [("language models", language_models), ("probes", probes), ("text familiarity", familiarity),
         ("translation", translation), ("embeddings", embeddings), ("tokenizers and speed", tokenizers)]


def model_table():
    columns = ["key", "name", "short", "group", "hf", "commit", "params_b", "dimension", "is_bilge", "order"]
    return {"models": (columns, [[m.get(c, "") for c in columns] for m in load_json(CONFIGS / "models.json")])}


def compute(log=lambda text: None):
    """{file name: (header, rows)} for all tables"""
    out = model_table()
    for label, module in PARTS:
        log(label)
        out.update(module.tables())
    out.update(language_models.average_variants(out))
    return out


def as_text(value):
    return "%.8g" % value if isinstance(value, float) else str(value)


def write(tables, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, (header, table) in tables.items():
        with open(folder / (name + ".csv"), "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(header)
            writer.writerows([as_text(v) for v in row] for row in table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=RESULTS / "tables")
    folder = parser.parse_args().out
    computed = compute(lambda text: print("computing:", text, flush=True))
    write(computed, folder)
    print(len(computed), "tables written to", folder)
