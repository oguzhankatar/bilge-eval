"""Compare a new run with the published results, question by question.

    python compare_runs.py              compare every file in runs/ with its counterpart in results/
    python compare_runs.py --runs DIR   use another output folder

For every column the share of equal entries is printed; score columns also show both averages. Small differences are
expected on other graphics cards or library releases, because long sums of logarithms change in the last digits.
"""
import argparse
import csv
import gzip
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
KEYS = ("task", "set", "problems", "benchmark", "template", "shots", "seed", "doc_id", "text_id", "segment", "pair", "model",
        "prompt", "entity", "length", "needle", "depth", "item", "word", "sentence", "type",
        "input", "split", "question", "language")


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def counterpart(path):
    """Published rows for a file of runs/: same path, or one file for all models that is filtered by model."""
    if (RESULTS / path).is_file():
        return read(RESULTS / path)
    model = path.name.split(".")[0]
    for suffix in (".csv.gz", ".csv"):
        joint = RESULTS / path.parent.parent / (path.parent.name + suffix)
        if joint.is_file():
            return [r for r in read(joint) if r.get("model") == model]
    return None


def number(text):
    try:
        return float(text)
    except ValueError:
        return None


def compare(new, old):
    """[(column, share of equal entries in %, mean of the new run, mean of the published run)]"""
    key = [k for k in KEYS if k in new[0] and k in old[0]]
    published = {tuple(r[k] for k in key): r for r in old}
    pairs = [(r, published[tuple(r[k] for k in key)]) for r in new if tuple(r[k] for k in key) in published]
    out = []
    for column in new[0]:
        if column in key or column not in old[0] or not pairs:
            continue
        same, a, b = 0, [], []
        for x, y in pairs:
            u, v = number(x[column]), number(y[column])
            same += x[column] == y[column] or (u is not None and v is not None and abs(u - v) <= 1e-6 * max(1, abs(v)))
            a.append(u)
            b.append(v)
        means = (None, None) if None in a + b else (sum(a) / len(a), sum(b) / len(b))
        out.append((column, 100 * same / len(pairs), *means))
    return len(pairs), out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    folder, found = parser.parse_args().runs, 0
    for path in sorted([*folder.rglob("*.csv"), *folder.rglob("*.csv.gz")]):
        name, new = path.relative_to(folder), read(path)
        old = counterpart(name)
        if not old or not new:
            print("%s: no published counterpart" % name.as_posix())
            continue
        found += 1
        n, columns = compare(new, old)
        print("\n%s: %d of %d rows found in the published file" % (name.as_posix(), n, len(new)))
        for column, share, a, b in columns:
            print("  %-26s %6.2f%% equal" % (column, share) + ("" if a is None else "   mean %.5g, published %.5g" % (a, b)))
    print("\n%d files compared" % found)


if __name__ == "__main__":
    main()
