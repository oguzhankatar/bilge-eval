"""Scores of the embedding models on the 15 Turkish MTEB tasks, with Turkish and with ASCII input."""
from collections import defaultdict

import numpy as np

from .data import EMB, RESULTS, rows


def tables():
    values, kind = {"clean": defaultdict(list), "ascii": defaultdict(list)}, {}
    for r in rows(RESULTS / "embeddings.csv"):
        values[r["input"]][(r["model"], r["task"])].append(float(r["score"]))
        kind[r["task"]] = r["type"]
    clean, ascii_ = ({k: 100 * float(np.mean(v)) for k, v in values[i].items()} for i in ("clean", "ascii"))
    types = defaultdict(list)
    for (m, t), s in clean.items():
        types[(m, kind[t])].append(s)
    return {"emb_tasks": (["model", "task", "type", "score"], [[m, t, kind[t], s] for (m, t), s in clean.items()]),
            "emb_ascii": (["model", "task", "type", "clean", "ascii", "delta"],
                          [[m, t, kind[t], clean[(m, t)], s, s - clean[(m, t)]] for (m, t), s in ascii_.items()]),
            "emb_types": (["model", "type", "n_tasks", "score"],
                          [[m, y, len(v), float(np.mean(v))] for e in EMB for (m, y), v in types.items() if m == e])}
