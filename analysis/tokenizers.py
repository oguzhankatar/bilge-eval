"""Token counts on FLORES+ and on ASCII text, suffix boundaries, and speed."""
from collections import defaultdict

import numpy as np

from .data import CONFIGS, LM, RESULTS, load_json, rows

HERE = RESULTS / "tokenizers"
SAME_TOKENIZER = {"llama31_8b": "cosmos_tr_llama_8b", "cosmos_tr_llama_8b": "llama31_8b"}


def tables():
    hf = {m["key"]: m["hf"] for m in load_json(CONFIGS / "models.json")}
    total, vocabulary = defaultdict(int), {}
    for r in rows(HERE / "flores_counts.csv"):
        vocabulary[r["model"]] = int(r["vocabulary"])
        for c in ("tokens", "words", "characters"):
            total[(r["model"], r["language"], c)] += int(r[c])

    def per(m, language, a, b):
        return total[(m, language, a)] / total[(m, language, b)]

    counts = [[m, hf[m], vocabulary[m], per(m, "tr", "tokens", "words"), per(m, "en", "tokens", "words"),
               total[(m, "tr", "tokens")] / total[(m, "en", "tokens")], per(m, "tr", "characters", "tokens"),
               per(m, "en", "characters", "tokens"), SAME_TOKENIZER.get(m, "")] for m in LM]
    ascii_ = [[r["model"], float(r["clean"]), float(r["ascii"])] for r in rows(HERE / "ascii_tokens_per_word.csv")]
    columns = ["tokens_per_word", "precision", "recall", "f1", "all_boundaries_pct"]
    boundaries = [[r["model"]] + [float(r[c]) for c in columns] + [r["example"]] for r in rows(HERE / "suffix_boundaries.csv")]
    speed = []
    for m, s in load_json(RESULTS / "speed.json").items():
        read1, read16, write1, write16 = (float(np.median(s[k])) for k in (
            "reading_batch_1_s", "reading_batch_16_s", "writing_256_batch_1_s", "writing_256_batch_16_s"))
        speed.append([m, s["attention"], s["prompt_tokens"] / read1, 1000 * read1 / s["words"], 1000 * read16 / s["words"],
                      write1, write16, s["turkish_words_in_256_tokens"]])
    return {"tokens_flores": (["model", "hf", "vocab", "tr_tpw", "en_tpw", "tr_en_ratio", "tr_cpt", "en_cpt", "shared_with"],
                              counts),
            "tokens_ascii": (["model", "tpw_clean", "tpw_ascii"], ascii_),
            "morph_boundary": (["model"] + columns + ["example"], boundaries),
            "speed": (["model", "attn", "prefill_tok_s", "s_per_1k_words_bs1", "s_per_1k_words_bs16", "gen_s_256_bs1",
                       "gen_s_256_bs16", "words_per_256"], speed)}
