"""Tokenizer measurements; no graphics card is needed.

    python -m evaluation.run_tokenizers

Output: <out>/tokenizers/flores_counts.csv (tokens of FLORES+ in Turkish and English),
ascii_tokens_per_word.csv (Belebele passages with Turkish and with ASCII letters) and
suffix_boundaries.csv (agreement of token boundaries with suffix boundaries on probes/suffixed_words.csv).
"""
from .common import ASCII, MODELS, PROBES, ROOT, arguments, dataset, keys, read_csv, write_csv


def load(key):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODELS[key]["hf"], revision=MODELS[key]["commit"])


def count(tokenizer, texts):
    return sum(len(tokenizer(t, add_special_tokens=False)["input_ids"]) for t in texts)


def boundary_agreement(tokenizer, words):
    """Tokens per word; precision, recall and F1 of the boundaries; words with every boundary found (percent)."""
    both = only_token = only_suffix = complete = tokens = 0
    for w in words:
        encoded = tokenizer(" " + w["word"], add_special_tokens=False, return_offsets_mapping=True)
        # offsets are one too high because of the space in front of the word
        cuts = {x - 1 for pair in encoded["offset_mapping"] for x in pair if 0 < x - 1 < len(w["word"])}
        suffixes = set(map(int, w["boundaries"].split()))
        both, only_token, only_suffix = (both + len(cuts & suffixes), only_token + len(cuts - suffixes),
                                         only_suffix + len(suffixes - cuts))
        complete, tokens = complete + (suffixes <= cuts), tokens + len(encoded["input_ids"])
    precision, recall = both / max(1, both + only_token), both / max(1, both + only_suffix)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return [round(tokens / len(words), 2)] + [round(100 * x, 1) for x in (precision, recall, f1, complete / len(words))]


def belebele_passages():
    links = {r["text_id"].split("/", 1)[1]
             for r in read_csv(ROOT / "results/text_familiarity/bits_per_character/bilge_9b_base.csv.gz")
             if r["set"] == "belebele"}
    return list({x["link"]: x["flores_passage"] for x in dataset("facebook/belebele", "tur_Latn", "test")
                 if x["link"] in links}.values())


def main():
    a = arguments(__doc__, parts={"default": "flores,ascii,suffixes"})
    parts, folder = a.parts.split(","), a.out / "tokenizers"
    if "flores" in parts:
        texts = {(s, n): [x["text"] for x in dataset("openlanguagedata/flores_plus", code, s)]
                 for s in ("dev", "devtest") for n, code in (("tr", "tur_Latn"), ("en", "eng_Latn"))}
        rows = []
        for key in keys("lm"):
            tokenizer = load(key)
            rows += [[key, len(tokenizer), *k, len(t), count(tokenizer, t), sum(len(x.split()) for x in t),
                      sum(map(len, t))] for k, t in texts.items()]
        write_csv(folder / "flores_counts.csv", ["model", "vocabulary", "split", "language", "sentences", "tokens",
                                                 "words", "characters"], rows)
    if "ascii" in parts:
        passages, rows = belebele_passages(), []
        words = sum(len(p.split()) for p in passages)
        for key in keys("lm"):
            tokenizer = load(key)
            rows.append([key] + ["%.10g" % (count(tokenizer, t) / words)
                                 for t in (passages, [p.translate(ASCII) for p in passages])])
        write_csv(folder / "ascii_tokens_per_word.csv", ["model", "clean", "ascii"], rows)
    if "suffixes" in parts:
        words = read_csv(PROBES / "suffixed_words.csv")
        write_csv(folder / "suffix_boundaries.csv",
                  ["model", "tokens_per_word", "precision", "recall", "f1", "all_boundaries_pct"],
                  [[key, *boundary_agreement(load(key), words)] for key in [*keys("lm"), "bilge_27b_translate"]])


if __name__ == "__main__":
    main()
