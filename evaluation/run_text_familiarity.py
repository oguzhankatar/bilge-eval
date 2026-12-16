"""How predictable benchmark texts are for the language models.

    python -m evaluation.run_text_familiarity --model bilge_9b_base

Output: <out>/text_familiarity/bits_per_character/<model>.csv.gz (log-probability of each text, float32) and
<out>/text_familiarity/continuation/<model>.csv.gz (the second half of a problem continued from its first half,
greedy, bfloat16).
"""
from .common import ROOT, arguments, generate, load_harness_model, log_probabilities, read_csv, write_csv
from .familiarity_texts import text
from .scoring import matched_prefix_words, shares_word_sequence

IDS = ROOT / "results" / "text_familiarity" / "bits_per_character" / "bilge_9b_base.csv.gz"
CONTINUED = ("gsm8k_tr_test", "gsm8k_tr_train", "gsm8k_tr_train_random", "gsm8k_tr_train_unfiltered", "gsm8k_en_test",
             "gsm8k_en_train", "gsm8k_en_train_random")


def main():
    a = arguments(__doc__, "lm")
    ids = [(r["set"], r["text_id"]) for r in read_csv(IDS)][:a.limit]
    texts = [text(*i) for i in ids]
    folder = a.out / "text_familiarity"

    lm = load_harness_model(a.model, "float32")
    rows = [[*i, repr(sum(p)), len(p), len(t)]
            for i, t, p in zip(ids, texts, log_probabilities(lm.model, lm.tokenizer, texts))]
    write_csv(folder / "bits_per_character" / (a.model + ".csv.gz"),
              ["set", "text_id", "log_probability", "tokens", "characters"], rows)
    lm._model = None
    del lm

    lm, chosen = load_harness_model(a.model, "bfloat16"), []
    for i, t in zip(ids, texts):
        words = t.split()
        if i[0] in CONTINUED and len(words) >= 16:
            half = len(words) // 2
            chosen.append((i, " ".join(words[:half]), " ".join(words[half:half + 25])))
    out = generate(lm.model, lm.tokenizer, [prompt for _, prompt, _ in chosen], 32)
    write_csv(folder / "continuation" / (a.model + ".csv.gz"),
              ["set", "text_id", "reference", "generated", "matched_prefix_words", "any_8_words"],
              [[*i, reference, g, matched_prefix_words(reference, g), int(shares_word_sequence(reference, g))]
               for (i, _, reference), g in zip(chosen, out)])


if __name__ == "__main__":
    main()
