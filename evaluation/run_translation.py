"""Four models on five translation sets and 60 sentences with the gender-neutral pronoun "o".

    python -m evaluation.run_translation --model bilge_27b_translate
    python -m evaluation.run_translation --model bilge_27b_translate --comet

The first command translates (greedy, bfloat16) and computes the sentence counts of chrF++ and BLEU. The second one
adds the COMET-22 scores; it can run in a separate environment, because unbabel-comet has its own requirements.
Output: <out>/translations/<model>/<set>.csv.gz and <out>/translations/<model>/pronouns.csv
"""
import subprocess
import sys

from .common import MODELS, PROBES, arguments, dataset, generate, read_csv, write_csv
from .mt_metrics import bleu_statistics, chrf_statistics
from .scoring import english_pronoun, turkish_lower

LANGUAGE = {"en": "English", "tr": "Turkish"}
COMET = "Unbabel/wmt22-comet-da"


def test_sets(limit=None):
    """{name: (source language, target language, sources, references, additional columns)}"""
    wmt = [x["translation"] for x in dataset("wmt/wmt18", "tr-en", "test")]
    english, turkish = ({x["id"]: x["text"] for x in dataset("openlanguagedata/flores_plus", code, "devtest")}
                        for code in ("eng_Latn", "tur_Latn"))
    ids = sorted(set(english) & set(turkish))
    names = list(dataset("BILGEM-AI/EA-MT-Benchmark-1375", split="validation"))
    sets = {"wmt18_en-tr": ("en", "tr", [x["en"] for x in wmt], [x["tr"] for x in wmt], None),
            "wmt18_tr-en": ("tr", "en", [x["tr"] for x in wmt], [x["en"] for x in wmt], None),
            "flores_en-tr": ("en", "tr", [english[i] for i in ids], [turkish[i] for i in ids], None),
            "flores_tr-en": ("tr", "en", [turkish[i] for i in ids], [english[i] for i in ids], None),
            "eamt_en-tr": ("en", "tr", [x["source"] for x in names], [x["targets"][0]["translation"] for x in names],
                           [[t["mention"] for t in x["targets"]] for x in names])}
    return {k: (s, t, *(v[:limit] if v else v for v in rest)) for k, (s, t, *rest) in sets.items()}


def original_language(pair):
    """Language in which each WMT18 sentence was first written, from the official test set files."""
    out = subprocess.run([sys.executable, "-m", "sacrebleu", "-t", "wmt18", "-l", pair, "--echo", "origlang"],
                         capture_output=True, text=True, encoding="utf-8", check=True).stdout
    return out.rstrip("\n").split("\n")


def prompt(key, tokenizer, source, target, text):
    """The chat template of the model with one common instruction; TranslateGemma has its own message format."""
    if key == "translategemma_27b":
        messages = [{"role": "user", "content": [{"type": "text", "source_lang_code": source,
                                                  "target_lang_code": target, "text": text}]}]
    else:
        messages = [{"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": "Translate the following segment into %s, without additional "
                                                "explanation.\n\n%s" % (LANGUAGE[target], text)}]
    options = {"enable_thinking": False} if key == "qwen35_27b" else {}
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **options)


def translate(a, folder):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .common import set_greedy
    info = MODELS[a.model]
    tokenizer = AutoTokenizer.from_pretrained(info["hf"], revision=info["commit"])
    model = AutoModelForCausalLM.from_pretrained(info["hf"], revision=info["commit"], dtype=torch.bfloat16,
                                                 device_map="cuda").eval()
    set_greedy(model)

    def run(source, target, sentences):
        prompts = [prompt(a.model, tokenizer, source, target, s) for s in sentences]
        return [t.strip() for t in generate(model, tokenizer, prompts, 400, batch=a.batch, add_special_tokens=False)]

    for name, (source, target, sources, references, mentions) in test_sets(a.limit).items():
        out = run(source, target, sources)
        header = ["segment", "translation", "chrf_statistics", "bleu_statistics"]
        rows = [[i, t, " ".join(map(str, chrf_statistics(t, r))), " ".join(map(str, bleu_statistics(t, r)))]
                for i, (t, r) in enumerate(zip(out, references))]
        if mentions:
            header.append("entity_found")
            for row, t, names in zip(rows, out, mentions):
                row.append(int(any(turkish_lower(n) in turkish_lower(t) for n in names)))
        if name.startswith("wmt18"):
            header.append("written_in")
            for row, language in zip(rows, original_language(name[-5:])):
                row.append(language)
        write_csv(folder / (name + ".csv.gz"), header, rows)

    sentences = read_csv(PROBES / "pronoun_sentences.csv")[:a.limit]
    out = run("tr", "en", [s["sentence"] for s in sentences])
    write_csv(folder / "pronouns.csv", ["sentence", "translation", "pronoun"],
              [[s["id"], t, english_pronoun(t)] for s, t in zip(sentences, out)])


def add_comet(a, folder):
    from comet import download_model, load_from_checkpoint
    model = load_from_checkpoint(download_model(COMET))
    for name, (_, _, sources, references, _) in test_sets(a.limit).items():
        rows = read_csv(folder / (name + ".csv.gz"))
        out = model.predict([{"src": s, "mt": r["translation"], "ref": ref}
                             for s, r, ref in zip(sources, rows, references)], batch_size=64, gpus=1)
        header = ["segment", "translation", "comet"] + [k for k in rows[0] if k not in ("segment", "translation",
                                                                                        "comet")]
        for row, score in zip(rows, out.scores):
            row["comet"] = repr(float(score))
        write_csv(folder / (name + ".csv.gz"), header, [[r[k] for k in header] for r in rows])


def main():
    a = arguments(__doc__, "mt", batch={"type": int, "default": 48}, comet={"action": "store_true"})
    folder = a.out / "translations" / a.model
    (add_comet if a.comet else translate)(a, folder)


if __name__ == "__main__":
    main()
