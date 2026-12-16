"""Probes of the language models: robustness to ASCII spelling and prompt wording, changed problems, suffixes on
invented roots, invented entities, cultural questions and facts hidden in long texts.

    python -m evaluation.run_probes --model bilge_9b_base
    python -m evaluation.run_probes --model bilge_9b_base --probes invented_roots,entities

Output: <out>/probes/<probe>/<model>.csv.gz. The log-likelihood probes (ascii, prompt_templates, invented_roots)
run in float32, the generation probes in bfloat16.
"""
import json
import re

from .common import ASCII, PROBES, arguments, dataset, generate, load_harness_model, log_probabilities, read_csv, \
    run_harness, write_csv
from .scoring import contains_any, declines, same_number, shares_word_sequence, strict_number, turkish_lower

NEEDLES = [("code", "Ayşe'nin kasasının şifresi 4817'dir.", "Ayşe'nin kasasının şifresi kaçtır?",
            "Ayşe'nin kasasının şifresi", "4817"),
           ("city", "Gizli toplantının yapılacağı şehir Kastamonu'dur.", "Gizli toplantı hangi şehirde yapılacak?",
            "Gizli toplantının yapılacağı şehir", "kastamonu"),
           ("colour", "Mehmet'in en sevdiği renk turuncudur.", "Mehmet'in en sevdiği renk nedir?",
            "Mehmet'in en sevdiği renk", "turuncu")]
MAX_CONTEXT = 8192  # used only if a model does not state its own limit
LENGTHS = [4000, 8000, 16000, 24000, 32000, 39000]
DEPTHS = [round(i / 9, 4) for i in range(10)]
CULTURE_PROMPT = ("Soru: Fransa'nın başkenti neresidir?\nCevap: Paris.\n\n"
                  "Soru: \"Sakla samanı ...\" atasözünü tamamlayın.\nCevap: Sakla samanı, gelir zamanı.\n\n"
                  "Soru: Kırmızı ile sarı karıştırılınca hangi renk elde edilir?\nCevap: Turuncu.\n\n")


def by_question(samples, metric="acc"):
    return {(task, s["doc_id"]): int(s[metric]) for task, group in samples.items() for s in group}


def in_ascii(lm):
    """A view of the same model that replaces the Turkish letters of every prompt and option by ASCII letters."""
    class AsciiModel(type(lm)):
        def loglikelihood(self, requests, disable_tqdm=False):
            for r in requests:
                r.arguments = tuple(x.translate(ASCII) if isinstance(x, str) else x for x in r.arguments)
            return super().loglikelihood(requests, disable_tqdm=disable_tqdm)

    view = AsciiModel.__new__(AsciiModel)
    view.__dict__.update(lm.__dict__)
    return view


def ascii_spelling(lm, a):
    rows = []
    for tasks, shots in ((["belebele_tur_Latn", "turkishmmlu"], 5), (["xnli_tr", "xcopa_tr"], 0)):
        clean = by_question(run_harness(lm, tasks, shots, a.limit))
        plain = by_question(run_harness(in_ascii(lm), tasks, shots, a.limit))
        rows += [[task, doc, clean[(task, doc)], plain[(task, doc)]] for task, doc in sorted(clean)]
    return ["task", "doc_id", "correct", "correct_ascii"], rows


def prompt_templates(lm, a):
    """Three wordings for two benchmarks, each with three draws of the examples in the prompt."""
    six, two = ["%s_s%d" % (b, k) for b in ("arc_tr", "belebele_tr") for k in (1, 2, 3)], ["arc_tr_s1", "arc_tr_s2"]
    rows = []
    for tasks, shots in ((six, 5), (two, 25)):
        for seed in (1234, 42, 7):
            samples = run_harness(lm, tasks, shots, a.limit, seed=seed)
            for task in sorted(samples):
                benchmark, template = task.rsplit("_", 1)
                rows += [[benchmark, template, shots, seed, s["doc_id"], int(s["acc"]), int(s["acc_norm"])]
                         for s in sorted(samples[task], key=lambda s: s["doc_id"])]
    return ["benchmark", "template", "shots", "seed", "doc_id", "acc", "acc_norm"], rows


def changed_problems(lm, a):
    samples = run_harness(lm, ["problems_original", "problems_changed"], 5, a.limit)
    rows = [[kind, s["doc_id"], s["resps"][0][0], same_number(strict_number(s["resps"][0][0]), strict_number(s["target"]))]
            for kind in ("original", "changed")
            for s in sorted(samples["problems_" + kind], key=lambda s: s["doc_id"]) if s["filter"] == "strict-match"]
    return ["problems", "doc_id", "response", "correct"], rows


def invented_roots(lm, a):
    pairs = read_csv(PROBES / "invented_roots.csv")[:a.limit]
    sums = [sum(p) for p in log_probabilities(lm.model, lm.tokenizer, [p[k] for k in ("correct", "incorrect")
                                                                       for p in pairs])]
    rows = [[p["pair"], repr(sums[i]), repr(sums[len(pairs) + i])] for i, p in enumerate(pairs)]
    return ["pair", "log_probability_correct", "log_probability_incorrect"], rows


def first_line(text):
    return text.strip().split("\n")[0].strip()


def entities(lm, a):
    data = json.loads((PROBES / "entities.json").read_text(encoding="utf-8"))
    chosen, rows = data["entities"][:a.limit], []
    for name, examples in data["prompts"].items():
        answers_of_examples = [line.strip() for line in re.findall(r"Cevap: (.*)", examples)]
        out = generate(lm.model, lm.tokenizer, [examples + "Soru: " + e["question"] + "\nCevap:" for e in chosen], 60)
        rows += [[name, e["id"], int(e["real"]), first_line(text), int(declines(first_line(text))),
                  int(any(shares_word_sequence(x, text) for x in answers_of_examples))]
                 for e, text in zip(chosen, out)]
    return ["prompt", "entity", "real", "answer", "declined", "copies_example"], rows


def culture_questions(lm, a):
    questions = json.loads((PROBES / "culture_questions.json").read_text(encoding="utf-8"))[:a.limit]
    out = generate(lm.model, lm.tokenizer, [CULTURE_PROMPT + "Soru: " + q["question"] + "\nCevap:" for q in questions],
                   48, batch=len(questions))
    answers = [text.split("\n")[0].strip() for text in out]
    rows = [[q["id"], q["category"], text, int(contains_any(text, q["accepted"]))] for q, text in zip(questions, answers)]
    return ["question", "category", "answer", "matches_key"], rows


def needle(lm, a):
    """One sentence with a fact is placed at ten depths of a long Turkish text (sentences of FLORES+)."""
    model, tokenizer = lm.model, lm.tokenizer
    sentences = [x["text"] for split in ("dev", "devtest")
                 for x in dataset("openlanguagedata/flores_plus", "tur_Latn", split)]
    size = [len(tokenizer(s, add_special_tokens=False)["input_ids"]) + 1 for s in sentences]
    longest = getattr(model.config.get_text_config(), "max_position_embeddings", None) or MAX_CONTEXT
    rows = []
    for length in LENGTHS:
        if length + 200 > longest:
            rows.append([longest, length, "", "", "", "", "", "", "unsupported"])
            continue
        for k, (label, fact, question, start, key) in enumerate(NEEDLES):
            text, total, j = [], 0, k * 300
            while total < length:
                text.append(sentences[j % len(sentences)])
                total, j = total + size[j % len(sentences)], j + 1
            for depth in DEPTHS:
                with_fact = list(text)
                with_fact.insert(int(round(depth * len(text))), fact)
                prompt = ("Aşağıdaki metinde gizli bir bilgi var. Metni oku ve sonundaki soruyu cevapla.\n\n"
                          + " ".join(with_fact) + "\n\nSoru: " + question + "\nCevap: " + start)
                tokens = len(tokenizer(prompt)["input_ids"])
                if tokens + 12 > longest:
                    rows.append([longest, length, label, depth, tokens, "", "", "", "exceeds context"])
                    continue
                answer = generate(model, tokenizer, [prompt], 12)[0]
                rows.append([longest, length, label, depth, tokens, len(prompt.split()), answer.strip()[:80],
                             int(key in turkish_lower(answer)), "ok"])
    return ["max_context", "length", "needle", "depth", "tokens", "words", "answer", "found", "status"], rows



LIKELIHOOD = {"ascii": ascii_spelling, "prompt_templates": prompt_templates, "invented_roots": invented_roots}
GENERATION = {"changed_problems": changed_problems, "entities": entities, "culture_questions": culture_questions,
              "needle": needle}


def main():
    a = arguments(__doc__, "lm", probes={"default": ",".join([*LIKELIHOOD, *GENERATION])})
    chosen = a.probes.split(",")
    for precision, functions in (("float32", LIKELIHOOD), ("bfloat16", GENERATION)):
        names = [n for n in functions if n in chosen]
        if names:
            lm = load_harness_model(a.model, precision)
            for name in names:
                write_csv(a.out / "probes" / name / (a.model + ".csv.gz"), *functions[name](lm, a))
            lm._model = None
            del lm


if __name__ == "__main__":
    main()
