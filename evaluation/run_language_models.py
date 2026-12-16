"""Seven base language models on 20 benchmarks, with the score of every question.

    python -m evaluation.run_language_models --model bilge_9b_base
    python -m evaluation.run_language_models --model bilge_9b_base --benchmarks turkishmmlu,gsm8k_tr --limit 20
    python -m evaluation.run_language_models --model bilge_9b_base --benchmarks additional
    python -m evaluation.run_language_models --model bilge_9b_base --precision bfloat16

Output: <out>/language_models/<model>/<benchmark>.csv.gz in the format of results/language_models/.
With --precision bfloat16 the multiple-choice tasks of the number format comparison are run instead and written
to <out>/precision_bf16/.
"""
import numpy as np

from .common import arguments, load_harness_model, run_harness, set_greedy, write_csv
from .scoring import flexible_number, normalize_turkish_answer, same_number, strict_number, token_f1

# file name: harness task, number of examples in the prompt, generation settings (None: log-likelihoods)
BENCHMARKS = {
    "turkishmmlu": ("turkishmmlu", 5, None),
    "include_tr": ("include_base_44_turkish", 0, None),
    "global_piqa_tr": ("global_piqa_nonparallel_cloze_tur_latn", 0, None),
    "turblimp": ("turblimp", 0, None),
    "global_mmlu_tr": ("global_mmlu_full_tr", 5, None),
    "belebele_tr": ("belebele_tur_Latn", 5, None),
    "xnli_tr": ("xnli_tr", 0, None),
    "xcopa_tr": ("xcopa_tr", 0, None),
    "xquad_tr": ("xquad_tr", 3, {}),
    "arc_tr": ("arc_tr", 25, None),
    "hellaswag_tr": ("hellaswag_tr", 10, None),
    "piqa_tr": ("piqa_tr", 0, None),
    "gsm8k_tr": ("gsm8k_tr", 5, {}),
    "mmlu": ("mmlu", 5, None),
    "arc_challenge": ("arc_challenge", 25, None),
    "hellaswag": ("hellaswag", 10, None),
    "piqa": ("piqa", 0, None),
    "winogrande": ("winogrande", 5, None),
    "gsm8k": ("gsm8k", 5, {}),
    "truthfulqa_mc2": ("truthfulqa_mc2", 0, None),
}
ADDITIONAL = {
    "include_tr_corrected_0shot": ("include_tr_corrected", 0, None),
    "include_tr_corrected_5shot": ("include_tr_corrected", 5, None),
    "hellaswag_tr_section_marks": ("hellaswag_tr_section_marks", 10, None),
    "xnli_tr_test": ("xnli_tr_test", 0, None),
    "gsm8k_tr_768_tokens": ("gsm8k_tr", 5, {"max_gen_toks": 768}),
    "gsm8k_768_tokens": ("gsm8k", 5, {"max_gen_toks": 768}),
    "gsm8k_tr_repetition_penalty_1.1": ("gsm8k_tr", 5, {"repetition_penalty": 1.1}),
}
PRECISION = [(["turkishmmlu", "global_mmlu_full_tr", "belebele_tur_Latn"], 5),
             (["include_base_44_turkish", "xnli_tr", "xcopa_tr", "global_piqa_nonparallel_cloze_tur_latn", "piqa_tr",
               "turblimp"], 0)]


def shortest(value):
    """Shortest decimal number that gives the same float32 value."""
    return np.format_float_positional(np.float32(value), unique=True, trim="-")


def ordered(samples, strict=True):
    """(task, sample) sorted by task and question; of the two number filters of GSM8K only the strict one."""
    for task in sorted(samples):
        for s in sorted(samples[task], key=lambda s: s["doc_id"]):
            if not strict or s.get("filter") != "flexible-extract":
                yield task, s


def log_likelihoods(sample):
    return [float(r[0]) for r in sample["filtered_resps"]]


def multiple_choice(lm, name, samples):
    header, rows = ["task", "doc_id", "prediction", "acc"], []
    for task, s in ordered(samples):
        ll = log_likelihoods(s)
        row = [task, s["doc_id"], int(np.argmax(ll)), "%.10g" % s["acc"]]
        if "acc_norm" in s:
            row.append(int(s["acc_norm"]))
        row.append(" ".join(map(shortest, ll)))
        if name == "turblimp":
            row.append(" ".join(str(len(lm.tok_encode(a[1], add_special_tokens=False))) for a in s["arguments"]))
        rows.append(row)
        with_norm = "acc_norm" in s
    header += ["acc_norm"] * with_norm + ["log_likelihoods"] + ["option_tokens"] * (name == "turblimp")
    return header, rows


def question_answering(samples):
    rows = []
    for task, s in ordered(samples):
        response, reference = s["resps"][0][0], s["doc"]["answers"]["text"][0]
        rows.append([task, s["doc_id"], response, "%.10g" % s["f1"], int(s["exact_match"]),
                     "%.10g" % token_f1(reference, response, normalize_turkish_answer)])
    return ["task", "doc_id", "response", "f1", "exact_match", "f1_turkish_i"], rows


def mathematics(samples):
    """The answer key is the field gold_answer of GSM8K-TR and the number after "####" in the solution of GSM8K."""
    rows = []
    for task, s in ordered(samples):
        response, gold = s["resps"][0][0], s["doc"].get("gold_answer") or strict_number(s["doc"]["answer"])
        rows.append([task, s["doc_id"], response, same_number(strict_number(response), gold),
                     same_number(flexible_number(response), gold)])
    return ["task", "doc_id", "response", "correct", "correct_flexible"], rows


def main():
    a = arguments(__doc__, "lm", benchmarks={"default": "main", "help": "main, additional, or names with commas"},
                  precision={"choices": ["float32", "bfloat16"], "default": "float32"})
    if a.precision == "bfloat16":
        lm, rows = load_harness_model(a.model, "bfloat16"), []
        for tasks, shots in PRECISION:
            rows += [[t, s["doc_id"], int(s["acc"]), " ".join(map(shortest, log_likelihoods(s)))]
                     for t, s in ordered(run_harness(lm, tasks, shots, a.limit))]
        write_csv(a.out / "precision_bf16" / (a.model + ".csv.gz"), ["task", "doc_id", "acc", "log_likelihoods"], rows)
        return
    available = {**BENCHMARKS, **ADDITIONAL}
    names = {"main": list(BENCHMARKS), "additional": list(ADDITIONAL)}.get(a.benchmarks, a.benchmarks.split(","))
    for precision in ("float32", "bfloat16"):  # log-likelihoods first, then generation
        chosen = [n for n in names if (available[n][2] is None) == (precision == "float32")]
        if not chosen:
            continue
        lm = load_harness_model(a.model, precision)
        for name in chosen:
            task, shots, settings = available[name]
            settings = dict(settings or {})
            set_greedy(lm.model, settings.pop("repetition_penalty", 1.0))
            samples = run_harness(lm, [task], shots, a.limit, gen_kwargs=settings or None)
            if precision == "float32":
                header, rows = multiple_choice(lm, name, samples)
            else:
                header, rows = question_answering(samples) if name == "xquad_tr" else mathematics(samples)
            write_csv(a.out / "language_models" / a.model / (name + ".csv.gz"), header, rows)
        release(lm)
        del lm


def release(lm):
    """Free the graphics memory before the model is loaded in another number format."""
    import gc
    import torch
    lm._model = None
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
