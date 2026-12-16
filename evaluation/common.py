"""Model loading, generation, log-probabilities and output files shared by the run_* modules.

Two number formats are used. Log-likelihoods are computed with the whole model in float32, because bfloat16
rounds logits so coarsely that answer options can tie. Generation runs in bfloat16.
"""
import argparse
import csv
import gzip
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROBES, CONFIGS = ROOT / "probes", ROOT / "configs"
MODELS = {m["key"]: m for m in json.loads((CONFIGS / "models.json").read_text(encoding="utf-8"))}
DATASETS = json.loads((CONFIGS / "datasets.json").read_text(encoding="utf-8"))
SEEDS = {"random_seed": 0, "numpy_random_seed": 1234, "torch_random_seed": 1234, "fewshot_random_seed": 1234}
MAX_LENGTH = 8192
ASCII = str.maketrans("çğıöşüÇĞİÖŞÜâîûÂÎÛ", "cgiosuCGIOSUaiuAIU")
GREEDY = dict(do_sample=False, num_beams=1, repetition_penalty=1.0, no_repeat_ngram_size=0, temperature=None,
              top_p=None, top_k=None)


def keys(group):
    return [k for k, m in MODELS.items() if m["group"] == group]


def arguments(description, group=None, **extra):
    """Parser with --model, --out and --limit; extra entries are passed on to add_argument."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    if group:
        parser.add_argument("--model", required=True, choices=keys(group))
    parser.add_argument("--out", type=Path, default=ROOT / "runs", help="output folder (default: runs/)")
    parser.add_argument("--limit", type=int, help="only the first N items, for a trial run")
    for name, options in extra.items():
        parser.add_argument("--" + name, **options)
    return parser.parse_args()


def write_csv(path, header, rows):
    """CSV with Unix line ends; a path that ends in .gz is compressed without a time stamp."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = io.StringIO(newline="")
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    data = text.getvalue().encode("utf-8")
    if path.suffix == ".gz":
        with open(path, "wb") as f, gzip.GzipFile("", "wb", 9, f, mtime=0) as z:
            z.write(data)
    else:
        path.write_bytes(data)
    print("written:", path, flush=True)


def read_csv(path):
    opener = gzip.open if Path(path).suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def dataset(name, config=None, split=None):
    """A Hugging Face data set at the commit listed in configs/datasets.json."""
    from datasets import load_dataset
    return load_dataset(name, config, split=split, revision=DATASETS.get(name))


def pin_datasets():
    """Make the evaluation harness load every data set at the commit listed in configs/datasets.json."""
    import functools
    import datasets
    if getattr(datasets.load_dataset, "pinned", False):
        return
    commits, load = {k.lower(): v for k, v in DATASETS.items()}, datasets.load_dataset

    @functools.wraps(load)
    def pinned(path, *args, **kwargs):
        if path.lower() in commits and kwargs.get("revision") is None:
            kwargs["revision"] = commits[path.lower()]
        return load(path, *args, **kwargs)

    pinned.pinned = True
    datasets.load_dataset = pinned


def adds_bos(tokenizer):
    """True if the tokenizer puts a start token in front of a text by default."""
    return len(tokenizer("x").input_ids) > len(tokenizer("x", add_special_tokens=False).input_ids)


def load_harness_model(key, precision, batch="auto:4", max_length=MAX_LENGTH):
    """Language model wrapped for the evaluation harness; precision is "float32" or "bfloat16"."""
    import torch
    from lm_eval.models.huggingface import HFLM
    from transformers import AutoTokenizer
    model = MODELS[key]
    options = {"pretrained": model["hf"], "revision": model["commit"], "dtype": precision, "batch_size": batch,
               "max_batch_size": 64, "device": "cuda", "max_length": max_length}
    if key == "gemma2_9b":
        options["attn_implementation"] = "eager"  # the implementation recommended for Gemma 2
    if adds_bos(AutoTokenizer.from_pretrained(model["hf"], revision=model["commit"])):
        options["add_bos_token"] = True
    if precision == "float32":
        options["softmax_dtype"] = "float32"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    lm = HFLM(**options)
    set_greedy(lm.model)
    return lm


def set_greedy(model, repetition_penalty=1.0):
    """Remove every generation setting stored with the model."""
    config = getattr(model, "generation_config", None)
    if config is not None:
        for name, value in dict(GREEDY, repetition_penalty=repetition_penalty, max_new_tokens=None).items():
            setattr(config, name, value)


def run_harness(lm, tasks, shots, limit=None, seed=1234, gen_kwargs=None):
    """{task: samples} of lm-evaluation-harness for the given tasks and number of examples in the prompt."""
    import lm_eval
    from lm_eval.tasks import TaskManager
    pin_datasets()
    manager = TaskManager(include_path=str(ROOT / "evaluation" / "tasks"))
    result = lm_eval.simple_evaluate(model=lm, tasks=tasks, num_fewshot=shots, task_manager=manager, limit=limit,
                                     log_samples=True, bootstrap_iters=0, gen_kwargs=gen_kwargs,
                                     **dict(SEEDS, fewshot_random_seed=seed))
    return result["samples"]


def generate(model, tokenizer, prompts, max_new_tokens, batch=16, **tokenizer_options):
    """Greedy continuations; prompts are sorted by length and padded on the left."""
    import torch
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    side, tokenizer.padding_side = tokenizer.padding_side, "left"
    out, order = [None] * len(prompts), sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    for start in range(0, len(order), batch):
        chosen = order[start:start + batch]
        encoded = tokenizer([prompts[i] for i in chosen], return_tensors="pt", padding=True,
                            **tokenizer_options).to(model.device)
        with torch.inference_mode():
            tokens = model.generate(**encoded, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id,
                                    **GREEDY)
        for row, i in enumerate(chosen):
            out[i] = tokenizer.decode(tokens[row, encoded["input_ids"].shape[1]:], skip_special_tokens=True)
    tokenizer.padding_side = side
    return out


def log_probabilities(model, tokenizer, texts, batch=8):
    """Log-probability of every token of each text after a line break: one list per text."""
    import torch
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    start = tokenizer("\n", add_special_tokens=True)["input_ids"]
    encoded = [start + tokenizer(t, add_special_tokens=False)["input_ids"] for t in texts]
    order, out, a = sorted(range(len(texts)), key=lambda i: -len(encoded[i])), [None] * len(texts), len(start)
    for s in range(0, len(order), batch):
        chosen = order[s:s + batch]
        ids = torch.full((len(chosen), len(encoded[chosen[0]])), tokenizer.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for row, i in enumerate(chosen):
            ids[row, :len(encoded[i])] = torch.tensor(encoded[i])
            mask[row, :len(encoded[i])] = 1
        ids, mask = ids.to(model.device), mask.to(model.device)
        with torch.inference_mode():
            logits = model(input_ids=ids, attention_mask=mask).logits
            for row, i in enumerate(chosen):
                n = len(encoded[i])
                p = torch.log_softmax(logits[row, a - 1:n - 1].float(), -1)
                out[i] = p.gather(-1, ids[row, a:n, None]).squeeze(-1).cpu().tolist()
    return out
