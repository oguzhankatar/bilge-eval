"""Reading and writing speed for Turkish text (bfloat16, one graphics card).

    python -m evaluation.run_speed --model bilge_9b_base

Reading: passages of about 200 words from FLORES+. Writing: 256 new tokens after a prompt of 512 tokens. Every
measurement follows one warm-up run and is repeated five times. Output: <out>/speed/<model>.json
"""
import json
import time

from .common import GREEDY, MODELS, arguments, dataset


def passages(words=200):
    out, current = [], []
    for row in dataset("openlanguagedata/flores_plus", "tur_Latn", "devtest"):
        current.append(row["text"])
        if sum(len(s.split()) for s in current) >= words:
            out.append(" ".join(current))
            current = []
    return out + ([" ".join(current)] if current else [])


def seconds(function, repeats=5):
    import torch
    function()
    out = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        function()
        torch.cuda.synchronize()
        out.append(time.perf_counter() - start)
    return out


def main():
    a = arguments(__doc__, "lm")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    info, attention = MODELS[a.model], "eager" if a.model == "gemma2_9b" else "sdpa"
    tokenizer = AutoTokenizer.from_pretrained(info["hf"], revision=info["commit"])
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(info["hf"], revision=info["commit"], dtype=torch.bfloat16,
                                                 device_map="cuda", attn_implementation=attention).eval()
    texts = passages()[:a.limit]
    single = [tokenizer(t, return_tensors="pt").to("cuda") for t in texts]
    tokenizer.padding_side = "left"
    batches = [tokenizer(texts[i:i + 16], return_tensors="pt", padding=True).to("cuda")
               for i in range(0, len(texts), 16)]
    ids = tokenizer(" ".join(texts), add_special_tokens=False)["input_ids"]
    prompts = [tokenizer.decode(ids[i * 512:(i + 1) * 512]) for i in range(16)]
    one = tokenizer(prompts[:1], return_tensors="pt").to("cuda")
    sixteen = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=520).to("cuda")
    last = {}

    def read(inputs):
        with torch.inference_mode():
            for x in inputs:
                model(**x, logits_to_keep=1)

    def write(inputs):
        with torch.inference_mode():
            last["tokens"] = model.generate(**inputs, max_new_tokens=256, min_new_tokens=256,
                                            pad_token_id=tokenizer.pad_token_id, **GREEDY)

    result = {"attention": attention, "dtype": "bfloat16", "passages": len(texts),
              "words": sum(len(t.split()) for t in texts),
              "prompt_tokens": sum(int(x["input_ids"].shape[1]) for x in single),
              "reading_batch_1_s": seconds(lambda: read(single)), "reading_batch_16_s": seconds(lambda: read(batches)),
              "writing_256_batch_1_s": seconds(lambda: write(one))}
    text = tokenizer.decode(last["tokens"][0, one["input_ids"].shape[1]:], skip_special_tokens=True)
    result["writing_256_batch_16_s"] = seconds(lambda: write(sixteen))
    result["turkish_words_in_256_tokens"] = len(text.split())
    result["peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    path = a.out / "speed" / (a.model + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
