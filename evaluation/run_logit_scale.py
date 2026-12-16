"""Size of the largest logit of a model and the distance between neighbouring bfloat16 numbers at that size.

    python -m evaluation.run_logit_scale --model bilge_9b_base

Last token of the first 50 Belebele-tr prompts with five examples; weights in bfloat16, output layer in float32.
Output: <out>/precision_bf16/logit_scale_<model>.csv in the format of results/precision_bf16/logit_scale.csv.
"""
import math

from .common import arguments, load_harness_model, run_harness, write_csv

PROMPTS = 50


def spacing(value):
    """Distance between neighbouring bfloat16 numbers (seven fraction bits) at the given size."""
    return 2.0 ** (math.floor(math.log2(value)) - 7)


def largest_logit(model, ids):
    """Largest absolute logit after the last token, with the output layer computed in float32."""
    import torch
    seen, head = {}, model.get_output_embeddings()
    hook = head.register_forward_pre_hook(lambda _, inputs: seen.update(hidden=inputs[0]))
    try:
        with torch.inference_mode():
            model(torch.tensor([ids], device=model.device), logits_to_keep=1)
    finally:
        hook.remove()
    with torch.inference_mode():
        logits = seen["hidden"][0, -1].float() @ head.weight.float().T
        if getattr(head, "bias", None) is not None:
            logits = logits + head.bias.float()
        limit = getattr(model.config.get_text_config(), "final_logit_softcapping", None)
        if limit:
            logits = torch.tanh(logits / limit) * limit
    return float(logits.abs().max())


def main():
    a = arguments(__doc__, "lm")
    lm = load_harness_model(a.model, "bfloat16")
    n = min(a.limit or PROMPTS, PROMPTS)
    samples = sorted(run_harness(lm, ["belebele_tur_Latn"], 5, limit=n)["belebele_tur_Latn"], key=lambda s: s["doc_id"])
    values = [largest_logit(lm.model, lm.tok_encode(s["arguments"][0][0])[-(lm.max_length - 1):]) for s in samples]
    mean = sum(values) / len(values)
    write_csv(a.out / "precision_bf16" / ("logit_scale_%s.csv" % a.model),
              ["model", "mean_max_logit", "max_logit", "bf16_spacing"],
              [[a.model, "%.10g" % mean, "%.10g" % max(values), "%g" % spacing(mean)]])


if __name__ == "__main__":
    main()
