# File formats

All tables are UTF-8 with commas and a header; files that end in `.gz` are compressed with gzip.

```python
import pandas as pd
answers = pd.read_csv("results/language_models/bilge_9b_base/turkishmmlu.csv.gz")
print(answers["acc"].mean())
```

A question is identified by `task` and `doc_id`, its task in the evaluation harness and its position in that task. The
text of the questions belongs to their publishers and is not included; `prompt_sha1` in `results/items/` is the SHA-1 of
the complete prompt, which confirms that a new run sends exactly the same text.

## Language models

| File | Columns |
|---|---|
| `results/items/<benchmark>.csv.gz` | `gold` correct option; `option_chars`, `option_bytes` length of every option, separated by semicolons; `prompt_sha1`; for XQuAD-tr `answer` accepted answer and `passage`; for ARC-TR and GSM8K-TR `english_doc_id` position of the same question in the English set; for GSM8K-TR `gold_answer` reference number |
| `results/language_models/<model>/<benchmark>.csv.gz`, multiple choice | `prediction` option with the highest likelihood; `acc` 1 if it is correct; `acc_norm` the same after division by the length of the option; `log_likelihoods` of all options |
| the same, GSM8K sets | `response` generated text; `correct` number after the answer mark, compared with the reference by value; `correct_flexible` last number in the text |
| the same, XQuAD-tr | `response` generated text; `f1`, `exact_match`; `f1_turkish_i` F1 after Turkish lower-casing |
| `results/precision_bf16/<model>.csv.gz` | the multiple-choice sets in Turkish scored with bfloat16 |

## Probes

| File | Columns |
|---|---|
| `results/probes/ascii/` | `correct`, `correct_ascii` with Turkish letters and with ASCII letters |
| `results/probes/prompt_templates/` | `template`, `shots`, `seed`, `acc`, `acc_norm` |
| `results/probes/invented_roots/` | `pair` line in `probes/invented_roots.csv`; log-probability of both sentences |
| `results/probes/changed_problems/` | `problems` original or changed; `response`; `correct` |
| `results/probes/entities.csv.gz` | `prompt` set of examples (A, B, C); `real`; `answer`; `declined`; `copies_example` |
| `results/probes/needle.csv.gz` | `length` nominal context in tokens; `depth` position of the fact; `found` |
| `results/probes/culture_questions.csv` | `answer`; `matches_key`; `correct` |
| `results/text_familiarity/bits_per_character/` | `log_probability`, `tokens`, `characters` of each text |
| `results/text_familiarity/continuation/` | `reference` and `generated` second half; `matched_prefix_words`; `any_8_words` |

## Translation and embedding models

| File | Columns |
|---|---|
| `results/translations/<model>/<set>.csv.gz` | `translation`; `comet`; `chrf_statistics`, `bleu_statistics` counts of the sentence, from which the scores of the set are computed; `entity_found`; `written_in` original language of the sentence |
| `results/translations/pronouns.csv` | `translation` and its `pronoun` |
| `results/embeddings.csv` | `score` per model and task; `input` clean or ASCII |
| `results/tokenizers/` | token, word and character counts; agreement with suffix boundaries |
