<p align="center"><img src="assets/banner.svg" alt="bilge-eval: one protocol for the Bilge Turkish-first open models" width="100%"></p>

<p align="center">
<a href="https://github.com/oguzhankatar/bilge-eval/actions/workflows/verify.yml"><img src="https://github.com/oguzhankatar/bilge-eval/actions/workflows/verify.yml/badge.svg" alt="state of the automatic check"></a>
<img src="https://img.shields.io/badge/python-3.10%2B-E30A17?labelColor=FFFFFF" alt="Python 3.10 or newer">
<a href="LICENSE"><img src="https://img.shields.io/badge/code-MIT-E30A17?labelColor=FFFFFF" alt="code: MIT license"></a>
<a href="LICENSE-DATA.md"><img src="https://img.shields.io/badge/data-CC%20BY%204.0-E30A17?labelColor=FFFFFF" alt="data: CC BY 4.0 license"></a>
</p>

<p align="center">
<a href="#check-the-results">Check the results</a> &nbsp;◆&nbsp;
<a href="#results">Results</a> &nbsp;◆&nbsp;
<a href="#contents">Contents</a> &nbsp;◆&nbsp;
<a href="#run-the-models-again">Run the models again</a> &nbsp;◆&nbsp;
<a href="docs/paper_map.md">Figures and tables</a> &nbsp;◆&nbsp;
<a href="#citation">Citation</a>
</p>

Code, task definitions, probe sets and per-question results of **An Independent Single-Protocol Evaluation of the Bilge
Turkish-First Open Models**. Bilge is a family of open-weight models published by BİLGEM, the informatics and information
security research centre of TÜBİTAK. Its base, translation and embedding models are compared with 15 open peers under
identical prompts, scoring and statistics.

## Check the results

No graphics card, model or download of a data set is needed. The check takes about one minute.

```bash
git clone https://github.com/oguzhankatar/bilge-eval
cd bilge-eval
pip install -r requirements.txt
python verify.py
```

`verify.py` starts from the stored model outputs and repeats every later step:

| Step | What is compared |
|---|---|
| Files | SHA-256 of every configuration, probe and result file |
| Questions | the same 73,030 questions for each of the seven base models; 72,901 of them enter the main results |
| Matched questions | every Turkish question of four sets paired with its English original |
| Scores | all 511,210 benchmark answers and 73,405 answers under changed settings, scored again from log-likelihoods and generated texts |
| Probe sets | suffixed words, sentence pairs and changed answers, generated again from their rules |
| Tables | 65 tables with averages, intervals and tests, computed again and compared cell by cell |
| LaTeX | 18 tables of the paper, written again from the computed tables |

The last line is `All checks passed.` The same command runs automatically on every change of this repository.

## Results

<p align="center"><img src="assets/overview.svg" alt="Turkish average, tokens per Turkish word, entity names translated correctly and Turkish text embedding; Bilge models in red" width="100%"></p>

### Base language models

<p align="center"><img src="assets/scores.svg" alt="Scores of seven base models on 20 benchmarks; Bilge-9B-base in red" width="100%"></p>

| Model | Turkish average | Rank (95% interval) | English average | TurBLiMP | Tokens per Turkish word |
|---|--:|:-:|--:|--:|--:|
| Qwen3.5-9B-Base | 69.8 | 1 (1 to 1) | 74.2 | 82.8 | 2.23 |
| gemma-2-9b | 66.8 | 2 (2 to 2) | 71.2 | 91.7 | 2.15 |
| glm-4-9b | 65.3 | 3 (3 to 5) | 72.8 | 88.4 | 2.53 |
| **Bilge-9B-base** | 65.0 | 4 (3 to 5) | 60.2 | 95.4 | 1.41 |
| Qwen3-8B-Base | 64.9 | 5 (3 to 5) | 73.8 | 69.2 | 2.54 |
| Llama-3.1-8B | 60.6 | 6 (6 to 7) | 65.7 | 90.4 | 2.16 |
| Cosmos Turkish-Llama-8B | 60.4 | 7 (6 to 7) | 67.8 | 93.3 | 2.16 |

Averages in %: 13 Turkish and 7 English benchmarks. INCLUDE-tr counts the 419 of its 548 questions that do not
occur in TurkishMMLU; results with all questions: [`include_clean.csv`](results/tables/include_clean.csv). TurBLiMP: grammatical minimal pairs. Single scores:
[`lm_scores.csv`](results/tables/lm_scores.csv); paired tests against each peer:
[`paired_diff.csv`](results/tables/paired_diff.csv).

### Translation models

| Model | FLORES+ en→tr | FLORES+ tr→en | WMT18 en→tr | WMT18 tr→en | Entity names (M-ETA, 95% interval) |
|---|--:|--:|--:|--:|--:|
| **Bilge-gemma3-27B-translate** | 57.1 | 64.5 | 54.1 | 58.8 | 44.1 (41.5 to 46.8) |
| gemma-3-27b-it | 57.6 | 63.3 | 53.3 | 57.9 | 33.7 (31.2 to 36.2) |
| translategemma-27b-it | 55.2 | 61.8 | 50.9 | 56.9 | 36.4 (33.9 to 38.9) |
| Qwen3.5-27B | 57.0 | 62.5 | 52.7 | 57.6 | 32.9 (30.4 to 35.4) |

chrF++ on FLORES+ and WMT18; M-ETA is the share of entity names translated correctly on 1,375 sentences. BLEU and
COMET-22: [`mt_scores.csv`](results/tables/mt_scores.csv).

### Embedding models

| Model | Parameters (billions) | Classification | Clustering | Pair classification | Similarity | Retrieval | Mean |
|---|--:|--:|--:|--:|--:|--:|--:|
| Qwen3-Embedding-4B | 4.00 | 70.2 | 55.3 | 83.7 | 75.7 | 63.4 | 69.6 |
| **Bilge-embedding-1B** | 1.27 | 70.0 | 56.1 | 82.5 | 68.4 | 64.6 | 68.3 |
| multilingual-e5-large-instruct | 0.56 | 70.3 | 58.8 | 76.2 | 69.9 | 62.0 | 67.4 |
| turkish-e5-large | 0.56 | 69.1 | 57.2 | 74.3 | 68.9 | 65.1 | 66.9 |
| embeddinggemma-300m | 0.30 | 70.3 | 43.7 | 81.1 | 69.2 | 62.2 | 65.3 |
| Qwen3-Embedding-0.6B | 0.60 | 63.4 | 49.6 | 75.1 | 72.1 | 56.7 | 63.4 |
| bge-m3 | 0.57 | 67.9 | 36.1 | 80.4 | 69.8 | 62.2 | 63.3 |

Mean main score (× 100) on 15 Turkish tasks of the Massive Text Embedding Benchmark (MTEB). Scores per task:
[`emb_tasks.csv`](results/tables/emb_tasks.csv).

## Contents

| Folder | Contents |
|---|---|
| [`evaluation/`](evaluation) | running the models, scoring, probes; [`evaluation/tasks/`](evaluation/tasks) holds the task files of the four sets of the publisher, XQuAD-tr and all changed settings |
| [`analysis/`](analysis) | bootstrap intervals, paired tests, corrections for multiple comparisons, every table |
| [`figures/`](figures) | the figures of the paper as PDF and PNG |
| [`probes/`](probes) | the probe sets of the study |
| [`results/`](results) | predictions, log-likelihoods, generated texts and scores for every question; [`results/tables/`](results/tables) holds the data behind every figure and table |
| [`configs/`](configs) | models and data sets with the exact commit that was used |
| [`docs/`](docs) | [figures and tables of the paper](docs/paper_map.md), [file formats](docs/data_format.md) |

### Probe sets

| Set | Size | File |
|---|---|---|
| Culture questions | 33 questions with accepted answers | [`culture_questions.json`](probes/culture_questions.json) |
| Suffixed words | 390 words with morpheme boundaries | [`suffixed_words.csv`](probes/suffixed_words.csv) |
| Invented roots | 230 invented and 40 real roots, 1,874 sentence pairs | [`invented_roots.csv`](probes/invented_roots.csv) |
| Entities | 35 real and 35 invented entities, three prompts | [`entities.json`](probes/entities.json) |
| Changed problems | 160 problems derived from GSM8K-TR with changed numbers (`included`: true) | [`changed_problems/`](probes/changed_problems) |
| Changed numbers | 175 problems with other numbers, for text familiarity | [`changed_numbers.jsonl`](probes/changed_numbers.jsonl) |
| Pronoun sentences | 60 Turkish sentences with the pronoun "o" | [`pronoun_sentences.csv`](probes/pronoun_sentences.csv) |

## Run the models again

The models were run on one NVIDIA H100 NVL with 94 GB of memory. Install the packages of
[`requirements-eval.txt`](requirements-eval.txt) and accept the terms of the gated models on Hugging Face first.

```bash
python -m evaluation.run_language_models --model bilge_9b_base        # 20 benchmarks
python -m evaluation.run_probes --model bilge_9b_base                 # all probes
python -m evaluation.run_text_familiarity --model bilge_9b_base       # predictability of benchmark texts
python -m evaluation.run_translation --model bilge_27b_translate      # five translation sets, pronouns
python -m evaluation.run_embeddings --model bilge_embedding_1b        # 15 embedding tasks
python -m evaluation.run_tokenizers                                   # tokens and suffix boundaries
python compare_runs.py                                                # new run against the published results
```

Add `--limit 20` for a short trial run and `--help` for all options; model names are the keys of
[`configs/models.json`](configs/models.json). New outputs go to `runs/` and never overwrite `results/`.

| Setting | Value |
|---|---|
| Log-likelihoods | float32 for weights, output layer and softmax; with bfloat16 up to half of the questions end in an exact tie |
| Generation | greedy, repetition penalty 1.0, bfloat16 |
| Prompts | identical text for all base models, fixed example seed |
| Sources | every model and data set at a fixed commit |
| Intervals | paired bootstrap with 5,000 samples, seed 0 |
| Tests | McNemar and sign flip tests, Holm correction |

Tables only:

```bash
python -m analysis.build_tables     # results/tables/*.csv
python -m analysis.latex_tables     # results/tables/latex/*.tex
```

## License

The code is available under the [MIT license](LICENSE), the probe sets and results under
[CC BY 4.0](LICENSE-DATA.md). Parts derived from other data sets keep the license of their source. This repository does
not contain model weights. Please use the probe sets and the per-question results for evaluation only and not for training.

This is an independent study. It is not affiliated with or endorsed by TÜBİTAK BİLGEM or the publishers of the other
models. "Bilge" is used only to name the models that were evaluated, and their output is not a statement of TÜBİTAK.

## Citation

If you use this repository, please cite the paper ([arXiv:2612.28365](https://arxiv.org/abs/2612.28365)):

```bibtex
@misc{katar2026bilge,
  title         = {An Independent Single-Protocol Evaluation of the Bilge Turkish-First Open Models},
  author        = {Katar, Oguzhan and Yilmaz, Emre and Ulas, Mustafa and Yildirim, Ozal},
  year          = {2026},
  eprint        = {2612.28365},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  doi           = {10.48550/arXiv.2612.28365},
  url           = {https://arxiv.org/abs/2612.28365}
}
```
