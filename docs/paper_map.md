# Figures and tables of the paper

Every number comes from a file in `results/tables`, which `python -m analysis.build_tables` computes from the
per-question results. `python verify.py` checks that both agree.

## Figures

| Figure | Content | Files | Data | Computed in |
|--:|---|---|---|---|
| 1 | Overview of the study | [PDF](../figures/pdf/fig01_overview.pdf), [PNG](../figures/png/fig01_overview.png) | values of the other figures |  |
| 2 | Numerical precision of log-likelihood scoring | [PDF](../figures/pdf/fig02_precision.pdf), [PNG](../figures/png/fig02_precision.png) | [`precision`](../results/tables/precision.csv), [`logit_scale`](../results/tables/logit_scale.csv) | [`language_models.py`](../analysis/language_models.py) |
| 3 | Capability profile of the seven base models | [PDF](../figures/pdf/fig03_profile.pdf), [PNG](../figures/png/fig03_profile.png) | [`lm_rank_ci`](../results/tables/lm_rank_ci.csv), [`lm_ranks`](../results/tables/lm_ranks.csv), [`lm_scores`](../results/tables/lm_scores.csv) | [`language_models.py`](../analysis/language_models.py) |
| 4 | Paired differences between Bilge-9B and each peer | [PDF](../figures/pdf/fig04_paired.pdf), [PNG](../figures/png/fig04_paired.png) | [`paired_diff`](../results/tables/paired_diff.csv), [`lm_scores`](../results/tables/lm_scores.csv) | [`language_models.py`](../analysis/language_models.py) |
| 5 | Where Bilge-9B differs from its peers | [PDF](../figures/pdf/fig05_items.pdf), [PNG](../figures/png/fig05_items.png) | [`turkishmmlu_subjects`](../results/tables/turkishmmlu_subjects.csv), [`unique_items`](../results/tables/unique_items.csv), [`item_agreement`](../results/tables/item_agreement.csv), [`culture_questions`](../results/tables/culture_questions.csv), [`gmmlu_culture`](../results/tables/gmmlu_culture.csv), [`gmmlu_culture_gap`](../results/tables/gmmlu_culture_gap.csv) | [`language_models.py`](../analysis/language_models.py), [`probes.py`](../analysis/probes.py) |
| 6 | The model card and sensitivity to the protocol | [PDF](../figures/pdf/fig06_reproduction.pdf), [PNG](../figures/png/fig06_reproduction.png) | [`reproduction`](../results/tables/reproduction.csv), [`repetition_penalty`](../results/tables/repetition_penalty.csv), [`prompt_templates`](../results/tables/prompt_templates.csv), [`prompt_templates_all`](../results/tables/prompt_templates_all.csv) | [`language_models.py`](../analysis/language_models.py), [`probes.py`](../analysis/probes.py) |
| 7 | Tokenizer efficiency and morpheme boundaries | [PDF](../figures/pdf/fig07_tokenizer.pdf), [PNG](../figures/png/fig07_tokenizer.png) | [`tokens_flores`](../results/tables/tokens_flores.csv), [`morph_boundary`](../results/tables/morph_boundary.csv) | [`tokenizers.py`](../analysis/tokenizers.py) |
| 8 | Grammatical knowledge | [PDF](../figures/pdf/fig08_morphosyntax.pdf), [PNG](../figures/png/fig08_morphosyntax.png) | [`turblimp`](../results/tables/turblimp.csv), [`invented_roots`](../results/tables/invented_roots.csv), [`turblimp_length`](../results/tables/turblimp_length.csv) | [`language_models.py`](../analysis/language_models.py), [`probes.py`](../analysis/probes.py) |
| 9 | Data familiarity | [PDF](../figures/pdf/fig09_familiarity.pdf), [PNG](../figures/png/fig09_familiarity.png) | [`bpc_gap`](../results/tables/bpc_gap.csv), [`bpc_items`](../results/tables/bpc_items.csv), [`bpc_changed_numbers`](../results/tables/bpc_changed_numbers.csv), [`changed_problems`](../results/tables/changed_problems.csv) | [`familiarity.py`](../analysis/familiarity.py), [`probes.py`](../analysis/probes.py) |
| 10 | Turkish typed without its special letters | [PDF](../figures/pdf/fig10_robustness.pdf), [PNG](../figures/png/fig10_robustness.png) | [`ascii_lm`](../results/tables/ascii_lm.csv), [`tokens_ascii`](../results/tables/tokens_ascii.csv), [`emb_ascii`](../results/tables/emb_ascii.csv) | [`probes.py`](../analysis/probes.py), [`tokenizers.py`](../analysis/tokenizers.py), [`embeddings.py`](../analysis/embeddings.py) |
| 11 | Retrieval from long Turkish contexts | [PDF](../figures/pdf/fig11_longcontext.pdf), [PNG](../figures/png/fig11_longcontext.png) | [`needle_summary`](../results/tables/needle_summary.csv), [`needle_items`](../results/tables/needle_items.csv) | [`probes.py`](../analysis/probes.py) |
| 12 | Calibration of multiple-choice probabilities | [PDF](../figures/pdf/fig12_calibration.pdf), [PNG](../figures/png/fig12_calibration.png) | [`calib_bins`](../results/tables/calib_bins.csv), [`calib_summary`](../results/tables/calib_summary.csv) | [`language_models.py`](../analysis/language_models.py) |
| 13 | Describing real and invented Turkish entities | [PDF](../figures/pdf/fig13_entities.pdf), [PNG](../figures/png/fig13_entities.png) | [`entities`](../results/tables/entities.csv) | [`probes.py`](../analysis/probes.py) |
| 14 | The translation model and three peers | [PDF](../figures/pdf/fig14_translation.pdf), [PNG](../figures/png/fig14_translation.png) | [`mt_chrf_all_pairs`](../results/tables/mt_chrf_all_pairs.csv), [`mt_comet_paired`](../results/tables/mt_comet_paired.csv), [`mt_meta`](../results/tables/mt_meta.csv), [`mt_pronouns`](../results/tables/mt_pronouns.csv), [`mt_pronoun_items`](../results/tables/mt_pronoun_items.csv) | [`translation.py`](../analysis/translation.py) |
| 15 | The embedding model and six peers | [PDF](../figures/pdf/fig15_embedding.pdf), [PNG](../figures/png/fig15_embedding.png) | [`emb_types`](../results/tables/emb_types.csv), [`emb_tasks`](../results/tables/emb_tasks.csv) | [`embeddings.py`](../analysis/embeddings.py) |

## Tables

| Table | Content | LaTeX | Data |
|--:|---|---|---|
| 2 | Turkish benchmarks | [`tab_tr`](../results/tables/latex/tab_tr.tex) | [`lm_scores`](../results/tables/lm_scores.csv), [`lm_avg`](../results/tables/lm_avg.csv) |
| 3 | English benchmarks | [`tab_en`](../results/tables/latex/tab_en.tex) | [`lm_scores`](../results/tables/lm_scores.csv), [`lm_avg`](../results/tables/lm_avg.csv) |
| 4 | Matched tasks in Turkish and English | [`tab_pairs`](../results/tables/latex/tab_pairs.tex) | [`tr_en_pairs`](../results/tables/tr_en_pairs.csv), [`tr_en_ci`](../results/tables/tr_en_ci.csv) |
| 6 | Scores on the sets of the model card | [`tab_repro`](../results/tables/latex/tab_repro.tex) | [`reproduction`](../results/tables/reproduction.csv), [`lm_scores`](../results/tables/lm_scores.csv) |
| 7 | Translation quality on five test sets | [`tab_mt`](../results/tables/latex/tab_mt.tex) | [`mt_scores`](../results/tables/mt_scores.csv), [`mt_meta`](../results/tables/mt_meta.csv) |
| 8 | Embedding models by type of task | [`tab_emb_types`](../results/tables/latex/tab_emb_types.tex) | [`emb_types`](../results/tables/emb_types.csv) |
| A4 | Exact ties in the 16-bit format | [`tab_precision`](../results/tables/latex/tab_precision.tex) | [`precision`](../results/tables/precision.csv) |
| A6 | Averages with intervals and ranks | [`tab_ranks`](../results/tables/latex/tab_ranks.tex) | [`lm_rank_ci`](../results/tables/lm_rank_ci.csv) |
| A7 | Averages under other choices | [`tab_avgvariants`](../results/tables/latex/tab_avgvariants.tex) | [`average_variants`](../results/tables/average_variants.csv) |
| A8 | Difference between Bilge-9B and each peer | [`tab_paired_full`](../results/tables/latex/tab_paired_full.tex) | [`paired_diff`](../results/tables/paired_diff.csv) |
| A9 | Open questions on Turkish culture | [`tab_culture`](../results/tables/latex/tab_culture.tex) | [`culture_questions`](../results/tables/culture_questions.csv) |
| A10 | Scores under changed task settings | [`tab_sens`](../results/tables/latex/tab_sens.tex) | [`sensitivity`](../results/tables/sensitivity.csv), [`include_clean`](../results/tables/include_clean.csv) |
| A11 | Speed of the base models | [`tab_speed`](../results/tables/latex/tab_speed.tex) | [`speed`](../results/tables/speed.csv) |
| A12 | TurBLiMP by phenomenon | [`tab_turblimp`](../results/tables/latex/tab_turblimp.tex) | [`turblimp`](../results/tables/turblimp.csv) |
| A13 | Texts continued word for word | [`tab_cont`](../results/tables/latex/tab_cont.tex) | [`continuation`](../results/tables/continuation.csv) |
| A14 | BLEU of the translation models | [`tab_bleu`](../results/tables/latex/tab_bleu.tex) | [`mt_scores`](../results/tables/mt_scores.csv) |
| A15 | Two halves of WMT18 | [`tab_wmthalves`](../results/tables/latex/tab_wmthalves.tex) | [`mt_origlang_paired`](../results/tables/mt_origlang_paired.csv) |
| A16 | Embedding models on 15 tasks | [`tab_emb_tasks`](../results/tables/latex/tab_emb_tasks.tex) | [`emb_tasks`](../results/tables/emb_tasks.csv) |

Tables 1 and A1 list the models and their commits ([`configs/models.json`](../configs/models.json)); Table A2 lists the
benchmarks ([`run_language_models.py`](../evaluation/run_language_models.py)) and Table A3 the commits of their data
([`configs/datasets.json`](../configs/datasets.json)). The remaining tables contain text.
