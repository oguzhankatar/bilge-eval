"""Write the LaTeX tables from results/tables/*.csv.

    python -m analysis.latex_tables            write results/tables/latex/*.tex
"""
import re
from collections import defaultdict

from .data import CONFIGS, RESULTS, load_json
from .data import rows as read

DATA = RESULTS / "tables"


def rd(name):
    return read(DATA / name)


def f1(x, d=1):
    return ("%." + str(d) + "f") % float(x)


def build():
    """{file name: LaTeX text} of all tables"""
    out = {}
    M = {r["key"]: r for r in rd("models.csv")}
    LM = [r["key"] for r in rd("models.csv") if r["group"] == "lm"]
    MT = [r["key"] for r in rd("models.csv") if r["group"] == "mt"]
    EMB = [r["key"] for r in rd("models.csv") if r["group"] == "emb"]

    # --- main results (Turkish + English)
    S = defaultdict(dict)
    N = {}
    for r in rd("lm_scores.csv"):
        S[r["model"]][r["benchmark"]] = float(r["score"])
        N[r["benchmark"]] = r["n"]
    AVG = {r["model"]: r for r in rd("lm_avg.csv")}
    TRB = ["TurkishMMLU", "INCLUDE-tr", "GlobalPIQA-tr", "TurBLiMP", "Global-MMLU-tr", "Belebele-tr", "XNLI-tr",
           "XCOPA-tr", "XQuAD-tr F1", "ARC-TR*", "HellaSwag-TR*", "PIQA-TR*", "GSM8K-TR*"]
    HEAD = {"TurkishMMLU": "TrMMLU", "INCLUDE-tr": "INCL", "GlobalPIQA-tr": "GPIQA", "TurBLiMP": "TurBL",
            "Global-MMLU-tr": "GMMLU", "Belebele-tr": "Beleb", "XNLI-tr": "XNLI", "XCOPA-tr": "XCOPA",
            "XQuAD-tr F1": "XQuAD", "ARC-TR*": "ARC$^\\ast$", "HellaSwag-TR*": "HS$^\\ast$", "PIQA-TR*": "PIQA$^\\ast$",
            "GSM8K-TR*": "GSM$^\\ast$"}
    ENB = ["MMLU", "ARC-C", "HellaSwag", "PIQA", "WinoGrande", "GSM8K", "TruthfulQA-mc2"]

    def table_rows(benches, avgcol):
        best = {b: max(S[k][b] for k in LM) for b in benches}
        order = sorted(LM, key=lambda k: -float(AVG[k][avgcol]))
        rows = []
        for k in order:
            cells = []
            for b in benches:
                v = S[k][b]
                t = f1(v)
                cells.append(r"\textbf{%s}" % t if abs(v - best[b]) < 1e-9 else t)
            bestavg = max(float(AVG[x][avgcol]) for x in LM)
            a = float(AVG[k][avgcol])
            at = f1(a)
            at = r"\textbf{%s}" % at if abs(a - bestavg) < 1e-9 else at
            pre = r"\rowcolor{bilgerow}" if k.startswith("bilge") else ""
            rows.append(pre + M[k]["short"] + " & " + " & ".join(cells) + " & " + at + r"\\")
        return rows

    tr = [r"\begin{tabular}{@{}l" + "r" * len(TRB) + "r@{}}", r"\toprule",
          r" & \multicolumn{4}{c}{native Turkish} & \multicolumn{5}{c}{cross-lingual (translated)} & "
          r"\multicolumn{4}{c}{publisher sets$^\ast$} & \\",
          r"\cmidrule(lr){2-5}\cmidrule(lr){6-10}\cmidrule(lr){11-14}",
          "model & " + " & ".join(HEAD[b] for b in TRB) + r" & avg\\", r"\midrule"]
    tr += table_rows(TRB, "tr_avg")
    tr += [r"\midrule", r"$n$ & " + " & ".join("{:,}".format(int(N[b])).replace(",", "{,}") for b in TRB) + r" & \\",
           r"\bottomrule", r"\end{tabular}"]
    out["tab_tr.tex"] = ("\n".join(tr) + "\n")
    en = [r"\begin{tabular}{@{}l" + "r" * len(ENB) + "r@{}}", r"\toprule",
          "model & " + " & ".join(b.replace("TruthfulQA-mc2", "TQA-mc2") for b in ENB) + r" & avg\\", r"\midrule"]
    en += table_rows(ENB, "en_avg")
    en += [r"\bottomrule", r"\end{tabular}"]
    out["tab_en.tex"] = ("\n".join(en) + "\n")

    # --- paired differences
    D = rd("paired_diff.csv")
    peers = LM[1:]
    lines = [r"\begin{tabular}{@{}lr" + "c" * len(peers) + "@{}}", r"\toprule",
             r"benchmark & $n$ & " + " & ".join(M[k]["short"] for k in peers) + r"\\", r"\midrule"]
    seen = []
    for r in D:
        if r["benchmark"] not in seen:
            seen.append(r["benchmark"])
    for b in seen:
        cells = []
        n = ""
        for k in peers:
            x = [r for r in D if r["benchmark"] == b and r["peer"] == k]
            if not x:
                cells.append("--")
                continue
            x = x[0]
            n = x["n"]
            t = "%+.1f" % float(x["diff"])
            t = t.replace("-", "$-$")
            ci = "[%+.1f, %+.1f]" % (float(x["lo"]), float(x["hi"]))
            ci = ci.replace("-", "$-$")
            if x["sig"] == "1":
                t = r"\textbf{%s}" % t
            cells.append(r"\shortstack{%s\\[-1pt]{\tiny %s}}" % (t, ci))
        lines.append(b.replace("*", "$^\\ast$") + " & " + "{:,}".format(int(n)).replace(",", "{,}") + " & "
                     + " & ".join(cells) + r"\\[2pt]")
        if b == "GSM8K-TR*":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out["tab_paired_full.tex"] = ("\n".join(lines) + "\n")

    # --- translation
    T = rd("mt_scores.csv")
    sets = ["wmt18_en-tr", "wmt18_tr-en", "flores_en-tr", "flores_tr-en", "eamt_en-tr"]
    SH = {"wmt18_en-tr": r"WMT18 en$\to$tr", "wmt18_tr-en": r"WMT18 tr$\to$en", "flores_en-tr": r"FLORES+ en$\to$tr",
          "flores_tr-en": r"FLORES+ tr$\to$en", "eamt_en-tr": r"EA-MT en$\to$tr"}
    val = {(r["model"], r["set"]): r for r in T}
    lines = [r"\begin{tabular}{@{}l" + "cc" * len(sets) + "c@{}}", r"\toprule",
             " & " + " & ".join(r"\multicolumn{2}{c}{%s}" % SH[s] for s in sets) + r" & EA-MT\\",
             "".join(r"\cmidrule(lr){%d-%d}" % (2 + 2 * i, 3 + 2 * i) for i in range(len(sets))),
             "model & " + " & ".join("chrF++ & COMET" for _ in sets) + r" & M-ETA\\", r"\midrule"]
    bestc = {s: max(float(val[(k, s)]["chrf"]) for k in MT) for s in sets}
    bestm = {s: max(float(val[(k, s)]["comet"]) for k in MT) for s in sets}
    bestmeta = max(float(val[(k, "eamt_en-tr")]["meta"]) for k in MT)
    for k in MT:
        cells = []
        for s in sets:
            c, m = float(val[(k, s)]["chrf"]), float(val[(k, s)]["comet"])
            ct, mt = f1(c), "%.4f" % m
            cells.append(r"\textbf{%s}" % ct if c == bestc[s] else ct)
            cells.append(r"\textbf{%s}" % mt if m == bestm[s] else mt)
        me = float(val[(k, "eamt_en-tr")]["meta"])
        met = f1(me)
        pre = r"\rowcolor{bilgerow}" if k.startswith("bilge") else ""
        lines.append(pre + M[k]["short"] + " & " + " & ".join(cells) + " & "
                     + (r"\textbf{%s}" % met if me == bestmeta else met) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out["tab_mt.tex"] = ("\n".join(lines) + "\n")
    # BLEU
    lines = [r"\begin{tabular}{@{}l" + "r" * len(sets) + "@{}}", r"\toprule", "model & " + " & ".join(SH[s] for s in sets)
             + r"\\", r"\midrule"]
    for k in MT:
        pre = r"\rowcolor{bilgerow}" if k.startswith("bilge") else ""
        lines.append(pre + M[k]["short"] + " & " + " & ".join(
            (r"\textbf{%s}" if float(val[(k, s)]["bleu"]) == max(float(val[(x, s)]["bleu"]) for x in MT) else "%s") % f1(val[(k, s)]["bleu"])
            for s in sets) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out["tab_bleu.tex"] = ("\n".join(lines) + "\n")

    # --- embeddings
    E = rd("emb_tasks.csv")
    tasks = []
    for r in E:
        if r["task"] not in tasks:
            tasks.append(r["task"])
    ev = {(r["model"], r["task"]): float(r["score"]) for r in E}
    ty = {r["task"]: r["type"] for r in E}
    order = sorted(EMB, key=lambda k: -sum(ev[(k, t)] for t in tasks))
    ABBR = {"TurkishMovieSentimentClassification.v2": "Movie sentiment", "TurkishProductSentimentClassification.v2":
            "Product sentiment", "TurkishConstitutionalCourtViolation": "Const. court violation",
            "MassiveIntentClassification": "MASSIVE intent", "MassiveScenarioClassification": "MASSIVE scenario",
            "MultilingualSentimentClassification": "Multilingual sentiment", "SIB200Classification.v3": "SIB-200 classif.",
            "SIB200ClusteringS2S": "SIB-200 clustering", "XNLI": "XNLI pair classif.", "STS22.v2": "STS22",
            "TurHistQuadRetrieval": "TurHistQuAD", "XQuADRetrieval": "XQuAD retrieval", "BelebeleRetrieval":
            "Belebele retrieval", "WebFAQRetrieval": "WebFAQ", "MKQARetrieval": "MKQA"}
    lines = [r"\begin{tabular}{@{}ll" + "r" * len(EMB) + "@{}}", r"\toprule",
             "task & type & " + " & ".join(M[k]["short"] for k in order) + r"\\", r"\midrule"]
    for t in tasks:
        b = max(ev[(k, t)] for k in EMB)
        cells = [(r"\textbf{%s}" % f1(ev[(k, t)])) if ev[(k, t)] == b else f1(ev[(k, t)]) for k in order]
        lines.append(ABBR.get(t, t) + " & " + ty[t].replace("PairClassification", "Pair") + " & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out["tab_emb_tasks.tex"] = ("\n".join(lines) + "\n")
    TY = rd("emb_types.csv")
    tv = {(r["model"], r["type"]): float(r["score"]) for r in TY}
    types = ["Classification", "Clustering", "PairClassification", "Retrieval", "STS"]
    mean_t = {k: sum(tv[(k, t)] for t in types) / len(types) for k in EMB}
    order = sorted(EMB, key=lambda k: -mean_t[k])
    lines = [r"\begin{tabular}{@{}lrr" + "r" * len(types) + "rrr@{}}", r"\toprule",
             "model & params & dim & " + " & ".join(t.replace("PairClassification", "Pair cl.").replace(
                 "Classification", "Class.") for t in types) + r" & \shortstack[r]{mean of\\types} & \shortstack[r]{mean of\\tasks} & \shortstack[r]{mean\\rank}\\", r"\midrule"]
    TK = defaultdict(dict)
    for r in rd("emb_tasks.csv"):
        TK[r["task"]][r["model"]] = float(r["score"])
    PM = {k: sum(TK[t][k] for t in TK) / len(TK) for k in EMB}
    MR = {k: sum(1 + sum(TK[t][x] > TK[t][k] for x in EMB) for t in TK) / len(TK) for k in EMB}
    for k in order:
        cells = []
        for t in types:
            b = max(tv[(x, t)] for x in EMB)
            cells.append(r"\textbf{%s}" % f1(tv[(k, t)]) if tv[(k, t)] == b else f1(tv[(k, t)]))
        bm = max(mean_t.values())
        mt = f1(mean_t[k], 1)
        pre = r"\rowcolor{bilgerow}" if k.startswith("bilge") else ""
        lines.append(pre + M[k]["short"] + " & " + M[k]["params_b"] + "B & " + "{:,}".format(int(M[k]["dimension"])).replace(",", "{,}") + " & " + " & ".join(cells)
                     + " & " + (r"\textbf{%s}" % mt if mean_t[k] == bm else mt)
                     + " & " + (r"\textbf{%s}" if PM[k] == max(PM.values()) else "%s") % f1(PM[k], 1)
                     + " & " + (r"\textbf{%s}" if MR[k] == min(MR.values()) else "%s") % f1(MR[k], 1) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out["tab_emb_types.tex"] = ("\n".join(lines) + "\n")

    # --- reproduction of the model card scores
    CARD = {k: tuple(v.values()) for k, v in load_json(CONFIGS / "model_card_scores.json")["scores"].items()}
    AV = {(r["benchmark"], r["metric"], r["model"]): float(r["score"]) for r in rd("acc_variants.csv")}
    lines = [r"\begin{tabular}{@{}l" + "r" * 13 + "@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{ARC-TR$^\ast$} & \multicolumn{3}{c}{HellaSwag-TR$^\ast$} & \multicolumn{3}{c}{PIQA-TR$^\ast$} & "
             r"\multicolumn{2}{c}{GSM8K-TR$^\ast$} & \multicolumn{2}{c}{mean}\\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-12}\cmidrule(l){13-14}",
             r"model & card & acc & norm & card & acc & norm & card & acc & norm & card & ours & card & ours\\", r"\midrule"]
    for k in ("bilge_9b_base", "gemma2_9b", "qwen3_8b_base", "glm4_9b", "qwen35_9b_base", "llama31_8b", "cosmos_tr_llama_8b"):
        c = CARD.get(k)
        cell = []
        for i, bm in enumerate(("ARC-TR*", "HellaSwag-TR*", "PIQA-TR*")):
            cell += [f1(c[i]) if c else "--", f1(AV[(bm, "acc", k)]), f1(AV[(bm, "acc_norm", k)])]
        cell += [f1(c[3]) if c else "--", f1(S[k]["GSM8K-TR*"]), f1(c[4]) if c else "--", f1(AVG[k]["tr_bilgem_avg"])]
        if k == "qwen35_9b_base":
            lines.append(r"\midrule")
        lines.append((r"\rowcolor{bilgerow}" if k == "bilge_9b_base" else "") + M[k]["short"] + " & " + " & ".join(cell) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out["tab_repro.tex"] = ("\n".join(lines) + "\n")

    # --- matched Turkish-English pairs
    P = rd("tr_en_pairs.csv")
    pr = [("Global-MMLU-tr", "MMLU", "Global-MMLU-tr / MMLU"), ("ARC-TR*", "ARC-C", r"ARC-TR$^\ast$ / ARC-C"),
          ("PIQA-TR*", "PIQA", r"PIQA-TR$^\ast$ / PIQA"), ("GSM8K-TR*", "GSM8K", r"GSM8K-TR$^\ast$ / GSM8K")]
    pv = {(r["model"], r["tr"]): r for r in P}
    CIP = {(r["model"], r["pair"]): r for r in rd("tr_en_ci.csv")}
    lines = [r"\begin{tabular}{@{}l" + "rrr" * 4 + "rrr@{}}", r"\toprule",
             " & " + " & ".join(r"\multicolumn{3}{c}{%s}" % x[2] for x in pr) + r" & \multicolumn{3}{c}{mean of the four pairs}\\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}\cmidrule(l){14-16}", "model & " + " & ".join(["TR & EN & diff."] * 5) + r"\\", r"\midrule"]
    sg = lambda v: ("%+.1f" % v).replace("-", "$-$").replace("+", "$+$") if abs(v) >= .05 else "0.0"
    for k in LM:
        c, d = [], []
        for t, e, _ in pr:
            r = pv[(k, t)]
            d.append(float(r["diff"]))
            c += [f1(r["tr_score"]), f1(r["en_score"]), sg(d[-1])]
        lines.append((r"\rowcolor{bilgerow}" if k.startswith("bilge") else "") + M[k]["short"] + " & " + " & ".join(c) + " & %s & %s & %s [%s, %s]" % (
            f1(sum(float(pv[(k, t)]["tr_score"]) for t, _, _ in pr) / 4), f1(sum(float(pv[(k, t)]["en_score"]) for t, _, _ in pr) / 4), sg(sum(d) / 4),
            sg(float(CIP[(k, "mean")]["lo"])), sg(float(CIP[(k, "mean")]["hi"]))) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out["tab_pairs.tex"] = ("\n".join(lines) + "\n")

    # --- rank intervals
    RC = rd("lm_rank_ci.csv")
    rc = {(r["average"], r["model"]): r for r in RC}
    cols = [("tr_avg", "13 Turkish"), ("tr12_avg", r"12 Turkish$^\dagger$"), ("tr_native_avg", "native (4)"), ("tr_xling_avg", "cross-lingual (5)"),
            ("tr_bilgem_avg", r"publisher$^\ast$ (4)"), ("en_avg", "7 English")]
    lines = [r"\begin{tabular}{@{}l" + "c" * len(cols) + "@{}}", r"\toprule", "model & " + " & ".join(c for _, c in cols) + r"\\", r"\midrule"]
    for k in sorted(LM, key=lambda k: -float(AVG[k]["tr_avg"])):
        c = []
        for a_, _ in cols:
            r = rc[(a_, k)]
            rk = r["rank_lo"] if r["rank_lo"] == r["rank_hi"] else r["rank_lo"] + "--" + r["rank_hi"]
            c.append(r"\shortstack{%s {\scriptsize[%s, %s]}\\[-1pt]{\scriptsize rank %s (%s)}}" % (f1(r["score"]), f1(r["lo"]), f1(r["hi"]), r["rank"], rk))
        lines.append((r"\rowcolor{bilgerow}" if k.startswith("bilge") else "") + M[k]["short"] + " & " + " & ".join(c) + r"\\[3pt]")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out["tab_ranks.tex"] = ("\n".join(lines) + "\n")

    # --- sensitivity of single benchmarks
    SE = {r["model"]: r for r in rd("sensitivity.csv")}
    for r in rd("include_clean.csv"):
        SE[r["model"]][r["setting"]] = r["not_shared_419"]
    rows = [("INCLUDE-tr, released template, 0-shot", "released_0"), ("INCLUDE-tr, corrected template, 0-shot", "corrected_0"), ("INCLUDE-tr, corrected template, 5-shot", "corrected_5"),
            None, ("INCLUDE-tr, all 548 questions, released template, 0-shot", "include_0"), ("INCLUDE-tr, all 548 questions, corrected template, 0-shot", "include_fix0"), ("INCLUDE-tr, all 548 questions, corrected template, 5-shot", "include_fix5"),
            None, (r"HellaSwag-TR$^\ast$, marks removed", "hs"), (r"HellaSwag-TR$^\ast$, section marks replaced by full stops", "hs_fix"), None, ("XNLI-tr, validation split (2{,}490)", "xnli_val"),
            ("XNLI-tr, test split (5{,}010)", "xnli_test"), None, (r"GSM8K-TR$^\ast$, up to 384 new tokens", "gsmtr_384"), (r"GSM8K-TR$^\ast$, up to 768 new tokens", "gsmtr_768"),
            (r"GSM8K-TR$^\ast$, flexible extraction", "gsmtr_flex"), None, ("GSM8K, up to 256 new tokens", "gsmen_256"), ("GSM8K, up to 768 new tokens", "gsmen_768"), None, ("XQuAD-tr, F1", "xquad_f1"), ("XQuAD-tr, F1 with normalized i", "xquad_f1tr"), ("XQuAD-tr, exact match", "xquad_em")]
    lines = [r"\begin{tabular}{@{}l" + "r" * 7 + "@{}}", r"\toprule", "setting & " + " & ".join(M[k]["short"] for k in LM) + r"\\", r"\midrule"]
    for r in rows:
        lines.append(r"\midrule" if r is None else r[0] + " & " + " & ".join(f1(SE[k][r[1]]) for k in LM) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out["tab_sens.tex"] = ("\n".join(lines) + "\n")

    # --- effect of numeric precision
    PR = {(r["model"], r["task"]): r for r in rd("precision.csv")}
    tk = ["TurkishMMLU", "Global-MMLU-tr", "INCLUDE-tr", "Belebele-tr", "XNLI-tr", "GlobalPIQA-tr", "PIQA-TR*", "TurBLiMP", "XCOPA-tr"]
    lines = [r"\begin{tabular}{@{}l" + "rr" * 7 + "@{}}", r"\toprule", " & " + " & ".join(r"\multicolumn{2}{c}{%s}" % M[k]["short"] for k in LM) + r"\\",
             "".join(r"\cmidrule(lr){%d-%d}" % (2 + 2 * i, 3 + 2 * i) for i in range(7)), "benchmark & " + " & ".join(["ties & change"] * 7) + r"\\", r"\midrule"]
    for t in tk:
        lines.append(t.replace("*", r"$^\ast$") + " & " + " & ".join(f1(PR[(k, t)]["tie_pct"]) + " & " + sg(float(PR[(k, t)]["delta"])) for k in LM) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out["tab_precision.tex"] = ("\n".join(lines) + "\n")

    # --- continuation probe
    CO = {(r["model"], r["set"]): r for r in rd("continuation.csv")}
    st = [("gsm8k_tr_test", r"GSM8K-TR$^\ast$ test"), ("gsm8k_tr_train", r"GSM8K-TR$^\ast$ training, length-matched"), ("gsm8k_tr_train_unfiltered", r"GSM8K-TR$^\ast$ training, random"),
          ("gsm8k_en_test", "GSM8K test"), ("gsm8k_en_train", "GSM8K training, length-matched")]
    lines = [r"\begin{tabular}{@{}lr" + "r" * 7 + "@{}}", r"\toprule", "texts & $n$ & " + " & ".join(M[k]["short"] for k in LM) + r"\\", r"\midrule"]
    for s_, lab in st:
        lines.append(lab + " & " + CO[(LM[0], s_)]["n"] + " & " + " & ".join("%s / %s" % (f1(CO[(k, s_)]["pct_first8"]), f1(CO[(k, s_)]["pct_any8"])) for k in LM) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out["tab_cont.tex"] = ("\n".join(lines) + "\n")

    # --- speed
    SP = {r["model"]: r for r in rd("speed.csv")}
    lines = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule", r" & & \multicolumn{2}{c}{reading, s per 1{,}000 words} & \multicolumn{2}{c}{writing 256 tokens}\\",
             r"\cmidrule(lr){3-4}\cmidrule(l){5-6}", r"model & reading, tokens/s & batch 1 & batch 16 & seconds & Turkish words\\", r"\midrule"]
    for k in LM:
        r = SP[k]
        lines.append((r"\rowcolor{bilgerow}" if k.startswith("bilge") else "") + M[k]["short"] + " & " + "{:,.0f}".format(float(r["prefill_tok_s"])).replace(",", "{,}") + " & " + f1(r["s_per_1k_words_bs1"], 2) + " & "
                     + f1(r["s_per_1k_words_bs16"], 3) + " & " + f1(r["gen_s_256_bs1"]) + " & " + r["words_per_256"] + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out["tab_speed.tex"] = ("\n".join(lines) + "\n")

    # --- TurBLiMP by phenomenon
    TB = rd("turblimp.csv")
    tbv = {(r["model"], r["phenomenon"]): float(r["acc"]) for r in TB}
    ph = sorted({r["phenomenon"] for r in TB})
    lines = [r"\begin{tabular}{@{}l" + "r" * len(LM) + "@{}}", r"\toprule",
             "phenomenon & " + " & ".join(M[k]["short"] for k in LM) + r"\\", r"\midrule"]
    for p in ph:
        b = max(tbv[(k, p)] for k in LM)
        lines.append(p.replace("_", " ").replace("npi", "NPI") + " & " + " & ".join(
            (r"\textbf{%s}" % f1(tbv[(k, p)])) if tbv[(k, p)] == b else f1(tbv[(k, p)]) for k in LM) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out["tab_turblimp.tex"] = ("\n".join(lines) + "\n")

    # --- culture probe questions
    C = rd("culture_questions.csv")
    qs = []
    for r in C:
        if r["item"] not in [q[0] for q in qs]:
            qs.append((r["item"], r["question"]))
    cm = LM
    cv = {(r["item"], r["model"]): r for r in C}
    lines = [r"\begin{tabular}{@{}rp{6.6cm}" + "c" * 7 + "@{}}", r"\toprule",
             r"\# & question (Turkish) & " + " & ".join(M[k]["short"] for k in cm) + r"\\", r"\midrule"]
    for i, q in qs:
        marks = [r"\cmark" if cv[(i, k)]["correct"] == "1" else r"\xmark" for k in cm]
        qq = re.sub(r'"([^"]*)"', r"``\1''", q.replace("&", r"\&")).replace("...", r"\ldots{}")
        qq = qq.translate(str.maketrans("\u00e2\u00ee\u00fb", "aiu"))
        lines.append(i + " & " + qq + " & " + " & ".join(marks) + r"\\")
    tot = [sum(int(cv[(i, k)]["correct"]) for i, _ in qs) for k in cm]
    lines += [r"\midrule", r" & correct (of %d) & " % len(qs) + " & ".join(str(t) for t in tot) + r"\\",
              r"\bottomrule", r"\end{tabular}"]
    out["tab_culture.tex"] = ("\n".join(lines) + "\n")

    # --- averages under other choices
    LAB = [("main", "main setting"), ("ARC letters", r"ARC-TR$^\ast$ with lettered options, five examples"),
           ("plain acc for 4 normalized", "accuracy instead of length-normalized accuracy"),
           ("xcopa norm", "length-normalized accuracy for XCOPA-tr"), ("turblimp per token", "TurBLiMP with the score per token"),
           ("without turblimp", "without TurBLiMP"), ("without gsm", r"without GSM8K-TR$^\ast$"),
           ("without publisher", r"without the four publisher sets$^\ast$"),
           ("include all", "INCLUDE-tr with all 548 questions, shared ones included"),
           ("bf16", "bf16 instead of float32 for the seven sets scored by accuracy"),
           ("pub main", "main setting"), ("pub plain", "accuracy instead of length-normalized accuracy"),
           ("pub letters", r"ARC-TR$^\ast$ with lettered options, five examples")]
    AV2 = {r["variant"]: r for r in rd("average_variants.csv")}
    lines = [r"\begin{tabular}{@{}l" + "r" * 7 + "c@{}}", r"\toprule", "setting & " + " & ".join(M[k]["short"] for k in LM) + r" & \shortstack{rank of\\Bilge-9B}\\", r"\midrule",
             r"\multicolumn{9}{@{}l}{\emph{Average over the Turkish benchmarks}}\\"]
    for key, lab in LAB:
        if key == "pub main":
            lines += [r"\midrule", r"\multicolumn{9}{@{}l}{\emph{Average over the four sets of the publisher$^\ast$}}\\"]
        r = AV2[key]
        b = max(float(r[k]) for k in LM)
        lines.append(lab + " & " + " & ".join((r"\textbf{%s}" if float(r[k]) == b else "%s") % f1(r[k]) for k in LM) + " & " + r["bilge_rank"] + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out["tab_avgvariants.tex"] = ("\n".join(lines) + "\n")

    # --- WMT18 by original language
    H = {(r["model"], r["set"], r["written_in"]): r for r in rd("mt_origlang_paired.csv")}
    sg3 = lambda v, d: ("%+.*f" % (d, float(v))).replace("-", "$-$").replace("+", "$+$")
    lines = [r"\begin{tabular}{@{}lllrr@{}}", r"\toprule", r"direction & first written in & peer & chrF++ & COMET ($\times100$)\\", r"\midrule"]
    for st, lab in (("wmt18_en-tr", "English to Turkish"), ("wmt18_tr-en", "Turkish to English")):
        for w, wl in (("en", "English"), ("tr", "Turkish")):
            for i, k in enumerate(x for x in MT if not x.startswith("bilge")):
                r = H[(k, st, w)]
                c = []
                for a, s, d in (("chrf", 1, 1), ("comet", 100, 1)):
                    v = [s * float(r[a + x]) for x in ("_diff", "_lo", "_hi")]
                    z = "%s [%s, %s]" % tuple(sg3(x, 2 if a == "comet" else 1) for x in v)
                    c.append(r"\textbf{\boldmath %s}" % z if v[1] > 0 or v[2] < 0 else z)
                lines.append((lab if i == 0 and w == "en" else "") + " & " + (wl if i == 0 else "") + " & " + M[k]["short"] + " & " + " & ".join(c) + r"\\")
            lines.append(r"\addlinespace[3pt]" if w == "en" else (r"\midrule" if st.endswith("en-tr") else ""))
    lines = [x for x in lines if x] + [r"\bottomrule", r"\end{tabular}"]
    out["tab_wmthalves.tex"] = ("\n".join(lines) + "\n")
    return out


if __name__ == "__main__":
    folder = DATA / "latex"
    folder.mkdir(parents=True, exist_ok=True)
    tables = build()
    for file, text in tables.items():
        (folder / file).write_bytes(text.encode("utf-8"))
    print(len(tables), "LaTeX tables written to", folder)
