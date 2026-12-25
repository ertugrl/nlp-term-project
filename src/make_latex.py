"""Generate the LaTeX tables of the report from results/ (run after evaluate.py, make_tables.py, analysis.py).

    python src/make_latex.py            -> report/tables/     (English report)
    python src/make_latex.py --lang tr  -> report/tables_tr/  (Turkish report)

Rows whose runs are missing are skipped, so this can be re-run as experiments finish.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from dico.common import RESULTS, ROOT, TRACKS

METRICS = ["weighted_f1", "soft_cons", "hard_cons"]
SUMMARY = json.loads((RESULTS / "summary.json").read_text())["dev"]
BASE = json.loads((RESULTS / "baselines" / "scores_dev.json").read_text())
ANALYSIS = json.loads((RESULTS / "analysis.json").read_text()) if (RESULTS / "analysis.json").exists() else {}

STRINGS = {
    "en": {
        "random": "Random",
        "const": "Constant \\EQ",
        "joint_row": "\\quad + joint decoding",
        "ens": "mDeBERTa-NLI 3-seed ens.",
        "mixed": "Mixed",
        "avg": "Average",
        "system": "System",
        "dec": "Dec.",
        "indep": "indep",
        "joint": "joint",
        "ok": "OK",
        "inc": "Inc.",
        "wrong": "Wrong",
        "train_data": "Training data",
        "in_track": "In-track",
        "en_only": "EN only",
        "pooled": "Pooled",
        "cap_main": "Dev results (\\%). Learned systems: mean over 3 seeds (std.\\ in Appendix~\\ref{app:std}); "
        "the \\emph{3-seed ens.} rows are a single ensemble (averaged probabilities), not a mean. "
        "\\emph{joint}: joint decoding (Eq.~\\ref{eq:joint}). Bold: best learned in-track value (pooled: Table~\\ref{tab:transfer}). "
        "Last row: diagnostic exploiting O2.",
        "cap_err": "Gold reversible pairs (\\%, dev, mean over tracks and seeds): both correct (OK), a direction predicted \\NO, "
        "inconsistent (Inc.), consistent but wrong. F1\\textsubscript{\\NO}: instance-level F1.",
        "cap_transfer": "Dev F1\\,/\\,HardCons (\\%) of mDeBERTa, joint decoding, 3 seeds. EN only is zero-shot on ES, EU, Mixed; "
        "on EN it reruns the in-track configuration (gap: GPU non-determinism). Full: Table~\\ref{tab:transfer_full}.",
        "cap_transfer_full": "Cross-lingual transfer of mDeBERTa on dev (\\%), mean $\\pm$ std.\\ over three seeds, "
        "with independent and joint decoding. Training data as in Table~\\ref{tab:transfer}.",
        "cap_std": "Dev results (\\%), mean $\\pm$ sample standard deviation over three seeds.",
    },
    "tr": {
        "random": "Rastgele",
        "const": "Sabit \\EQ",
        "joint_row": "\\quad + ortak çözümleme",
        "ens": "mDeBERTa-NLI, 3 tohum topluluğu",
        "mixed": "Karma",
        "avg": "Ortalama",
        "system": "Sistem",
        "dec": "Çöz.",
        "indep": "ayrı",
        "joint": "ortak",
        "ok": "Doğru",
        "inc": "Tuts.",
        "wrong": "Yanlış",
        "train_data": "Eğitim verisi",
        "in_track": "Kendi verisi",
        "en_only": "Yalnız EN",
        "pooled": "Birleşik",
        "cap_main": "Dev sonuçları (\\%). Öğrenen sistemler: 3 tohumun ortalaması (standart sapmalar Ek~\\ref{app:std}'de); "
        "\\emph{3 tohum topluluğu} satırları ortalama değil, tek bir topluluğun (olasılık ortalaması) sonucudur. "
        "\\emph{ortak}: ortak çözümleme (Denk.~\\ref{eq:joint}). Kalın: kendi verisiyle eğitilenler içinde en iyi (birleşik: Tablo~\\ref{tab:transfer}). "
        "Son satır: O2'yi kullanan tanı satırı.",
        "cap_err": "Altın tersinir çiftler (\\%; dev, track ve tohum ortalaması): iki yön de doğru (Doğru), bir yöne \\NO, "
        "tutarsız (Tuts.), tutarlı ama yanlış. F1\\textsubscript{\\NO}: örnek düzeyinde F1.",
        "cap_transfer": "mDeBERTa, ortak çözümleme, 3 tohum: dev F1\\,/\\,HardCons (\\%). Yalnız EN, ES, EU ve Karma'da sıfır-örnektir; "
        "EN'de kendi verisi ayarının tekrarıdır (fark: GPU belirlenimsizliği). Tümü: Tablo~\\ref{tab:transfer_full}.",
        "cap_transfer_full": "mDeBERTa'nın diller arası aktarımı (dev, \\%), üç tohum üzerinden ortalama $\\pm$ std., "
        "ayrı ve ortak çözümlemeyle. Eğitim verileri Tablo~\\ref{tab:transfer}'teki gibidir.",
        "cap_std": "Dev sonuçları (\\%), üç tohum üzerinden ortalama $\\pm$ örneklem standart sapması.",
    },
}
S = STRINGS["en"]


def seed_mean(model: str, track: str, mode: str, metric: str, std: bool = False):
    """Per-track models are stored as <model>_<track>; multi-track runs as <model>."""
    for config in (f"{model}_{track}", model):
        try:
            mean, sd = SUMMARY[config][mode][track][metric]
            return (mean, sd) if std else mean
        except KeyError:
            continue
    return None


def ens(model: str, track: str, mode: str, metric: str):
    f = RESULTS / "ensembles" / f"{model}_{track}" / "scores.json"
    if not f.exists():
        return None
    return json.loads(f.read_text())["dev"][track][mode][metric]


def cells(values: list) -> list[str]:
    return [f"{100 * v:.1f}" if v is not None else "--" for v in values]


def bold_best(rows: list[tuple[str, list]], skip: set[int]) -> list[tuple[str, list[str]]]:
    """Bold the column-wise best value among non-diagnostic rows."""
    ncol = len(rows[0][1])
    best = []
    for c in range(ncol):
        vals = [r[1][c] for i, r in enumerate(rows) if i not in skip and r[1][c] is not None]
        best.append(max(vals) if vals else None)
    out = []
    for i, (name, vals) in enumerate(rows):
        txt = []
        for c, v in enumerate(vals):
            s = cells([v])[0]
            if i not in skip and v is not None and best[c] is not None and abs(v - best[c]) < 1e-9:
                s = f"\\textbf{{{s}}}"
            txt.append(s)
        out.append((name, txt))
    return out


def row_values(fn) -> list:
    vals = [fn(t, m) for t in TRACKS for m in METRICS]
    avg = []
    for k in range(len(METRICS)):
        col = [vals[i * 3 + k] for i in range(len(TRACKS))]
        avg.append(float(np.mean(col)) if all(v is not None for v in col) else None)
    return vals + avg


def track_names(with_avg: bool) -> list[str]:
    return ["EN", "ES", "EU", S["mixed"]] + ([S["avg"]] if with_avg else [])


def main_table() -> str:
    spec = [
        (S["random"], lambda t, m: BASE[t]["random"][m]),
        (S["const"], lambda t, m: BASE[t]["constant_eq"][m]),
    ]
    models = [("xlmr", "XLM-R"), ("mdeberta", "mDeBERTa"), ("mdeberta-xnli", "mDeBERTa-NLI"), ("mdeberta-cons", "mDeBERTa + $\\mathcal{L}_\\text{cons}$")]
    for key, name in models:
        if seed_mean(key, "track1", "indep", "weighted_f1") is None:
            continue
        spec.append((name, lambda t, m, k=key: seed_mean(k, t, "indep", m)))
        spec.append((S["joint_row"], lambda t, m, k=key: seed_mean(k, t, "joint", m)))
    if ens("mdeberta-xnli", "track1", "indep", "weighted_f1") is not None:
        spec.append((S["ens"], lambda t, m: ens("mdeberta-xnli", t, "indep", m)))
        spec.append((S["joint_row"], lambda t, m: ens("mdeberta-xnli", t, "joint", m)))
    diag_idx = len(spec)
    spec.append(("\\textit{mDeBERTa + struct (O2)}", lambda t, m: seed_mean("mdeberta", t, "struct", m)))

    rows = [(name, row_values(fn)) for name, fn in spec]
    rows = bold_best(rows, skip={0, 1, diag_idx})
    lines = [
        "\\begin{table*}[t]",
        "\\centering\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{l" + "ccc" * (len(TRACKS) + 1) + "}",
        "\\toprule",
        " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{n}}}" for n in track_names(with_avg=True)) + " \\\\",
        " ".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(TRACKS) + 1)),
        S["system"] + " & " + " & ".join(["F1", "Soft", "Hard"] * (len(TRACKS) + 1)) + " \\\\",
        "\\midrule",
    ]
    for i, (name, txt) in enumerate(rows):
        if i in (2, diag_idx) or (i > 2 and name.startswith(("XLM", "mDeBERTa"))):
            lines.append("\\midrule")
        if i == diag_idx:
            txt = [f"\\textit{{{x}}}" for x in txt]
        lines.append(f"{name} & " + " & ".join(txt) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        f"\\caption{{{S['cap_main']}}}",
        "\\label{tab:main}",
        "\\end{table*}",
    ]
    return "\n".join(lines)


def error_table() -> str:
    cats = [("correct", S["ok"]), ("neg", "\\NO"), ("inconsistent", S["inc"]), ("consistent_wrong", S["wrong"])]
    lines = [
        "\\begin{table}[t]",
        "\\centering\\small",
        "\\setlength{\\tabcolsep}{2.5pt}",
        "\\begin{tabular}{@{}llccccc@{}}",
        "\\toprule",
        f"Model & {S['dec']} & " + " & ".join(c[1] for c in cats) + " & F1\\textsubscript{\\NO} \\\\",
        "\\midrule",
    ]
    for key, name in [("xlmr", "XLM-R"), ("mdeberta", "mDeBERTa")]:
        for mode in ["indep", "joint"]:
            vals = []
            for c in [c[0] for c in cats] + ["neg_f1"]:
                v = [ANALYSIS.get(f"{key}_{t}", {}).get(mode, {}).get(c) for t in TRACKS]
                vals.append(float(np.mean(v)) if all(x is not None for x in v) else None)
            lines.append(f"{name if mode == 'indep' else ''} & {S[mode]} & " + " & ".join(cells(vals)) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        f"\\caption{{{S['cap_err']}}}",
        "\\label{tab:errors}",
        "\\end{table}",
    ]
    return "\n".join(lines)


def transfer_table() -> str | None:
    """E5: in-track training vs EN-only (zero-shot) vs pooled multilingual training (joint decoding)."""
    systems = [("mdeberta", S["in_track"]), ("mdeberta-en2all", S["en_only"]), ("mdeberta-pooled", S["pooled"])]
    if all(seed_mean(k, "track2", "joint", "weighted_f1") is None for k, _ in systems[1:]):
        return None
    lines = [
        "\\begin{table}[t]",
        "\\centering\\small",
        "\\setlength{\\tabcolsep}{2.5pt}",
        "\\begin{tabular}{@{}lcccc@{}}",
        "\\toprule",
        f"{S['train_data']} & " + " & ".join(track_names(with_avg=False)) + " \\\\",
        "\\midrule",
    ]
    for key, name in systems:
        f1 = [seed_mean(key, t, "joint", "weighted_f1") for t in TRACKS]
        hc = [seed_mean(key, t, "joint", "hard_cons") for t in TRACKS]
        if all(v is None for v in hc):
            continue
        lines.append(f"{name} & " + " & ".join(f"{a}\\,/\\,{b}" for a, b in zip(cells(f1), cells(hc))) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        f"\\caption{{{S['cap_transfer']}}}",
        "\\label{tab:transfer}",
        "\\end{table}",
    ]
    return "\n".join(lines)


def std_table(models: list[tuple[str, str]] | None = None, caption: str = "cap_std", label: str = "tab:std",
              head: str = "Model") -> str:
    if models is None:
        models = [("xlmr", "XLM-R"), ("mdeberta", "mDeBERTa"), ("mdeberta-xnli", "mDeBERTa-NLI"),
                  ("mdeberta-cons", "mDeBERTa+$\\mathcal{L}_\\text{cons}$")]
    lines = [
        "\\begin{table*}[t]",
        "\\centering\\small",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{ll" + "ccc" * len(TRACKS) + "}",
        "\\toprule",
        " & & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{n}}}" for n in track_names(with_avg=False)) + " \\\\",
        f"{head} & {S['dec']} & " + " & ".join(["F1", "Soft", "Hard"] * len(TRACKS)) + " \\\\",
        "\\midrule",
    ]
    for key, name in models:
        if seed_mean(key, "track1", "indep", "weighted_f1") is None:
            continue
        for mode in ["indep", "joint"]:
            txt = []
            for t in TRACKS:
                for m in METRICS:
                    r = seed_mean(key, t, mode, m, std=True)
                    txt.append(f"{100 * r[0]:.1f}$\\pm${100 * r[1]:.1f}" if r else "--")
            lines.append(f"{name if mode == 'indep' else ''} & {S[mode]} & " + " & ".join(txt) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        f"\\caption{{{S[caption]}}}",
        f"\\label{{{label}}}",
        "\\end{table*}",
    ]
    return "\n".join(lines)


def _tex_esc(s: str) -> str:
    return s.replace("\\", "\\textbackslash{}").replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("#", "\\#").replace("$", "\\$")


def v2_main_table(lang: str) -> str:
    v2_path = RESULTS / "v2_summary.json"
    if not v2_path.exists():
        return "% v2_summary.json not found"
    v2 = json.loads(v2_path.read_text(encoding="utf-8"))
    fams = v2["families"]
    ens_d = v2["ensembles"]
    leg = v2["legacy_nli_ens"]
    zs = v2["zeroshot_llm"]

    def get_rec(src_dict, t, mode, m):
        try:
            return src_dict[t][mode][m]
        except KeyError:
            return None

    rows_spec = []
    if zs:
        rows_spec.append(("Qwen2.5-3B (0-shot, indep)", lambda t, m: get_rec(zs["per_track"], t, "indep", m), False))
        rows_spec.append(("Qwen2.5-3B (0-shot, self-swap)", lambda t, m: get_rec(zs["per_track"], t, "selfswap", m), False))
    rows_spec.append(("mDeBERTa-NLI 3s ens. (indep)", lambda t, m: get_rec(leg["tracks"], t, "indep", m), False))
    rows_spec.append(("\\textit{mDeBERTa-NLI 3s ens. (joint$^{\\ddagger}$)}", lambda t, m: get_rec(leg["tracks"], t, "joint", m), True))

    fam_labels = [
        ("mdeberta-xnli-pooled", "mDeBERTa-NLI pooled (3s)"),
        ("mdeberta-xnli-pooled-enh", "mDeBERTa-NLI pooled+enh (3s)"),
        ("mdeberta-xnli-enh", "mDeBERTa-NLI in-track+enh (3s)"),
        ("deberta-large-nli", "DeBERTa-v3-large-NLI (3s, EN)"),
        ("beto-es-xnli", "BETO-ES-XNLI (3s, ES)"),
        ("roberta-eus-large", "RoBERTa-eus-large (3s, EU)"),
        ("bge-m3-pooled", "BGE-reranker-v2-m3 pooled (3s)"),
        ("xlmr-large-xnli-pooled", "XLM-R-large-XNLI pooled (2s)"),
        ("qwen-pooled", "Qwen2.5-3B QLoRA pooled (1s)"),
    ]
    for fk, lbl in fam_labels:
        if fk not in fams:
            continue
        rows_spec.append((f"{lbl} (indep)", lambda t, m, k=fk: fams[k]["tracks"].get(t, {}).get("dev", {}).get("indep", {}).get(m), False))
        rows_spec.append((f"\\quad + self-swap", lambda t, m, k=fk: fams[k]["tracks"].get(t, {}).get("dev", {}).get("selfswap", {}).get(m), False))

    for ek, lbl in [
        ("encoder_uniform", "Multi-arch. enc. ens. (uni.)"),
        ("uniform", "All-arch. ens. (+Qwen, uni.)"),
        ("val_weighted_cal", "Multi-arch. cal. ens. (val-opt.)"),
    ]:
        if ek not in ens_d:
            continue
        rows_spec.append((f"{lbl} (indep)", lambda t, m, k=ek: ens_d[k]["tracks"].get(t, {}).get("indep", {}).get(m), False))
        rows_spec.append(("\\quad + self-swap", lambda t, m, k=ek: ens_d[k]["tracks"].get(t, {}).get("selfswap", {}).get(m), False))

    computed = []
    skip = set()
    for i, (name, fn, is_diag) in enumerate(rows_spec):
        if is_diag:
            skip.add(i)
        computed.append((name, row_values(fn)))
    computed = bold_best(computed, skip=skip)

    cap = (
        "Final dev results (\\%, stratified val split for all v2 systems; legacy interim best shown for reference). "
        "\\emph{indep}: strictly Rule-1 compliant single-pass inference. "
        "\\emph{self-swap}: per-instance symmetric scoring (Issue~\\#3 pending; removes O2 asymmetry). "
        "$^{\\ddagger}$\\emph{joint}: file-level text matching (disallowed under CodaBench Rule~1; analytical baseline only). "
        "Bold: best compliant/per-instance value per column."
        if lang == "en"
        else
        "Final dev sonuçları (\\%, tüm v2 sistemleri tabakalı val dilimiyle; eski ara rapor en iyisi referans olarak verilmiştir). "
        "\\emph{indep}: Kural~1'e tam uygun tek geçişli tahmin. "
        "\\emph{self-swap}: örnek başına simetrik puanlama (Issue~\\#3 beklemede; O2 asimetrisini kaldırır). "
        "$^{\\ddagger}$\\emph{joint}: dosya düzeyinde metin eşleştirme (CodaBench Kural~1'e aykırı; yalnız analitik taban). "
        "Kalın: sütundaki en iyi kurala uygun / örnek başına değer."
    )
    lines = [
        "\\begin{table*}[t]",
        "\\centering\\small",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{l" + "ccc" * (len(TRACKS) + 1) + "}",
        "\\toprule",
        " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{n}}}" for n in track_names(with_avg=True)) + " \\\\",
        " ".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(TRACKS) + 1)),
        S["system"] + " & " + " & ".join(["F1", "Soft", "Hard"] * (len(TRACKS) + 1)) + " \\\\",
        "\\midrule",
    ]
    for i, (name, txt) in enumerate(computed):
        if i in (2, 4, 22) or (i == 16):
            lines.append("\\midrule")
        if name.startswith("Multi-arch") or name.startswith("All-arch"):
            lines.append("\\midrule")
        lines.append(f"{name} & " + " & ".join(txt) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        f"\\caption{{{cap}}}",
        "\\label{tab:v2_main}",
        "\\end{table*}",
    ]
    return "\n".join(lines)


def v2_lambda_table(lang: str) -> str:
    v2_path = RESULTS / "v2_summary.json"
    if not v2_path.exists():
        return "% v2_summary.json not found"
    lam = json.loads(v2_path.read_text(encoding="utf-8"))["lambda_ablation"]
    cap = (
        "Consistency-loss weight ablation ($\\lambda$, symmetric KL, legacy \\texttt{md5} split, mDeBERTa mean over 3 seeds and 4 tracks on dev, \\%). "
        "Moderate $\\lambda\\in\\{0.1,0.3\\}$ outperforms both $\\lambda=0$ and untuned $\\lambda=1$."
        if lang == "en"
        else
        "Tutarlılık kaybı ağırlık taraması ($\\lambda$, simetrik KL, eski \\texttt{md5} dilimi, mDeBERTa 3 tohum ve 4 track dev ort., \\%). "
        "Orta $\\lambda\\in\\{0.1,0.3\\}$ hem $\\lambda=0$'ı hem ayarsız $\\lambda=1$'i geçmektedir."
    )
    lines = [
        "\\begin{table}[t]",
        "\\centering\\small",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{tabular}{@{}lccc@{}}",
        "\\toprule",
        f"$\\lambda$ & {S['indep']} (F1/S/H) & self-swap (F1/S/H) & {S['joint']} (F1/S/H) \\\\",
        "\\midrule",
    ]
    for k, lbl in [("lambda_0.0", "0.0"), ("lambda_0.1", "0.1"), ("lambda_0.3", "0.3"), ("lambda_1.0", "1.0")]:
        if k not in lam:
            continue
        avg = lam[k]["avg"]
        def fmt_m(m):
            if m not in avg:
                return "--"
            a = avg[m]
            return f"{100*a['weighted_f1']:.1f}/{100*a['soft_cons']:.1f}/{100*a['hard_cons']:.1f}"
        lines.append(f"{lbl} & {fmt_m('indep')} & {fmt_m('selfswap')} & {fmt_m('joint')} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", f"\\caption{{{cap}}}", "\\label{tab:v2_lambda}", "\\end{table}"]
    return "\n".join(lines)


def v2_qual_table(lang: str) -> str:
    v2_path = RESULTS / "v2_summary.json"
    if not v2_path.exists():
        return "% v2_summary.json not found"
    qe = json.loads(v2_path.read_text(encoding="utf-8"))["qualitative_errors"]
    short = {"EQUIVALENCE": "\\EQ", "FORWARD_ENTAILMENT": "\\FE", "BACKWARD_ENTAILMENT": "\\BE", "NEGATIVE_OTHER": "\\NO", "NEG": "\\NO"}
    def sl(x):
        return "/".join(short.get(p, p) for p in x.split("/"))
    rows = []
    for t, tname in [("track1", "EN"), ("track2", "ES"), ("track3", "EU"), ("track4", "Mix")]:
        for cat, clbl in [("fixed_by_selfswap", "Fixed"), ("eq_vs_ent", "\\EQ$\\leftrightarrow$Ent."), ("rev_to_neg", "Rev.$\\to$\\NO"), ("neg_to_rev", "\\NO$\\to$Rev."), ("fwd_vs_bwd", "\\FE$\\leftrightarrow$\\BE")]:
            items = qe.get(t, {}).get(cat, [])
            if not items:
                continue
            it = items[0]
            pair_txt = f"``{_tex_esc(it['a'][:36])}'' / ``{_tex_esc(it['b'][:36])}''"
            pred_txt = sl(it["pred"]) if "pred" in it else f"{sl(it['indep'])} $\\to$ {sl(it['selfswap'])}"
            rows.append((tname, it["langs"], clbl, pair_txt, f"{sl(it['gold'])} $\\to$ {pred_txt}"))
    cap = (
        "Representative dev errors of the final multi-architecture encoder ensemble (\\emph{encoder\\_uniform}) across EN, ES, EU and Mixed tracks "
        "(\\emph{indep} $\\to$ \\emph{self-swap} for reversible pairs). Note the cross-lingually mirrored annotation quirk on ``Saudi Women'' / ``Saudis''."
        if lang == "en"
        else
        "Son çok mimarili kodlayıcı topluluğunun (\\emph{encoder\\_uniform}) EN, ES, EU ve Karma track'lerdeki temsili dev hataları "
        "(tersinir çiftler için \\emph{indep} $\\to$ \\emph{self-swap}). ``Saudi Women'' / ``Saudis'' örneğindeki diller arası etiketleme tutarsızlığına dikkat ediniz."
    )
    lines = [
        "\\begin{table*}[t]",
        "\\centering\\small",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}llllll@{}}",
        "\\toprule",
        "Track & Langs & Category & Phrase pair $(a,b)$ & Gold $\\to$ Pred. \\\\",
        "\\midrule",
    ]
    prev_t = None
    for tname, langs, clbl, pair_txt, gp in rows:
        if prev_t is not None and tname != prev_t:
            lines.append("\\midrule")
        prev_t = tname
        lines.append(f"{tname} & {langs} & {clbl} & {pair_txt} & {gp} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}", f"\\caption{{{cap}}}", "\\label{tab:v2_qual}", "\\end{table*}"]
    return "\n".join(lines)


def v3_main_table(lang: str) -> str:
    v3_path = RESULTS / "v3_summary.json"
    v2_path = RESULTS / "v2_summary.json"
    if not v3_path.exists() or not v2_path.exists():
        return "% v3_summary.json or v2_summary.json not found"
    v3 = json.loads(v3_path.read_text(encoding="utf-8"))
    v2 = json.loads(v2_path.read_text(encoding="utf-8"))
    fams = v3["families"]
    strats = v3["strategies"]
    leg = v2["legacy_nli_ens"]
    v2_enc = v2["ensembles"]["encoder_uniform"]

    def get_rec(src_dict, t, mode, m):
        try:
            return src_dict[t][mode][m]
        except KeyError:
            return None

    def fam_rec(fk, t, mode_key, m):
        try:
            return fams[fk]["tracks"][t][mode_key][m]
        except KeyError:
            return None

    def st_rec(sk, t, mode_key, m):
        try:
            return strats[sk]["tracks"][t][mode_key][m]
        except KeyError:
            return None

    rows_spec = []
    rows_spec.append(("mDeBERTa-NLI 3s ens. (interim, indep)", lambda t, m: get_rec(leg["tracks"], t, "indep", m), False))
    rows_spec.append(("\\textit{mDeBERTa-NLI 3s ens. (interim, joint$^{\\ddagger}$)}", lambda t, m: get_rec(leg["tracks"], t, "joint", m), True))
    rows_spec.append(("v2 encoder\\_uniform (17 ckpt, indep)", lambda t, m: get_rec(v2_enc["tracks"], t, "indep", m), False))
    rows_spec.append(("\\quad + self-swap", lambda t, m: get_rec(v2_enc["tracks"], t, "selfswap", m), False))

    fam_labels = [
        ("enpivot-deberta-large-nli", "EN-pivot DeBERTa-v3-large-NLI (5f)"),
        ("enpivot-deberta-large-tasksource", "EN-pivot DeBERTa-v3-large-TS (5f)"),
        ("enpivot-roberta-large-nli", "EN-pivot RoBERTa-large-NLI (5f)"),
        ("mdeberta-xnli-pooled", "mDeBERTa-NLI pooled (5f)"),
        ("mdeberta-tasksource-pooled", "mDeBERTa-Tasksource pooled (5f)"),
        ("roberta-eus-large", "RoBERTa-eus-large (5f, EU)"),
        ("xlmr-large-xnli-pooled", "XLM-R-large-XNLI pooled (5f)"),
        ("bge-m3-pooled", "BGE-reranker-v2-m3 pooled (5f)"),
        ("qwen-qlora-pooled", "Qwen2.5-3B QLoRA native (5f, T1--3)"),
        ("enpivot-qwen-qlora", "EN-pivot Qwen2.5-3B QLoRA (5f)"),
    ]
    for fk, lbl in fam_labels:
        if fk not in fams:
            continue
        rows_spec.append((f"{lbl} (indep)", lambda t, m, k=fk: fam_rec(k, t, "dev_indep", m), False))
        rows_spec.append(("\\quad + self-swap", lambda t, m, k=fk: fam_rec(k, t, "dev_selfswap", m), False))

    ens_specs = [
        ("v3_uniform", "v3 uniform (50 ckpt, indep)", "\\quad + self-swap"),
        ("v3_oof_nll_blend", "v3 OOF NLL blend (indep)", "\\quad + self-swap"),
        ("v3_oof_meta_stack", "v3 OOF meta-stack (indep)", "\\quad + self-swap"),
        ("v3_oof_meta_sym", "\\textbf{v3 OOF meta\\_sym [win.] (indep)}", "\\quad \\textbf{+ self-swap}"),
    ]
    for sk, lbl_i, lbl_s in ens_specs:
        if sk not in strats:
            continue
        rows_spec.append((lbl_i, lambda t, m, k=sk: st_rec(k, t, "dev_indep", m), False))
        rows_spec.append((lbl_s, lambda t, m, k=sk: st_rec(k, t, "dev_selfswap", m), False))

    computed = []
    skip = set()
    for i, (name, fn, is_diag) in enumerate(rows_spec):
        if is_diag:
            skip.add(i)
        computed.append((name, row_values(fn)))
    computed = bold_best(computed, skip=skip)

    cap = (
        "Complete dev results (\\%) comparing our interim baseline, v2 multi-architecture encoder ensemble, all 10 five-fold v3 families (50 checkpoints total), and all 4 nested-OOF v3 ensembling strategies (zero \\emph{dev} leakage). "
        "\\emph{indep}: strictly Rule-1 compliant single-pass inference. "
        "\\emph{self-swap}: per-instance symmetric scoring (Issue~\\#3 pending; removes O2 asymmetry). "
        "$^{\\ddagger}$\\emph{joint}: file-level matching (disallowed under CodaBench Rule~1; analytical baseline only). "
        "Track~4 excludes native \\texttt{qwen-qlora-pooled} automatically by OOF check. Bold: best compliant/per-instance value per column."
        if lang == "en"
        else
        "Ara rapor tabanı, v2 çok mimarili kodlayıcı topluluğu, 10 beş-katlı v3 ailesinin tamamı (toplam 50 checkpoint) ve 4 iç içe OOF v3 topluluk stratejisinin (sıfır \\emph{dev} sızıntısı) tam dev sonuçları (\\%). "
        "\\emph{indep}: Kural~1'e tam uygun tek geçişli tahmin. "
        "\\emph{self-swap}: örnek başına simetrik puanlama (Issue~\\#3 beklemede; O2 asimetrisini kaldırır). "
        "$^{\\ddagger}$\\emph{joint}: dosya düzeyinde eşleştirme (CodaBench Kural~1'e aykırı; yalnız analitik taban). "
        "Track~4, yerel \\texttt{qwen-qlora-pooled} ailesini OOF denetimiyle otomatik dışarıda bırakır. Kalın: sütundaki en iyi kurala uygun / örnek başına değer."
    )
    lines = [
        "\\begin{table*}[t]",
        "\\centering\\small",
        "\\setlength{\\tabcolsep}{3.2pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{l" + "ccc" * (len(TRACKS) + 1) + "}",
        "\\toprule",
        " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{n}}}" for n in track_names(with_avg=True)) + " \\\\",
        " ".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(TRACKS) + 1)),
        S["system"] + " & " + " & ".join(["F1", "Soft", "Hard"] * (len(TRACKS) + 1)) + " \\\\",
        "\\midrule",
    ]
    for i, (name, txt) in enumerate(computed):
        if i in (2, 4, 24):
            lines.append("\\midrule")
        if name.startswith("\\textbf{v3 OOF"):
            lines.append("\\midrule")
        lines.append(f"{name} & " + " & ".join(txt) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        f"\\caption{{{cap}}}",
        "\\label{tab:v3_main}",
        "\\end{table*}",
    ]
    return "\n".join(lines)


def v3_boot_table(lang: str) -> str:
    v3_path = RESULTS / "v3_summary.json"
    if not v3_path.exists():
        return "% v3_summary.json not found"
    boot = json.loads(v3_path.read_text(encoding="utf-8")).get("bootstrap", {})
    if not boot:
        return "% bootstrap not found"

    comps = [
        ("v3_ind_vs_v2_ind", "v3 (ind) vs. v2 (ind)"),
        ("v3_ss_vs_v2_ss", "v3 (ss) vs. v2 (ss)"),
        ("v3_ind_vs_legacy_ind", "v3 (ind) vs. interim (ind)"),
        ("v3_ss_vs_legacy_joint", "v3 (ss) vs. interim (joint$^{\\ddagger}$)"),
        ("v3_ss_vs_v3_ind", "v3 (ss) vs. v3 (ind)"),
    ]
    cap = (
        "Paired cluster bootstrap tests (5{,}000 resamples over source \\texttt{pair\\_id}s) for the OOF winner \\emph{v3\\_oof\\_meta\\_sym} on dev. "
        "Cells report $\\Delta$F1\\,/\\,$\\Delta$HardCons in percentage points (bold if two-sided $p<0.05$)."
        if lang == "en"
        else
        "OOF kazananı \\emph{v3\\_oof\\_meta\\_sym} için dev üzerinde kaynak \\texttt{pair\\_id} kümeli bootstrap testleri (5.000 tekrar). "
        "Hücreler yüzde puan cinsinden $\\Delta$F1\\,/\\,$\\Delta$HardCons farklarını gösterir (iki yönlü $p<0.05$ ise kalın)."
    )
    def fmt_cell(rec):
        if not rec:
            return "--"
        df1 = f"{rec['diff_f1']:+.2f}"
        dhc = f"{rec['diff_hc']:+.2f}"
        if rec["p_f1"] < 0.05:
            df1 = f"\\textbf{{{df1}}}"
        if rec["p_hc"] < 0.05:
            dhc = f"\\textbf{{{dhc}}}"
        return f"{df1}\\,/\\,{dhc}"

    lines = [
        "\\begin{table*}[t]",
        "\\centering\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{@{}lcccc@{}}",
        "\\toprule",
        ("Comparison" if lang == "en" else "Karşılaştırma") + " & EN ($\\Delta$F1/\\,H) & ES ($\\Delta$F1/\\,H) & EU ($\\Delta$F1/\\,H) & " + S["mixed"] + " ($\\Delta$F1/\\,H) \\\\",
        "\\midrule",
    ]
    for ck, clbl in comps:
        vals = [fmt_cell(boot.get(t, {}).get(ck)) for t in TRACKS]
        lines.append(f"{clbl} & " + " & ".join(vals) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        f"\\caption{{{cap}}}",
        "\\label{tab:v3_boot}",
        "\\end{table*}",
    ]
    return "\n".join(lines)


def v4_main_table(lang: str) -> str:
    v4_path = RESULTS / "v4_clean_summary.json"
    v3_path = RESULTS / "v3_summary.json"
    v2_path = RESULTS / "v2_summary.json"
    if not v4_path.exists():
        return "% v4_clean_summary.json not found"
    v4 = json.loads(v4_path.read_text(encoding="utf-8"))
    v3 = json.loads(v3_path.read_text(encoding="utf-8")) if v3_path.exists() else {}
    v2 = json.loads(v2_path.read_text(encoding="utf-8")) if v2_path.exists() else {}
    fams = v4["families"]
    strats = v4["strategies"]

    def get_rec(src_dict, t, mode, m):
        try:
            return src_dict[t][mode][m]
        except KeyError:
            return None

    def fam_rec(fk, t, mode_key, m):
        try:
            return fams[fk]["tracks"][t][mode_key][m]
        except KeyError:
            return None

    def st_rec(src, sk, t, mode_key, m):
        try:
            return src[sk]["tracks"][t][mode_key][m]
        except KeyError:
            return None

    rows_spec = []
    if v2:
        leg = v2["legacy_nli_ens"]
        v2_enc = v2["ensembles"]["encoder_uniform"]
        rows_spec.append(("Interim mDeBERTa-NLI 3s (indep)", lambda t, m: get_rec(leg["tracks"], t, "indep", m), False))
        rows_spec.append(("\\textit{Interim mDeBERTa-NLI 3s (joint$^{\\ddagger}$)}", lambda t, m: get_rec(leg["tracks"], t, "joint", m), True))
        rows_spec.append(("v2 encoder\\_uniform (17 ckpt, indep)", lambda t, m: get_rec(v2_enc["tracks"], t, "indep", m), False))
        rows_spec.append(("\\quad + self-swap", lambda t, m: get_rec(v2_enc["tracks"], t, "selfswap", m), False))
    if v3:
        rows_spec.append(("v3 meta\\_sym (50 ckpt, indep)", lambda t, m: st_rec(v3["strategies"], "v3_oof_meta_sym", t, "dev_indep", m), False))
        rows_spec.append(("\\quad + self-swap", lambda t, m: st_rec(v3["strategies"], "v3_oof_meta_sym", t, "dev_selfswap", m), False))

    v4_labels = [
        ("v4-deberta-large-nli-mtv3", "v4 DeBERTa-v3-large-NLI MT~v3 (5f)"),
        ("v4-deberta-large-tasksource-mtv3", "v4 DeBERTa-v3-large-TS MT~v3 (5f)"),
        ("v4-roberta-large-nli-mtv3", "v4 RoBERTa-large-NLI MT~v3 (5f)"),
        ("v4-roberta-bne-es", "v4 RoBERTa-large-BNE (5f, ES)"),
        ("v4-beto-xnli-es", "v4 BETO-ES-XNLI (5f, ES)"),
        ("v4-latxa-8b-eu", "v4 Latxa-8B-Instruct (5f, EU, bf16)"),
        ("v4-latxa-8b-multi", "v4 Latxa-8B-Instruct multi (5f, bf16)"),
        ("v4-qwen25-14b-enpivot-mtv3", "v4 Qwen2.5-14B MT~v3 (5f, 4-bit)"),
        ("v4-qwen25-14b-native", "v4 Qwen2.5-14B native (5f, 4-bit)"),
    ]
    for fk, lbl in v4_labels:
        if fk not in fams:
            continue
        rows_spec.append((f"{lbl} (indep)", lambda t, m, k=fk: fam_rec(k, t, "dev_indep", m), False))
        rows_spec.append(("\\quad + self-swap", lambda t, m, k=fk: fam_rec(k, t, "dev_selfswap", m), False))

    ens_specs = [
        ("v4_uniform", "v4 clean uniform (indep)", "\\quad + self-swap"),
        ("v4_oof_meta_stack", "v4 clean meta\\_stack (indep)", "\\quad + self-swap"),
        ("v4_oof_meta_sym_bal", "v4 clean meta\\_sym\\_bal (indep)", "\\quad + self-swap"),
        ("v4_oof_meta_sym", "v4 clean meta\\_sym [top ss OOF] (indep)", "\\quad + self-swap"),
        ("v4_oof_two_stage_sym", "\\textbf{v4 clean two\\_stage\\_sym [OOF win.] (indep)}", "\\quad \\textbf{+ self-swap}"),
    ]
    for sk, lbl_i, lbl_s in ens_specs:
        if sk not in strats:
            continue
        rows_spec.append((lbl_i, lambda t, m, k=sk: st_rec(strats, k, t, "dev_indep", m), False))
        rows_spec.append((lbl_s, lambda t, m, k=sk: st_rec(strats, k, t, "dev_selfswap", m), False))

    computed = []
    skip = set()
    for i, (name, fn, is_diag) in enumerate(rows_spec):
        if is_diag:
            skip.add(i)
        computed.append((name, row_values(fn)))
    computed = bold_best(computed, skip=skip)

    cap = (
        "v1$\\to$v4 dev results (\\%) for non-distilled models with nested-OOF grouped meta-stacking and automatic OOF gap pruning (\\texttt{--family\\_mode non\\_distill --auto\\_oof\\_gap}; EN 14/14, ES 7/15, EU 9/16, Mixed 11/13). "
        "Weights, pruning, and strategy selection use \\emph{train} OOF only; distilled students are excluded from this stack because they inherit teacher OOF predictions. "
        "Primary winner \\emph{two\\_stage\\_sym} is selected by \\emph{train indep} OOF $\\frac{1}{2}(\\text{F1}+\\text{Hard})=86.38$ (vs.\\ 86.29 \\emph{meta\\_sym}); \\emph{meta\\_sym} leads \\emph{train self-swap} OOF (87.73 vs.\\ 87.59). "
        "$^{\\ddagger}$\\emph{joint}: disallowed file-level matching. Bold: best compliant/per-instance score per column."
        if lang == "en"
        else
        "Damıtılmamış modellerde iç içe OOF gruplu meta-stacking ve otomatik OOF budama (\\texttt{--family\\_mode non\\_distill --auto\\_oof\\_gap}; EN 14/14, ES 7/15, EU 9/16, Karma 11/13) ile v1$\\to$v4 dev sonuçları (\\%). "
        "Ağırlıklar, budama ve strateji seçimi yalnız \\emph{train} OOF ile yapılır; damıtılmış öğrenciler öğretmen OOF çıktılarını devraldığı için bu yığından ayrı tutulur. "
        "Ana kazanan \\emph{two\\_stage\\_sym}, \\emph{train indep} OOF $\\frac{1}{2}(\\text{F1}+\\text{Hard})=86.38$ kuralıyla seçilmiştir (\\emph{meta\\_sym}: 86.29); \\emph{meta\\_sym}, \\emph{train self-swap} OOF'ta öndedir (87.73 vs.\\ 87.59). "
        "$^{\\ddagger}$\\emph{joint}: yasak dosya eşleştirmesi. Kalın: sütundaki en iyi kurala uygun değer."
    )
    lines = [
        "\\begin{table*}[t]",
        "\\centering\\small",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{l" + "ccc" * (len(TRACKS) + 1) + "}",
        "\\toprule",
        " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{n}}}" for n in track_names(with_avg=True)) + " \\\\",
        " ".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(TRACKS) + 1)),
        S["system"] + " & " + " & ".join(["F1", "Soft", "Hard"] * (len(TRACKS) + 1)) + " \\\\",
        "\\midrule",
    ]
    for i, (name, txt) in enumerate(computed):
        if i in (2, 4, 6) or name.startswith("v4 clean uniform") or name.startswith("\\textbf{v4 clean two"):
            lines.append("\\midrule")
        lines.append(f"{name} & " + " & ".join(txt) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        f"\\caption{{{cap}}}",
        "\\label{tab:v4_main}",
        "\\end{table*}",
    ]
    return "\n".join(lines)


def v4_boot_table(lang: str) -> str:
    v4_path = RESULTS / "v4_clean_summary.json"
    if not v4_path.exists():
        return "% v4_clean_summary.json not found"
    boot = json.loads(v4_path.read_text(encoding="utf-8")).get("bootstrap", {})
    if not boot:
        return "% v4 bootstrap not found"
    comps = [
        ("v4_ind_vs_v3_ind", "v4 winner (ind) vs. v3 (ind)"),
        ("v4_ss_vs_v3_ss", "v4 winner (ss) vs. v3 (ss)"),
        ("v4_ind_vs_v2_ind", "v4 winner (ind) vs. v2 (ind)"),
        ("v4_ss_vs_v2_ss", "v4 winner (ss) vs. v2 (ss)"),
        ("v4_ss_vs_v4_ind", "v4 winner (ss) vs. v4 (ind)"),
    ]
    cap = (
        "Paired cluster bootstrap tests (5{,}000 resamples over source \\texttt{pair\\_id}s) for the primary OOF winner \\emph{v4\\_oof\\_two\\_stage\\_sym} on dev. "
        "Cells report $\\Delta$F1\\,/\\,$\\Delta$HardCons in percentage points (bold if two-sided $p<0.05$)."
        if lang == "en"
        else
        "Ana OOF kazananı \\emph{v4\\_oof\\_two\\_stage\\_sym} için dev üzerinde kaynak \\texttt{pair\\_id} kümeli bootstrap testleri (5.000 tekrar). "
        "Hücreler yüzde puan cinsinden $\\Delta$F1\\,/\\,$\\Delta$HardCons farklarını gösterir (iki yönlü $p<0.05$ ise kalın)."
    )
    def fmt_cell(rec):
        if not rec:
            return "--"
        df1 = f"{rec['diff_f1']:+.2f}"
        dhc = f"{rec['diff_hc']:+.2f}"
        if rec["p_f1"] < 0.05:
            df1 = f"\\textbf{{{df1}}}"
        if rec["p_hc"] < 0.05:
            dhc = f"\\textbf{{{dhc}}}"
        return f"{df1}\\,/\\,{dhc}"
    lines = [
        "\\begin{table*}[t]",
        "\\centering\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{@{}lcccc@{}}",
        "\\toprule",
        ("Comparison" if lang == "en" else "Karşılaştırma") + " & EN ($\\Delta$F1/\\,H) & ES ($\\Delta$F1/\\,H) & EU ($\\Delta$F1/\\,H) & " + S["mixed"] + " ($\\Delta$F1/\\,H) \\\\",
        "\\midrule",
    ]
    for ck, clbl in comps:
        vals = [fmt_cell(boot.get(t, {}).get(ck)) for t in TRACKS]
        lines.append(f"{clbl} & " + " & ".join(vals) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", f"\\caption{{{cap}}}", "\\label{tab:v4_boot}", "\\end{table*}"]
    return "\n".join(lines)


def v4_distill_table(lang: str) -> str:
    d_path = RESULTS / "v4_distill_only_summary.json"
    v3_path = RESULTS / "v3_summary.json"
    if not d_path.exists():
        return "% v4_distill_only_summary.json not found"
    ds = json.loads(d_path.read_text(encoding="utf-8"))
    v3 = json.loads(v3_path.read_text(encoding="utf-8")) if v3_path.exists() else {}
    fams = ds["families"]
    strats = ds["strategies"]

    rows_spec = []
    if v3:
        rows_spec.append(("v3 10-family 50-ckpt (indep ref.)", lambda t, m: v3["strategies"]["v3_oof_meta_sym"]["tracks"][t]["dev_indep"][m], True))
    for fk, lbl in [
        ("v4-distill-mdeberta-xnli-native", "Distilled mDeBERTa-XNLI (5f, indep)"),
        ("v4-distill-deberta-large-mtv3", "Distilled DeBERTa-v3-large MT~v3 (5f, indep)"),
        ("v4-distill-roberta-large-mtv3", "Distilled RoBERTa-large MT~v3 (5f, indep)"),
        ("v4-distill-xlmr-large-native", "Distilled XLM-R-large-XNLI (5f, indep)"),
    ]:
        if fk in fams:
            rows_spec.append((lbl, lambda t, m, k=fk: fams[k]["tracks"][t]["dev_indep"][m], False))
    for sk, lbl in [
        ("v4_uniform", "4-encoder distill uniform (indep)"),
        ("v4_oof_two_stage_sym", "4-encoder distill two\\_stage\\_sym (indep)"),
        ("v4_oof_meta_sym", "\\textbf{4-encoder distill meta\\_sym [OOF win.] (indep)}"),
    ]:
        if sk in strats:
            rows_spec.append((lbl, lambda t, m, k=sk: strats[k]["tracks"][t]["dev_indep"][m], False))

    computed = []
    skip = set()
    for i, (name, fn, is_ref) in enumerate(rows_spec):
        if is_ref:
            skip.add(i)
        computed.append((name, row_values(fn)))
    computed = bold_best(computed, skip=skip)

    cap = (
        "Standalone Rule-1-safe single-pass \\emph{indep} self-distillation results (\\%, no LLM classifier at inference; unseen ES/EU phrases still require the MT~v3 LLM translator). "
        "Under the \\emph{train indep} OOF rule, \\emph{meta\\_sym} is selected (OOF 86.27 vs.\\ 86.18 \\emph{two\\_stage\\_sym}), matching the 50-checkpoint v3 ensemble (82.14/92.13/86.31 vs.\\ 82.08/91.95/86.33; no significant per-track difference, F1 $p=0.60$--$0.84$, Hard $p=0.15$--$0.92$)."
        if lang == "en"
        else
        "Tek geçişli, Kural~1'e uygun \\emph{indep} öz-damıtma sonuçları (\\%, çıkarımda LLM sınıflandırıcı yok; yeni ES/EU ifadeler için MT~v3 LLM çevirmeni yine gerekir). "
        "\\emph{train indep} OOF kuralıyla \\emph{meta\\_sym} seçilir (OOF 86.27 vs.\\ 86.18 \\emph{two\\_stage\\_sym}) ve 50 checkpoint'li v3 topluluğuyla aynı düzeye ulaşır (82.14/92.13/86.31 vs.\\ 82.08/91.95/86.33; kulvar bazında anlamlı fark yok, F1 $p=0.60$--$0.84$, Hard $p=0.15$--$0.92$)."
    )
    lines = [
        "\\begin{table*}[t]",
        "\\centering\\small",
        "\\setlength{\\tabcolsep}{3.2pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{l" + "ccc" * (len(TRACKS) + 1) + "}",
        "\\toprule",
        " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{n}}}" for n in track_names(with_avg=True)) + " \\\\",
        " ".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(TRACKS) + 1)),
        S["system"] + " & " + " & ".join(["F1", "Soft", "Hard"] * (len(TRACKS) + 1)) + " \\\\",
        "\\midrule",
    ]
    for i, (name, txt) in enumerate(computed):
        if i == 1 or name.startswith("4-encoder distill uniform"):
            lines.append("\\midrule")
        lines.append(f"{name} & " + " & ".join(txt) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}", f"\\caption{{{cap}}}", "\\label{tab:v4_distill}", "\\end{table*}"]
    return "\n".join(lines)


def main() -> None:
    global S
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=sorted(STRINGS), default="en")
    lang = ap.parse_args().lang
    S = STRINGS[lang]
    out = ROOT / "report" / ("tables" if lang == "en" else f"tables_{lang}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "main.tex").write_text(main_table() + "\n", encoding="utf-8")
    (out / "errors.tex").write_text(error_table() + "\n", encoding="utf-8")
    (out / "std.tex").write_text(std_table() + "\n", encoding="utf-8")
    (out / "transfer_full.tex").write_text(std_table(
        [("mdeberta", S["in_track"]), ("mdeberta-en2all", S["en_only"]), ("mdeberta-pooled", S["pooled"])],
        caption="cap_transfer_full", label="tab:transfer_full", head=S["train_data"]) + "\n", encoding="utf-8")
    tr = transfer_table()
    (out / "transfer.tex").write_text((tr or "% transfer experiments not finished yet") + "\n", encoding="utf-8")
    (out / "v2_main.tex").write_text(v2_main_table(lang) + "\n", encoding="utf-8")
    (out / "v2_lambda.tex").write_text(v2_lambda_table(lang) + "\n", encoding="utf-8")
    (out / "v2_qual.tex").write_text(v2_qual_table(lang) + "\n", encoding="utf-8")
    (out / "v3_main.tex").write_text(v3_main_table(lang) + "\n", encoding="utf-8")
    (out / "v3_boot.tex").write_text(v3_boot_table(lang) + "\n", encoding="utf-8")
    (out / "v4_main.tex").write_text(v4_main_table(lang) + "\n", encoding="utf-8")
    (out / "v4_boot.tex").write_text(v4_boot_table(lang) + "\n", encoding="utf-8")
    (out / "v4_distill.tex").write_text(v4_distill_table(lang) + "\n", encoding="utf-8")
    print("wrote", out.relative_to(ROOT), ":", ", ".join(sorted(p.name for p in out.glob("*.tex"))))


if __name__ == "__main__":
    main()
