"""5-Fold Out-Of-Fold (OOF) Evaluation, Equivariant Meta-Stacking, and Significance Tests (v3).

Zero dev leakage guaranteed:
- Assembles complete 100%-train OOF predictions across folds 0..4 (3,042 mono / 18,252 mixed rows).
- Compares three per-track strategies STRICTLY via nested 5-fold CV on OOF:
  1. v3_uniform       : Equal probability blend of all strong v3 families.
  2. v3_oof_nll_blend : Non-negative simplex weights minimizing OOF NLL (+ L2 shrinkage).
  3. v3_oof_meta_stack: L2-regularized multinomial LogisticRegression over family log-probs,
                        Shannon entropies, cross-family std, and strictly per-instance
                        reversal-equivariant surface features.
- For selfswap, the exact same meta-stacker runs independently on feat(a,b) and feat(b,a),
  then combines log p_meta(y|a,b) + log p_meta(Rev(y)|b,a), preserving monotonicity!
- Selects the winning strategy per track strictly by OOF 0.5*(Weighted F1 + HardCons).
- Evaluates on dev and runs 5,000-resample paired cluster bootstrap vs v2 encoder_uniform AND legacy best.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from analysis import decompose, neg_detection
from dico.common import (
    L2I,
    NEG,
    REV_PERM,
    RESULTS,
    ROOT,
    TRACK_NAMES,
    TRACKS,
    decode,
    decode_selfswap,
    load_rows,
    load_rows_fold,
    read_logp,
    score,
    stratified_kfold_map,
    swap_rows,
)
from ensemble_and_calibrate import cluster_bootstrap, optimize_weights_val, probs_to_logp
from mt_pivot import apply_mt_pivot, load_mt_cache

METRICS = ["weighted_f1", "soft_cons", "hard_cons"]
RUNS_DIR = RESULTS / "runs"

V3_FAMILIES = [
    ("enpivot-deberta-large-nli", "v3-enpivot-deberta-large-nli", None),
    ("enpivot-deberta-large-tasksource", "v3-enpivot-deberta-large-tasksource", None),
    ("enpivot-roberta-large-nli", "v3-enpivot-roberta-large-nli", None),
    ("mdeberta-tasksource-pooled", "v3-mdeberta-tasksource-pooled", None),
    ("mdeberta-xnli-pooled", "v3-mdeberta-xnli-pooled", None),
    ("roberta-eus-large", "v3-roberta-eus-large_track3", "track3"),
    ("latxa-8b-qlora", "v3-latxa-8b-qlora_track3", "track3"),
    ("xlmr-large-xnli-pooled", "v3-xlmr-large-xnli-pooled", None),
    ("bge-m3-pooled", "v3-bge-m3-pooled", None),
    ("qwen-qlora-pooled", "v3-qwen-qlora-pooled", None),
    ("enpivot-qwen-qlora", "v3-enpivot-qwen-qlora", None),
]


def equivariant_surface_features(rows: list[dict]) -> np.ndarray:
    """Strictly per-instance surface features computed on (text1, text2) alone."""
    feats = np.zeros((len(rows), 6), dtype=np.float64)
    for i, r in enumerate(rows):
        a = r["text1"].strip().lower()
        b = r["text2"].strip().lower()
        wa = a.split()
        wb = b.split()
        sa, sb = set(wa), set(wb)
        len_ratio = math.log((len(wa) + 1.0) / (len(wb) + 1.0))
        jaccard = len(sa & sb) / max(len(sa | sb), 1)
        sub_ab = 1.0 if (a and a in b) else 0.0
        sub_ba = 1.0 if (b and b in a) else 0.0
        wsub_ab = 1.0 if (sa and sa.issubset(sb)) else 0.0
        wsub_ba = 1.0 if (sb and sb.issubset(sa)) else 0.0
        feats[i] = [len_ratio, jaccard, sub_ab, sub_ba, wsub_ab, wsub_ba]
    return feats


def build_meta_features(logps: list[np.ndarray], rows: list[dict]) -> np.ndarray:
    """Build [family log-probs, family entropies, cross-family prob std, surface features]."""
    probs = [np.exp(lp) for lp in logps]
    ents = [-np.sum(p * lp, axis=1, keepdims=True) for p, lp in zip(probs, logps)]
    p_stack = np.stack(probs, axis=0)  # (K, N, 4)
    p_std = np.std(p_stack, axis=0)  # (N, 4)
    surf = equivariant_surface_features(rows)
    return np.concatenate([*logps, *ents, p_std, surf], axis=1)


def log_softmax_np(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def assemble_family(prefix: str, track: str, n_folds: int = 5):
    """Return (oof_logp, oof_swap_logp, dev_logp, dev_swap_logp, fold_run_names) or None."""
    train_rows = load_rows("train", track, "all")
    dev_rows = load_rows("dev", track, "all")
    id_to_idx = {r["instance_id"]: i for i, r in enumerate(train_rows)}

    oof_lp = np.zeros((len(train_rows), 4), dtype=np.float64)
    oof_slp = np.zeros((len(train_rows), 4), dtype=np.float64)
    seen = np.zeros(len(train_rows), dtype=bool)
    dev_probs, dev_sprobs, names = [], [], []

    for f in range(n_folds):
        d = RUNS_DIR / f"{prefix}_f{f}"
        if not (d / "train_log.json").exists():
            continue
        fp_v = d / f"logp_val_{track}.csv"
        sfp_v = d / f"swaplogp_val_{track}.csv"
        fp_d = d / f"logp_dev_{track}.csv"
        sfp_d = d / f"swaplogp_dev_{track}.csv"
        if not all(p.exists() for p in (fp_v, sfp_v, fp_d, sfp_d)):
            continue
        vrows = load_rows_fold("train", track, "val", fold=f, n_folds=n_folds, seed=42)
        vlp = read_logp(fp_v, vrows)
        vslp = read_logp(sfp_v, vrows)
        for j, r in enumerate(vrows):
            ii = id_to_idx[r["instance_id"]]
            oof_lp[ii] = vlp[j]
            oof_slp[ii] = vslp[j]
            seen[ii] = True
        dev_probs.append(np.exp(read_logp(fp_d, dev_rows)))
        dev_sprobs.append(np.exp(read_logp(sfp_d, dev_rows)))
        names.append(d.name)

    if len(names) < n_folds or not seen.all():
        return None
    dlp = probs_to_logp(np.mean(dev_probs, axis=0))
    dslp = probs_to_logp(np.mean(dev_sprobs, axis=0))
    return oof_lp, oof_slp, dlp, dslp, names


def eval_preds(split_name: str, track: str, rows: list[dict], preds: dict[str, str]) -> dict:
    s = score(split_name, track, preds)
    return {
        **{k: float(s[k]) for k in METRICS},
        **{k: float(v) for k, v in decompose(rows, preds).items()},
        **{k: float(v) for k, v in neg_detection(rows, preds).items()},
    }


def main() -> None:
    mt_cache = load_mt_cache()
    fmap = stratified_kfold_map(n_splits=5, seed=42)

    # Load v2 encoder_uniform & legacy predictions for paired bootstrap comparisons
    v2_best = json.loads((RESULTS / "v2_best_ensemble.json").read_text(encoding="utf-8"))
    v2_preds = {}
    legacy_preds = {}
    for t in TRACKS:
        drows = load_rows("dev", t, "all")
        # v2 encoder_uniform
        ents = v2_best["tracks"][t]["models"]
        ws = np.array([e["weight"] for e in ents]); ws /= ws.sum()
        p_v2 = sum(wi * np.exp(read_logp(RUNS_DIR / e["run_name"] / f"logp_dev_{t}.csv", drows)) for wi, e in zip(ws, ents))
        sp_v2 = sum(wi * np.exp(read_logp(RUNS_DIR / e["run_name"] / f"swaplogp_dev_{t}.csv", drows)) for wi, e in zip(ws, ents))
        v2_preds[t] = {"indep": decode(drows, probs_to_logp(p_v2), "indep"), "selfswap": decode_selfswap(drows, probs_to_logp(p_v2), probs_to_logp(sp_v2))}
        # legacy interim best
        ldirs = [RUNS_DIR / f"mdeberta-xnli_{t}_s{s}" for s in (1, 2, 3)]
        lp_leg = probs_to_logp(np.mean([np.exp(read_logp(d / f"logp_dev_{t}.csv", drows)) for d in ldirs], axis=0))
        legacy_preds[t] = {"indep": decode(drows, lp_leg, "indep"), "joint": decode(drows, lp_leg, "joint")}

    families_data: dict[str, dict] = {}
    fam_summary: dict[str, dict] = {}
    for fname, prefix, scope in V3_FAMILIES:
        fam_summary[fname] = {"tracks": {}}
        for t in TRACKS:
            if scope is not None and t != scope:
                continue
            asm = assemble_family(prefix, t, n_folds=5)
            if asm is None:
                continue
            oof_lp, oof_slp, dev_lp, dev_slp, names = asm
            trows = load_rows("train", t, "all")
            drows = load_rows("dev", t, "all")
            families_data.setdefault(t, {})[fname] = {
                "oof_lp": oof_lp, "oof_slp": oof_slp,
                "dev_lp": dev_lp, "dev_slp": dev_slp,
                "run_names": names,
            }
            fam_summary[fname]["tracks"][t] = {
                "oof_indep": eval_preds("train", t, trows, decode(trows, oof_lp, "indep")),
                "oof_selfswap": eval_preds("train", t, trows, decode_selfswap(trows, oof_lp, oof_slp)),
                "dev_indep": eval_preds("dev", t, drows, decode(drows, dev_lp, "indep")),
                "dev_selfswap": eval_preds("dev", t, drows, decode_selfswap(drows, dev_lp, dev_slp)),
            }
        if not fam_summary[fname]["tracks"]:
            del fam_summary[fname]
        elif len(fam_summary[fname]["tracks"]) == 4:
            fam_summary[fname]["dev_avg"] = {
                mode: {k: float(np.mean([fam_summary[fname]["tracks"][t][f"dev_{mode}"][k] for t in TRACKS])) for k in METRICS}
                for mode in ("indep", "selfswap")
            }

    strategies = {
        "v3_uniform": {"tracks": {}},
        "v3_oof_nll_blend": {"tracks": {}},
        "v3_oof_meta_stack": {"tracks": {}},
        "v3_oof_meta_sym": {"tracks": {}},
        "v3_pertrack_winner": {"tracks": {}},
        "v3_winner": {"tracks": {}},
    }
    deploy_candidates: dict[str, dict[str, dict]] = {sn: {} for sn in ("v3_uniform", "v3_oof_nll_blend", "v3_oof_meta_stack", "v3_oof_meta_sym")}
    win_dev_cache: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {sn: {} for sn in deploy_candidates}
    rev_perm_arr = np.array(REV_PERM, dtype=np.int64)
    deploy_cfg: dict = {"tracks": {}, "surface_use_en_pivot": bool(mt_cache)}
    bootstrap: dict = {}

    for t in TRACKS:
        fdict = families_data.get(t, {})
        if not fdict:
            continue
        trows = load_rows("train", t, "all")
        drows = load_rows("dev", t, "all")
        trows_surf = apply_mt_pivot(trows, mt_cache) if mt_cache else trows
        drows_surf = apply_mt_pivot(drows, mt_cache) if mt_cache else drows
        y_oof = np.array([L2I[r["label"]] for r in trows])
        folds_arr = np.array([fmap[r["pair_id"]] for r in trows])

        # Filter strictly by OOF F1 (exclude any family > 12 pts below best OOF family on this track)
        all_names = sorted(fdict.keys())
        oof_f1s = {fn: fam_summary[fn]["tracks"][t]["oof_indep"]["weighted_f1"] for fn in all_names}
        best_oof_f1 = max(oof_f1s.values())
        sel_names = [fn for fn in all_names if (best_oof_f1 - oof_f1s[fn]) <= 0.12]

        oof_lps = [fdict[fn]["oof_lp"] for fn in sel_names]
        oof_slps = [fdict[fn]["oof_slp"] for fn in sel_names]
        dev_lps = [fdict[fn]["dev_lp"] for fn in sel_names]
        dev_slps = [fdict[fn]["dev_slp"] for fn in sel_names]
        oof_ps = [np.exp(x) for x in oof_lps]
        oof_sps = [np.exp(x) for x in oof_slps]
        dev_ps = [np.exp(x) for x in dev_lps]
        dev_sps = [np.exp(x) for x in dev_slps]

        # 1. v3_uniform
        w_uni = np.full(len(sel_names), 1.0 / len(sel_names))
        u_oof_lp = probs_to_logp(sum(wi * p for wi, p in zip(w_uni, oof_ps)))
        u_oof_slp = probs_to_logp(sum(wi * p for wi, p in zip(w_uni, oof_sps)))
        u_dev_lp = probs_to_logp(sum(wi * p for wi, p in zip(w_uni, dev_ps)))
        u_dev_slp = probs_to_logp(sum(wi * p for wi, p in zip(w_uni, dev_sps)))
        strategies["v3_uniform"]["tracks"][t] = {
            "families": sel_names,
            "oof_indep": eval_preds("train", t, trows, decode(trows, u_oof_lp, "indep")),
            "oof_selfswap": eval_preds("train", t, trows, decode_selfswap(trows, u_oof_lp, u_oof_slp)),
            "dev_indep": eval_preds("dev", t, drows, decode(drows, u_dev_lp, "indep")),
            "dev_selfswap": eval_preds("dev", t, drows, decode_selfswap(drows, u_dev_lp, u_dev_slp)),
        }

        # 2. v3_oof_nll_blend (nested 5-fold OOF check + full OOF fit for deployment)
        nested_oof_lp = np.zeros_like(u_oof_lp)
        nested_oof_slp = np.zeros_like(u_oof_slp)
        for f in range(5):
            tr = folds_arr != f; va = folds_arr == f
            wf = optimize_weights_val([p[tr] for p in oof_ps], y_oof[tr])
            nested_oof_lp[va] = probs_to_logp(sum(wi * p[va] for wi, p in zip(wf, oof_ps)))
            nested_oof_slp[va] = probs_to_logp(sum(wi * p[va] for wi, p in zip(wf, oof_sps)))
        w_full = optimize_weights_val(oof_ps, y_oof)
        b_dev_lp = probs_to_logp(sum(wi * p for wi, p in zip(w_full, dev_ps)))
        b_dev_slp = probs_to_logp(sum(wi * p for wi, p in zip(w_full, dev_sps)))
        strategies["v3_oof_nll_blend"]["tracks"][t] = {
            "weights": {fn: round(float(wi), 4) for fn, wi in zip(sel_names, w_full)},
            "oof_indep": eval_preds("train", t, trows, decode(trows, nested_oof_lp, "indep")),
            "oof_selfswap": eval_preds("train", t, trows, decode_selfswap(trows, nested_oof_lp, nested_oof_slp)),
            "dev_indep": eval_preds("dev", t, drows, decode(drows, b_dev_lp, "indep")),
            "dev_selfswap": eval_preds("dev", t, drows, decode_selfswap(drows, b_dev_lp, b_dev_slp)),
        }

        # 3. v3_oof_meta_stack (regularized multinomial LogisticRegression + equivariant surface features)
        X_oof = build_meta_features(oof_lps, trows_surf)
        X_oof_sw = build_meta_features(oof_slps, swap_rows(trows_surf))
        X_dev = build_meta_features(dev_lps, drows_surf)
        X_dev_sw = build_meta_features(dev_slps, swap_rows(drows_surf))

        best_c, best_nll = 0.05, 1e9
        for c_val in (0.005, 0.01, 0.03, 0.05, 0.1, 0.3, 1.0):
            tmp_lp = np.zeros_like(u_oof_lp)
            for f in range(5):
                tr = folds_arr != f; va = folds_arr == f
                sc = StandardScaler().fit(X_oof[tr])
                clf = LogisticRegression(C=c_val, max_iter=1000)
                clf.fit(sc.transform(X_oof[tr]), y_oof[tr])
                tmp_lp[va] = log_softmax_np(clf.decision_function(sc.transform(X_oof[va])))
            nll = float(-np.mean(tmp_lp[np.arange(len(y_oof)), y_oof]))
            if nll < best_nll:
                best_nll, best_c = nll, c_val

        # Nested 5-fold OOF predictions at best_c
        m_oof_lp = np.zeros_like(u_oof_lp)
        m_oof_slp = np.zeros_like(u_oof_slp)
        for f in range(5):
            tr = folds_arr != f; va = folds_arr == f
            sc = StandardScaler().fit(X_oof[tr])
            clf = LogisticRegression(C=best_c, max_iter=1000)
            clf.fit(sc.transform(X_oof[tr]), y_oof[tr])
            m_oof_lp[va] = log_softmax_np(clf.decision_function(sc.transform(X_oof[va])))
            m_oof_slp[va] = log_softmax_np(clf.decision_function(sc.transform(X_oof_sw[va])))

        # Fit final meta-stacker on full 100%-train OOF
        sc_full = StandardScaler().fit(X_oof)
        clf_full = LogisticRegression(C=best_c, max_iter=1000)
        clf_full.fit(sc_full.transform(X_oof), y_oof)
        m_dev_lp = log_softmax_np(clf_full.decision_function(sc_full.transform(X_dev)))
        m_dev_slp = log_softmax_np(clf_full.decision_function(sc_full.transform(X_dev_sw)))
        strategies["v3_oof_meta_stack"]["tracks"][t] = {
            "C": best_c,
            "families": sel_names,
            "oof_indep": eval_preds("train", t, trows, decode(trows, m_oof_lp, "indep")),
            "oof_selfswap": eval_preds("train", t, trows, decode_selfswap(trows, m_oof_lp, m_oof_slp)),
            "dev_indep": eval_preds("dev", t, drows, decode(drows, m_dev_lp, "indep")),
            "dev_selfswap": eval_preds("dev", t, drows, decode_selfswap(drows, m_dev_lp, m_dev_slp)),
        }

        # 4. v3_oof_meta_sym (symmetric augmented meta-stacker: original + swapped rows with rev-NEG weight 0.35)
        y_oof_sw = rev_perm_arr[y_oof]
        sw_orig = np.ones(len(y_oof), dtype=np.float64)
        sw_swap = np.where(y_oof == NEG, 0.35, 1.0)
        best_cs, best_nlls = 0.05, 1e9
        for c_val in (0.005, 0.01, 0.03, 0.05, 0.1, 0.3, 1.0):
            tmp_lp = np.zeros_like(u_oof_lp)
            for f in range(5):
                tr = folds_arr != f; va = folds_arr == f
                X_tr = np.concatenate([X_oof[tr], X_oof_sw[tr]], axis=0)
                y_tr = np.concatenate([y_oof[tr], y_oof_sw[tr]], axis=0)
                w_tr = np.concatenate([sw_orig[tr], sw_swap[tr]], axis=0)
                sc = StandardScaler().fit(X_tr)
                clf = LogisticRegression(C=c_val, max_iter=1000)
                clf.fit(sc.transform(X_tr), y_tr, sample_weight=w_tr)
                tmp_lp[va] = log_softmax_np(clf.decision_function(sc.transform(X_oof[va])))
            nll = float(-np.mean(tmp_lp[np.arange(len(y_oof)), y_oof]))
            if nll < best_nlls:
                best_nlls, best_cs = nll, c_val

        ms_oof_lp = np.zeros_like(u_oof_lp)
        ms_oof_slp = np.zeros_like(u_oof_slp)
        for f in range(5):
            tr = folds_arr != f; va = folds_arr == f
            X_tr = np.concatenate([X_oof[tr], X_oof_sw[tr]], axis=0)
            y_tr = np.concatenate([y_oof[tr], y_oof_sw[tr]], axis=0)
            w_tr = np.concatenate([sw_orig[tr], sw_swap[tr]], axis=0)
            sc = StandardScaler().fit(X_tr)
            clf = LogisticRegression(C=best_cs, max_iter=1000)
            clf.fit(sc.transform(X_tr), y_tr, sample_weight=w_tr)
            ms_oof_lp[va] = log_softmax_np(clf.decision_function(sc.transform(X_oof[va])))
            ms_oof_slp[va] = log_softmax_np(clf.decision_function(sc.transform(X_oof_sw[va])))

        X_all_sym = np.concatenate([X_oof, X_oof_sw], axis=0)
        y_all_sym = np.concatenate([y_oof, y_oof_sw], axis=0)
        w_all_sym = np.concatenate([sw_orig, sw_swap], axis=0)
        sc_sym = StandardScaler().fit(X_all_sym)
        clf_sym = LogisticRegression(C=best_cs, max_iter=1000)
        clf_sym.fit(sc_sym.transform(X_all_sym), y_all_sym, sample_weight=w_all_sym)
        ms_dev_lp = log_softmax_np(clf_sym.decision_function(sc_sym.transform(X_dev)))
        ms_dev_slp = log_softmax_np(clf_sym.decision_function(sc_sym.transform(X_dev_sw)))
        strategies["v3_oof_meta_sym"]["tracks"][t] = {
            "C": best_cs,
            "families": sel_names,
            "oof_indep": eval_preds("train", t, trows, decode(trows, ms_oof_lp, "indep")),
            "oof_selfswap": eval_preds("train", t, trows, decode_selfswap(trows, ms_oof_lp, ms_oof_slp)),
            "dev_indep": eval_preds("dev", t, drows, decode(drows, ms_dev_lp, "indep")),
            "dev_selfswap": eval_preds("dev", t, drows, decode_selfswap(drows, ms_dev_lp, ms_dev_slp)),
        }

        # Cache deployment configs and dev log-probs for all 4 candidate strategies
        deploy_candidates["v3_uniform"][t] = {
            "strategy": "blend", "families": sel_names,
            "family_weights": {fn: round(float(wi), 6) for fn, wi in zip(sel_names, w_uni)},
        }
        deploy_candidates["v3_oof_nll_blend"][t] = {
            "strategy": "blend", "families": sel_names,
            "family_weights": {fn: round(float(wi), 6) for fn, wi in zip(sel_names, w_full)},
        }
        deploy_candidates["v3_oof_meta_stack"][t] = {
            "strategy": "meta_stack", "families": sel_names,
            "scaler_mean": sc_full.mean_.tolist(), "scaler_scale": sc_full.scale_.tolist(),
            "coef": clf_full.coef_.tolist(), "intercept": clf_full.intercept_.tolist(),
        }
        deploy_candidates["v3_oof_meta_sym"][t] = {
            "strategy": "meta_stack", "families": sel_names,
            "scaler_mean": sc_sym.mean_.tolist(), "scaler_scale": sc_sym.scale_.tolist(),
            "coef": clf_sym.coef_.tolist(), "intercept": clf_sym.intercept_.tolist(),
        }
        for sn in deploy_candidates:
            deploy_candidates[sn][t]["models"] = [
                {"family": fn, "run_name": rn} for fn in sel_names for rn in fdict[fn]["run_names"]
            ]
        win_dev_cache["v3_uniform"][t] = (u_dev_lp, u_dev_slp)
        win_dev_cache["v3_oof_nll_blend"][t] = (b_dev_lp, b_dev_slp)
        win_dev_cache["v3_oof_meta_stack"][t] = (m_dev_lp, m_dev_slp)
        win_dev_cache["v3_oof_meta_sym"][t] = (ms_dev_lp, ms_dev_slp)

        # Record per-track OOF winner for transparency
        cand_scores = {
            sn: 0.5 * (strategies[sn]["tracks"][t]["oof_indep"]["weighted_f1"] + strategies[sn]["tracks"][t]["oof_indep"]["hard_cons"])
            for sn in ("v3_uniform", "v3_oof_nll_blend", "v3_oof_meta_stack", "v3_oof_meta_sym")
        }
        pt_win = max(cand_scores, key=cand_scores.get)
        strategies["v3_pertrack_winner"]["tracks"][t] = {
            "chosen_strategy": pt_win,
            "oof_scores": {k: round(100 * v, 2) for k, v in cand_scores.items()},
            **strategies[pt_win]["tracks"][t],
        }

    # Select SINGLE GLOBAL winning strategy across 4-track avg OOF 0.5*(F1 + HardCons) under indep!
    cand_list = ("v3_uniform", "v3_oof_nll_blend", "v3_oof_meta_stack", "v3_oof_meta_sym")
    global_oof_scores = {}
    for sn in cand_list:
        ts_avail = [t for t in TRACKS if t in strategies[sn]["tracks"]]
        if ts_avail:
            global_oof_scores[sn] = float(np.mean([
                0.5 * (strategies[sn]["tracks"][t]["oof_indep"]["weighted_f1"] + strategies[sn]["tracks"][t]["oof_indep"]["hard_cons"])
                for t in ts_avail
            ]))
    global_winner = max(global_oof_scores, key=global_oof_scores.get)
    strategies["v3_winner"]["chosen_strategy"] = global_winner
    strategies["v3_winner"]["global_oof_scores"] = {k: round(100 * v, 2) for k, v in global_oof_scores.items()}

    for t in TRACKS:
        if t not in strategies[global_winner]["tracks"]:
            continue
        drows = load_rows("dev", t, "all")
        strategies["v3_winner"]["tracks"][t] = {
            "chosen_strategy": global_winner,
            "global_oof_scores": {k: round(100 * v, 2) for k, v in global_oof_scores.items()},
            **strategies[global_winner]["tracks"][t],
        }
        win_dev_lp, win_dev_slp = win_dev_cache[global_winner][t]
        win_ind_p = decode(drows, win_dev_lp, "indep")
        win_ss_p = decode_selfswap(drows, win_dev_lp, win_dev_slp)
        bootstrap[t] = {
            "v3_ind_vs_v2_ind": cluster_bootstrap(t, win_ind_p, v2_preds[t]["indep"]),
            "v3_ss_vs_v2_ss": cluster_bootstrap(t, win_ss_p, v2_preds[t]["selfswap"]),
            "v3_ss_vs_v3_ind": cluster_bootstrap(t, win_ss_p, win_ind_p),
            "v3_ind_vs_legacy_ind": cluster_bootstrap(t, win_ind_p, legacy_preds[t]["indep"]),
            "v3_ss_vs_legacy_joint": cluster_bootstrap(t, win_ss_p, legacy_preds[t]["joint"]),
        }
        deploy_cfg["tracks"][t] = deploy_candidates[global_winner][t]

    for sn, sd in strategies.items():
        if len(sd["tracks"]) == 4:
            sd["dev_avg"] = {
                mode: {k: float(np.mean([sd["tracks"][t][f"dev_{mode}"][k] for t in TRACKS])) for k in METRICS}
                for mode in ("indep", "selfswap")
            }
            sd["oof_avg"] = {
                mode: {k: float(np.mean([sd["tracks"][t][f"oof_{mode}"][k] for t in TRACKS])) for k in METRICS}
                for mode in ("indep", "selfswap")
            }

    out = {"families": fam_summary, "strategies": strategies, "bootstrap": bootstrap}
    (RESULTS / "v3_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (RESULTS / "v3_best_system.json").write_text(json.dumps(deploy_cfg, indent=2) + "\n", encoding="utf-8")

    print("\n=== V3 INDIVIDUAL FAMILIES (5-fold OOF & dev) ===")
    for fn, fd in fam_summary.items():
        if "dev_avg" in fd:
            oi = fd["dev_avg"]["indep"]; os_ = fd["dev_avg"]["selfswap"]
            print(f"  {fn:34s} [ALL4] DEV_ind={100*oi['weighted_f1']:.1f}/{100*oi['soft_cons']:.1f}/{100*oi['hard_cons']:.1f}  DEV_ss={100*os_['weighted_f1']:.1f}/{100*os_['soft_cons']:.1f}/{100*os_['hard_cons']:.1f}")
        else:
            for t, td in fd["tracks"].items():
                oi = td["dev_indep"]; os_ = td["dev_selfswap"]
                print(f"  {fn:34s} [{TRACK_NAMES[t]:4s}] DEV_ind={100*oi['weighted_f1']:.1f}/{100*oi['soft_cons']:.1f}/{100*oi['hard_cons']:.1f}  DEV_ss={100*os_['weighted_f1']:.1f}/{100*os_['soft_cons']:.1f}/{100*os_['hard_cons']:.1f}")

    print(f"\n=== V3 ENSEMBLE / STACKING STRATEGIES (4-track avg; global winner={global_winner}) ===")
    for sn in ("v3_uniform", "v3_oof_nll_blend", "v3_oof_meta_stack", "v3_oof_meta_sym", "v3_pertrack_winner", "v3_winner"):
        sd = strategies[sn]
        if "dev_avg" in sd:
            oi, os_ = sd["oof_avg"]["indep"], sd["oof_avg"]["selfswap"]
            di, ds = sd["dev_avg"]["indep"], sd["dev_avg"]["selfswap"]
            print(f"  {sn:18s} OOF_ind={100*oi['weighted_f1']:.2f}/{100*oi['hard_cons']:.2f} | DEV_ind={100*di['weighted_f1']:.2f}/{100*di['soft_cons']:.2f}/{100*di['hard_cons']:.2f} | DEV_ss={100*ds['weighted_f1']:.2f}/{100*ds['soft_cons']:.2f}/{100*ds['hard_cons']:.2f}")
    print("\nSaved results/v3_summary.json and results/v3_best_system.json")


if __name__ == "__main__":
    main()
