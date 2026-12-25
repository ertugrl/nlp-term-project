"""5-Fold OOF Evaluation, Grouped Meta-Stacking, Calibration, and Teacher Exporter (v4).

Zero dev leakage guaranteed:
- Automatically discovers ALL completed 5-fold v4-* families in local results/runs and/or
  --extra_runs_dir, combined with all 10 v3-* families.
- Uses strictly per-instance reversal-equivariant grouped meta-features (v4_grouped):
  base family log-probs, entropies, std, surface features + LLM vs Encoder and EN-pivot
  vs Native group mean log-probs and L1 disagreement.
- Evaluates strictly via nested 5-fold CV on train OOF (seed=42):
  1. v4_uniform
  2. v4_oof_meta_stack
  3. v4_oof_meta_sym
  4. v4_oof_two_stage_sym
  5. v4_oof_lgbm_sym          (when lightgbm is installed)
  6. v4_oof_meta_blend_sym    (OOF-NLL convex blend of meta_sym + two_stage_sym [+ lgbm_sym])
  7. v4_oof_meta_sym_cal      (meta_sym + symmetric 2-param OOF logit bias [b_eq,0,0,b_neg])
  8. v4_oof_meta_blend_sym_cal
- Exports strictly train-OOF teacher self-swap CSVs (--export_teacher_oof) for Rule-1-safe
  self-swap -> indep Self-Distillation.
- Prints clear Target Gap Summary vs v3 and clean Top-3 benchmark (87.5 F1 / 91.5 HardCons).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from dico.common import (
    L2I,
    NEG,
    REV_PERM,
    RESULTS,
    TRACK_NAMES,
    TRACKS,
    decode,
    decode_selfswap,
    input_key,
    load_rows,
    load_rows_fold,
    read_logp,
    stratified_kfold_map,
    swap_rows,
    write_logp,
)
from ensemble_and_calibrate import cluster_bootstrap, optimize_weights_val, probs_to_logp
from mt_pivot import DEFAULT_CACHE_PATH as LEGACY_MT_CACHE
from mt_pivot import apply_mt_pivot, load_mt_cache
from mt_pivot_v4 import DEFAULT_MT_V4_CACHE
from stack_and_eval_v3 import (
    METRICS,
    RUNS_DIR,
    V3_FAMILIES,
    build_meta_features,
    eval_preds,
    log_softmax_np,
)

try:
    import lightgbm as lgb
except ImportError:
    lgb = None

MT_V3_CACHE = RESULTS / "mt_cache" / "llm_clean_to_en.json"

V4_KNOWN_SCOPES = {
    "v4-latxa-8b-eu": "track3",
    "v4-roberta-bne-es": "track2",
    "v4-beto-xnli-es": "track2",
}
_V4_RUN_RE = re.compile(r"^(v4-.+)_f([0-4])$")
C_GRID = (0.005, 0.01, 0.03, 0.05, 0.1, 0.3, 1.0)
REV_PERM_ARR = np.array(REV_PERM, dtype=np.int64)

V3_REF_INDEP = (82.08, 91.95, 86.33)
V3_REF_SS = (82.91, 96.00, 89.11)
TOP3_TARGET_F1 = 87.5
TOP3_TARGET_HARD = 91.5


def is_llm_family(fn: str) -> bool:
    low = fn.lower()
    return any(k in low for k in ("qwen", "latxa", "llama", "mistral", "gemma"))


def is_enpivot_family(fn: str) -> bool:
    low = fn.lower()
    return any(k in low for k in ("enpivot", "mtv2", "mtv3", "distill-deberta"))


def build_meta_features_v4(
    logps: list[np.ndarray],
    fam_names: list[str],
    rows: list[dict],
) -> np.ndarray:
    """Base equivariant meta features + LLM/Encoder and EN-pivot/Native group-agreement."""
    parts = [build_meta_features(logps, rows)]
    probs = [np.exp(lp) for lp in logps]

    llm_idx = [i for i, fn in enumerate(fam_names) if is_llm_family(fn)]
    enc_idx = [i for i, fn in enumerate(fam_names) if not is_llm_family(fn)]
    if llm_idx and enc_idx:
        p_llm = np.mean([probs[i] for i in llm_idx], axis=0)
        p_enc = np.mean([probs[i] for i in enc_idx], axis=0)
        l1_le = np.sum(np.abs(p_llm - p_enc), axis=1, keepdims=True)
        parts.extend([probs_to_logp(p_llm), probs_to_logp(p_enc), l1_le])

    piv_idx = [i for i, fn in enumerate(fam_names) if is_enpivot_family(fn)]
    nat_idx = [i for i, fn in enumerate(fam_names) if not is_enpivot_family(fn)]
    if piv_idx and nat_idx:
        p_piv = np.mean([probs[i] for i in piv_idx], axis=0)
        p_nat = np.mean([probs[i] for i in nat_idx], axis=0)
        l1_pn = np.sum(np.abs(p_piv - p_nat), axis=1, keepdims=True)
        parts.extend([probs_to_logp(p_piv), probs_to_logp(p_nat), l1_pn])

    return np.concatenate(parts, axis=1)


def discover_v4_families(extra_runs_dir: Path | None) -> list[tuple[str, str, str | None]]:
    prefixes: set[str] = set()
    for base in (extra_runs_dir, RUNS_DIR):
        if base is None or not base.exists():
            continue
        for child in base.iterdir():
            if not child.is_dir():
                continue
            m = _V4_RUN_RE.match(child.name)
            if m:
                prefixes.add(m.group(1))
    known_v3 = {name for name, _, _ in V3_FAMILIES}
    out = list(V3_FAMILIES)
    for pfx in sorted(prefixes):
        if pfx not in known_v3:
            out.append((pfx, pfx, V4_KNOWN_SCOPES.get(pfx)))
    return out


def find_run_dir(run_name: str, extra_runs_dir: Path | None) -> Path | None:
    if extra_runs_dir is not None:
        cand = extra_runs_dir / run_name
        if cand.exists():
            return cand
    cand = RUNS_DIR / run_name
    if cand.exists():
        return cand
    return None


def assemble_family_v4(
    prefix: str,
    track: str,
    extra_runs_dir: Path | None,
    n_folds: int = 5,
):
    train_rows = load_rows("train", track, "all")
    dev_rows = load_rows("dev", track, "all")
    id_to_idx = {r["instance_id"]: i for i, r in enumerate(train_rows)}

    oof_lp = np.zeros((len(train_rows), 4), dtype=np.float64)
    oof_slp = np.zeros((len(train_rows), 4), dtype=np.float64)
    seen = np.zeros(len(train_rows), dtype=bool)
    dev_probs, dev_sprobs, names = [], [], []

    for f in range(n_folds):
        d = find_run_dir(f"{prefix}_f{f}", extra_runs_dir)
        if d is None or not (d / "train_log.json").exists():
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


def sigmoid_np(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def combine_two_stage(p_rev: np.ndarray, p3: np.ndarray) -> np.ndarray:
    p_rev = np.clip(p_rev, 1e-7, 1.0 - 1e-7)
    p_full = np.column_stack(
        [
            p_rev * p3[:, 0],
            p_rev * p3[:, 1],
            p_rev * p3[:, 2],
            1.0 - p_rev,
        ]
    )
    return np.log(np.clip(p_full, 1e-12, 1.0))


def apply_sym_bias(logp: np.ndarray, sym_bias: list[float] | np.ndarray) -> np.ndarray:
    b = np.asarray(sym_bias, dtype=np.float64).reshape(1, 4)
    return log_softmax_np(logp + b)


def build_rev_pair_indices(rows: list[dict], y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build (idx_a, idx_b) index arrays for reversible pairs strictly inside a train subset."""
    by_pair_key: dict[tuple, int] = {}
    pairs_a: list[int] = []
    pairs_b: list[int] = []
    for i, r in enumerate(rows):
        if y[i] == NEG:
            continue
        k = input_key(r)
        rk = (r["pair_id"], k[1], k[0])
        if rk in by_pair_key:
            pairs_a.append(by_pair_key[rk])
            pairs_b.append(i)
        else:
            by_pair_key[(r["pair_id"], k[0], k[1])] = i
    return np.array(pairs_a, dtype=np.int64), np.array(pairs_b, dtype=np.int64)


def fast_weighted_f1_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    n = max(len(y_true), 1)
    wf1 = 0.0
    for c in range(4):
        sup = int(np.sum(y_true == c))
        if sup == 0:
            continue
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = sup - tp
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        wf1 += (sup / n) * f1
    return float(wf1)


def fit_sym_bias_oof(
    logp: np.ndarray,
    rows: list[dict],
    y: np.ndarray,
) -> list[float]:
    """Fit reversal-equivariant 2-param logit bias [b_eq, 0, 0, b_neg] on train-OOF."""
    pa, pb = build_rev_pair_indices(rows, y)
    has_pairs = len(pa) > 0
    best_obj = -1e9
    best_bias = [0.0, 0.0, 0.0, 0.0]
    for b_eq in np.linspace(-0.6, 0.6, 13):
        for b_neg in np.linspace(-0.8, 0.8, 17):
            cand = logp + np.array([[b_eq, 0.0, 0.0, b_neg]], dtype=np.float64)
            pred = np.argmax(cand, axis=1)
            wf1 = fast_weighted_f1_np(y, pred)
            hc = float(np.mean(REV_PERM_ARR[pred[pb]] == pred[pa])) if has_pairs else wf1
            obj = 0.5 * (wf1 + hc) - 1e-4 * (b_eq * b_eq + b_neg * b_neg)
            if obj > best_obj:
                best_obj = obj
                best_bias = [round(float(b_eq), 4), 0.0, 0.0, round(float(b_neg), 4)]
    return best_bias


def reconstruct_v3_preds(
    v3_best_path: Path,
    legacy_mt_cache: dict[str, str],
) -> dict[str, dict[str, dict[str, str]]]:
    if not v3_best_path.exists():
        return {}
    cfg = json.loads(v3_best_path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, dict[str, str]]] = {}
    for t in TRACKS:
        if t not in cfg.get("tracks", {}):
            continue
        tcfg = cfg["tracks"][t]
        drows = load_rows("dev", t, "all")
        fams = tcfg["families"]
        fam_lps, fam_slps = [], []
        ok = True
        for fn in fams:
            rns = [e["run_name"] for e in tcfg["models"] if e["family"] == fn]
            if not all((RUNS_DIR / rn / f"logp_dev_{t}.csv").exists() for rn in rns):
                ok = False
                break
            p = np.mean([np.exp(read_logp(RUNS_DIR / rn / f"logp_dev_{t}.csv", drows)) for rn in rns], axis=0)
            sp = np.mean([np.exp(read_logp(RUNS_DIR / rn / f"swaplogp_dev_{t}.csv", drows)) for rn in rns], axis=0)
            fam_lps.append(np.log(np.clip(p, 1e-12, 1.0)))
            fam_slps.append(np.log(np.clip(sp, 1e-12, 1.0)))
        if not ok:
            continue
        if tcfg["strategy"] == "blend":
            ws = np.array([float(tcfg["family_weights"][fn]) for fn in fams], dtype=np.float64)
            ws /= ws.sum()
            lp = probs_to_logp(sum(wi * np.exp(x) for wi, x in zip(ws, fam_lps)))
            slp = probs_to_logp(sum(wi * np.exp(x) for wi, x in zip(ws, fam_slps)))
        else:
            srows = apply_mt_pivot(drows, legacy_mt_cache) if (cfg.get("surface_use_en_pivot") and legacy_mt_cache) else drows
            mean = np.array(tcfg["scaler_mean"], dtype=np.float64)
            scale = np.array(tcfg["scaler_scale"], dtype=np.float64)
            coef = np.array(tcfg["coef"], dtype=np.float64)
            inter = np.array(tcfg["intercept"], dtype=np.float64)
            X = (build_meta_features(fam_lps, srows) - mean) / scale
            Xsw = (build_meta_features(fam_slps, swap_rows(srows)) - mean) / scale
            lp = log_softmax_np(X @ coef.T + inter)
            slp = log_softmax_np(Xsw @ coef.T + inter)
        out[t] = {
            "indep": decode(drows, lp, "indep"),
            "selfswap": decode_selfswap(drows, lp, slp),
        }
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--extra_runs_dir", default=None)
    p.add_argument("--mt_cache", default=None)
    p.add_argument("--max_oof_gap", type=float, default=0.08)
    p.add_argument("--auto_oof_gap", action="store_true")
    p.add_argument("--family_mode", choices=["all", "non_distill", "distill_only"], default="all")
    p.add_argument("--export_teacher_oof", default=None)
    p.add_argument("--teacher_strategy", choices=["best_ss", "winner"], default="best_ss")
    p.add_argument("--out_summary", default=str(RESULTS / "v4_summary.json"))
    p.add_argument("--out_best", default=str(RESULTS / "v4_best_system.json"))
    p.add_argument("--no_bootstrap", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    extra_runs = Path(args.extra_runs_dir) if args.extra_runs_dir else None

    if args.mt_cache:
        mt_cache_path = Path(args.mt_cache)
    elif MT_V3_CACHE.exists():
        mt_cache_path = MT_V3_CACHE
    elif DEFAULT_MT_V4_CACHE.exists():
        mt_cache_path = DEFAULT_MT_V4_CACHE
    else:
        mt_cache_path = LEGACY_MT_CACHE
    mt_cache = load_mt_cache(mt_cache_path) if mt_cache_path.exists() else {}
    legacy_mt_cache = load_mt_cache(LEGACY_MT_CACHE) if LEGACY_MT_CACHE.exists() else {}
    fmap = stratified_kfold_map(n_splits=5, seed=42)

    all_families = discover_v4_families(extra_runs)
    if args.family_mode == "non_distill":
        all_families = [f for f in all_families if "distill" not in f[0].lower()]
    elif args.family_mode == "distill_only":
        all_families = [f for f in all_families if "distill" in f[0].lower()]
    n_v4_discovered = sum(1 for fn, _, _ in all_families if fn.startswith("v4-"))
    print(
        f"[stack_v4] mode={args.family_mode} discovered={len(all_families)} families ({n_v4_discovered} v4-*) | "
        f"surface_mt={mt_cache_path.name} ({len(mt_cache)}) | max_oof_gap={args.max_oof_gap} "
        f"auto_oof_gap={args.auto_oof_gap} | lightgbm={'yes' if lgb is not None else 'no'}",
        flush=True,
    )

    v2_preds: dict = {}
    v2_best_path = RESULTS / "v2_best_ensemble.json"
    if not args.no_bootstrap and v2_best_path.exists():
        v2_best = json.loads(v2_best_path.read_text(encoding="utf-8"))
        for t in TRACKS:
            drows = load_rows("dev", t, "all")
            ents = v2_best["tracks"][t]["models"]
            ws = np.array([e["weight"] for e in ents], dtype=np.float64)
            ws /= ws.sum()
            p_v2 = sum(wi * np.exp(read_logp(RUNS_DIR / e["run_name"] / f"logp_dev_{t}.csv", drows)) for wi, e in zip(ws, ents))
            sp_v2 = sum(wi * np.exp(read_logp(RUNS_DIR / e["run_name"] / f"swaplogp_dev_{t}.csv", drows)) for wi, e in zip(ws, ents))
            v2_preds[t] = {
                "indep": decode(drows, probs_to_logp(p_v2), "indep"),
                "selfswap": decode_selfswap(drows, probs_to_logp(p_v2), probs_to_logp(sp_v2)),
            }
    v3_preds = {} if args.no_bootstrap else reconstruct_v3_preds(RESULTS / "v3_best_system.json", legacy_mt_cache)

    families_data: dict[str, dict] = {}
    fam_summary: dict[str, dict] = {}
    for fname, prefix, scope in all_families:
        fam_summary[fname] = {"tracks": {}}
        for t in TRACKS:
            if scope is not None and t != scope:
                continue
            asm = assemble_family_v4(prefix, t, extra_runs, n_folds=5)
            if asm is None:
                continue
            oof_lp, oof_slp, dev_lp, dev_slp, names = asm
            trows = load_rows("train", t, "all")
            drows = load_rows("dev", t, "all")
            families_data.setdefault(t, {})[fname] = {
                "oof_lp": oof_lp,
                "oof_slp": oof_slp,
                "dev_lp": dev_lp,
                "dev_slp": dev_slp,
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
                mode: {
                    k: float(np.mean([fam_summary[fname]["tracks"][t][f"dev_{mode}"][k] for t in TRACKS]))
                    for k in METRICS
                }
                for mode in ("indep", "selfswap")
            }

    cand_list = [
        "v4_uniform",
        "v4_oof_meta_stack",
        "v4_oof_meta_sym",
        "v4_oof_meta_sym_bal",
        "v4_oof_two_stage_sym",
    ]
    if lgb is not None:
        cand_list.append("v4_oof_lgbm_sym")
    cand_list.extend(
        [
            "v4_oof_meta_blend_sym",
            "v4_oof_meta_sym_cal",
            "v4_oof_meta_blend_sym_cal",
        ]
    )

    strategies: dict[str, dict] = {sn: {"tracks": {}} for sn in cand_list}
    strategies["v4_pertrack_winner"] = {"tracks": {}}
    strategies["v4_winner"] = {"tracks": {}}

    deploy_candidates: dict[str, dict[str, dict]] = {sn: {} for sn in cand_list}
    oof_cache: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {sn: {} for sn in cand_list}
    dev_cache: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {sn: {} for sn in cand_list}

    deploy_cfg: dict = {
        "tracks": {},
        "feature_mode": "v4_grouped",
        "surface_use_en_pivot": bool(mt_cache),
        "surface_mt_cache_name": mt_cache_path.name if mt_cache else None,
    }
    bootstrap: dict = {}

    for t in TRACKS:
        fdict = families_data.get(t, {})
        if not fdict:
            continue
        trows = load_rows("train", t, "all")
        drows = load_rows("dev", t, "all")
        trows_surf = apply_mt_pivot(trows, mt_cache) if mt_cache else trows
        drows_surf = apply_mt_pivot(drows, mt_cache) if mt_cache else drows
        y_oof = np.array([L2I[r["label"]] for r in trows], dtype=np.int64)
        folds_arr = np.array([fmap[r["pair_id"]] for r in trows], dtype=np.int64)

        all_names = sorted(fdict.keys())
        oof_f1s = {fn: fam_summary[fn]["tracks"][t]["oof_indep"]["weighted_f1"] for fn in all_names}
        best_oof_f1 = max(oof_f1s.values())
        chosen_gap = args.max_oof_gap
        if args.auto_oof_gap:
            best_gap_obj = -1e9
            best_sel = all_names
            sw_orig_g = np.ones(len(y_oof), dtype=np.float64)
            sw_swap_g = np.where(y_oof == NEG, 0.35, 1.0)
            y_oof_sw_g = REV_PERM_ARR[y_oof]
            seen_subsets: set[tuple[str, ...]] = set()
            for gap in (0.03, 0.04, 0.05, 0.06, 0.08, 0.12):
                cand_sel = [fn for fn in all_names if (best_oof_f1 - oof_f1s[fn]) <= gap]
                if len(cand_sel) < 3:
                    continue
                key_sel = tuple(cand_sel)
                if key_sel in seen_subsets:
                    continue
                seen_subsets.add(key_sel)
                Xg = build_meta_features_v4([fdict[fn]["oof_lp"] for fn in cand_sel], cand_sel, trows_surf)
                Xg_sw = build_meta_features_v4([fdict[fn]["oof_slp"] for fn in cand_sel], cand_sel, swap_rows(trows_surf))
                tmp_lp = np.zeros((len(y_oof), 4), dtype=np.float64)
                for f in range(5):
                    tr = folds_arr != f
                    va = folds_arr == f
                    Xtr = np.concatenate([Xg[tr], Xg_sw[tr]], axis=0)
                    ytr = np.concatenate([y_oof[tr], y_oof_sw_g[tr]], axis=0)
                    wtr = np.concatenate([sw_orig_g[tr], sw_swap_g[tr]], axis=0)
                    scg = StandardScaler().fit(Xtr)
                    clfg = LogisticRegression(C=0.05, max_iter=1000)
                    clfg.fit(scg.transform(Xtr), ytr, sample_weight=wtr)
                    tmp_lp[va] = log_softmax_np(clfg.decision_function(scg.transform(Xg[va])))
                ev_g = eval_preds("train", t, trows, decode(trows, tmp_lp, "indep"))
                obj_g = 0.5 * (ev_g["weighted_f1"] + ev_g["hard_cons"])
                if obj_g > best_gap_obj:
                    best_gap_obj = obj_g
                    chosen_gap = gap
                    best_sel = cand_sel
            sel_names = best_sel
            print(
                f"[stack_v4] auto_oof_gap[{TRACK_NAMES[t]}]: gap={chosen_gap} OOF_sel={100*best_gap_obj:.2f} "
                f"n_fams={len(sel_names)}/{len(all_names)} -> {sel_names}",
                flush=True,
            )
        else:
            sel_names = [fn for fn in all_names if (best_oof_f1 - oof_f1s[fn]) <= args.max_oof_gap]
            if len(sel_names) < 2:
                sel_names = all_names

        oof_lps = [fdict[fn]["oof_lp"] for fn in sel_names]
        oof_slps = [fdict[fn]["oof_slp"] for fn in sel_names]
        dev_lps = [fdict[fn]["dev_lp"] for fn in sel_names]
        dev_slps = [fdict[fn]["dev_slp"] for fn in sel_names]
        oof_ps = [np.exp(x) for x in oof_lps]
        oof_sps = [np.exp(x) for x in oof_slps]
        dev_ps = [np.exp(x) for x in dev_lps]
        dev_sps = [np.exp(x) for x in dev_slps]

        # 1. v4_uniform
        w_uni = np.full(len(sel_names), 1.0 / len(sel_names))
        u_oof_lp = probs_to_logp(sum(wi * p for wi, p in zip(w_uni, oof_ps)))
        u_oof_slp = probs_to_logp(sum(wi * p for wi, p in zip(w_uni, oof_sps)))
        u_dev_lp = probs_to_logp(sum(wi * p for wi, p in zip(w_uni, dev_ps)))
        u_dev_slp = probs_to_logp(sum(wi * p for wi, p in zip(w_uni, dev_sps)))
        strategies["v4_uniform"]["tracks"][t] = {
            "families": sel_names,
            "oof_indep": eval_preds("train", t, trows, decode(trows, u_oof_lp, "indep")),
            "oof_selfswap": eval_preds("train", t, trows, decode_selfswap(trows, u_oof_lp, u_oof_slp)),
            "dev_indep": eval_preds("dev", t, drows, decode(drows, u_dev_lp, "indep")),
            "dev_selfswap": eval_preds("dev", t, drows, decode_selfswap(drows, u_dev_lp, u_dev_slp)),
        }
        deploy_candidates["v4_uniform"][t] = {
            "strategy": "blend",
            "families": sel_names,
            "family_weights": {fn: round(float(wi), 6) for fn, wi in zip(sel_names, w_uni)},
        }
        oof_cache["v4_uniform"][t] = (u_oof_lp, u_oof_slp)
        dev_cache["v4_uniform"][t] = (u_dev_lp, u_dev_slp)

        # Shared grouped equivariant meta features
        X_oof = build_meta_features_v4(oof_lps, sel_names, trows_surf)
        X_oof_sw = build_meta_features_v4(oof_slps, sel_names, swap_rows(trows_surf))
        X_dev = build_meta_features_v4(dev_lps, sel_names, drows_surf)
        X_dev_sw = build_meta_features_v4(dev_slps, sel_names, swap_rows(drows_surf))

        y_oof_sw = REV_PERM_ARR[y_oof]
        sw_orig = np.ones(len(y_oof), dtype=np.float64)
        sw_swap = np.where(y_oof == NEG, 0.35, 1.0)
        X_all_sym = np.concatenate([X_oof, X_oof_sw], axis=0)
        y_all_sym = np.concatenate([y_oof, y_oof_sw], axis=0)
        w_all_sym = np.concatenate([sw_orig, sw_swap], axis=0)

        # 2. v4_oof_meta_stack
        best_c, best_nll = 0.05, 1e9
        for c_val in C_GRID:
            tmp_lp = np.zeros_like(u_oof_lp)
            for f in range(5):
                tr = folds_arr != f
                va = folds_arr == f
                sc = StandardScaler().fit(X_oof[tr])
                clf = LogisticRegression(C=c_val, max_iter=1000)
                clf.fit(sc.transform(X_oof[tr]), y_oof[tr])
                tmp_lp[va] = log_softmax_np(clf.decision_function(sc.transform(X_oof[va])))
            nll = float(-np.mean(tmp_lp[np.arange(len(y_oof)), y_oof]))
            if nll < best_nll:
                best_nll, best_c = nll, c_val

        m_oof_lp = np.zeros_like(u_oof_lp)
        m_oof_slp = np.zeros_like(u_oof_slp)
        for f in range(5):
            tr = folds_arr != f
            va = folds_arr == f
            sc = StandardScaler().fit(X_oof[tr])
            clf = LogisticRegression(C=best_c, max_iter=1000)
            clf.fit(sc.transform(X_oof[tr]), y_oof[tr])
            m_oof_lp[va] = log_softmax_np(clf.decision_function(sc.transform(X_oof[va])))
            m_oof_slp[va] = log_softmax_np(clf.decision_function(sc.transform(X_oof_sw[va])))
        sc_full = StandardScaler().fit(X_oof)
        clf_full = LogisticRegression(C=best_c, max_iter=1000)
        clf_full.fit(sc_full.transform(X_oof), y_oof)
        m_dev_lp = log_softmax_np(clf_full.decision_function(sc_full.transform(X_dev)))
        m_dev_slp = log_softmax_np(clf_full.decision_function(sc_full.transform(X_dev_sw)))
        strategies["v4_oof_meta_stack"]["tracks"][t] = {
            "C": best_c,
            "families": sel_names,
            "oof_indep": eval_preds("train", t, trows, decode(trows, m_oof_lp, "indep")),
            "oof_selfswap": eval_preds("train", t, trows, decode_selfswap(trows, m_oof_lp, m_oof_slp)),
            "dev_indep": eval_preds("dev", t, drows, decode(drows, m_dev_lp, "indep")),
            "dev_selfswap": eval_preds("dev", t, drows, decode_selfswap(drows, m_dev_lp, m_dev_slp)),
        }
        deploy_candidates["v4_oof_meta_stack"][t] = {
            "strategy": "meta_stack",
            "families": sel_names,
            "scaler_mean": sc_full.mean_.tolist(),
            "scaler_scale": sc_full.scale_.tolist(),
            "coef": clf_full.coef_.tolist(),
            "intercept": clf_full.intercept_.tolist(),
        }
        oof_cache["v4_oof_meta_stack"][t] = (m_oof_lp, m_oof_slp)
        dev_cache["v4_oof_meta_stack"][t] = (m_dev_lp, m_dev_slp)

        # 3. v4_oof_meta_sym
        best_cs, best_nlls = 0.05, 1e9
        for c_val in C_GRID:
            tmp_lp = np.zeros_like(u_oof_lp)
            for f in range(5):
                tr = folds_arr != f
                va = folds_arr == f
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
            tr = folds_arr != f
            va = folds_arr == f
            X_tr = np.concatenate([X_oof[tr], X_oof_sw[tr]], axis=0)
            y_tr = np.concatenate([y_oof[tr], y_oof_sw[tr]], axis=0)
            w_tr = np.concatenate([sw_orig[tr], sw_swap[tr]], axis=0)
            sc = StandardScaler().fit(X_tr)
            clf = LogisticRegression(C=best_cs, max_iter=1000)
            clf.fit(sc.transform(X_tr), y_tr, sample_weight=w_tr)
            ms_oof_lp[va] = log_softmax_np(clf.decision_function(sc.transform(X_oof[va])))
            ms_oof_slp[va] = log_softmax_np(clf.decision_function(sc.transform(X_oof_sw[va])))
        sc_sym = StandardScaler().fit(X_all_sym)
        clf_sym = LogisticRegression(C=best_cs, max_iter=1000)
        clf_sym.fit(sc_sym.transform(X_all_sym), y_all_sym, sample_weight=w_all_sym)
        ms_dev_lp = log_softmax_np(clf_sym.decision_function(sc_sym.transform(X_dev)))
        ms_dev_slp = log_softmax_np(clf_sym.decision_function(sc_sym.transform(X_dev_sw)))
        strategies["v4_oof_meta_sym"]["tracks"][t] = {
            "C": best_cs,
            "families": sel_names,
            "oof_indep": eval_preds("train", t, trows, decode(trows, ms_oof_lp, "indep")),
            "oof_selfswap": eval_preds("train", t, trows, decode_selfswap(trows, ms_oof_lp, ms_oof_slp)),
            "dev_indep": eval_preds("dev", t, drows, decode(drows, ms_dev_lp, "indep")),
            "dev_selfswap": eval_preds("dev", t, drows, decode_selfswap(drows, ms_dev_lp, ms_dev_slp)),
        }
        ms_sub_cfg = {
            "strategy": "meta_stack",
            "families": sel_names,
            "scaler_mean": sc_sym.mean_.tolist(),
            "scaler_scale": sc_sym.scale_.tolist(),
            "coef": clf_sym.coef_.tolist(),
            "intercept": clf_sym.intercept_.tolist(),
        }
        deploy_candidates["v4_oof_meta_sym"][t] = dict(ms_sub_cfg)
        oof_cache["v4_oof_meta_sym"][t] = (ms_oof_lp, ms_oof_slp)
        dev_cache["v4_oof_meta_sym"][t] = (ms_dev_lp, ms_dev_slp)

        # 3b. v4_oof_meta_sym_bal (class-prior-balanced symmetric augmentation: weight 1.0+1.0=2.0 for ALL classes incl. NEG)
        w_all_bal = np.ones(len(y_all_sym), dtype=np.float64)
        best_cb, best_nllb = 0.05, 1e9
        for c_val in C_GRID:
            tmp_lp = np.zeros_like(u_oof_lp)
            for f in range(5):
                tr = folds_arr != f
                va = folds_arr == f
                X_tr = np.concatenate([X_oof[tr], X_oof_sw[tr]], axis=0)
                y_tr = np.concatenate([y_oof[tr], y_oof_sw[tr]], axis=0)
                sc = StandardScaler().fit(X_tr)
                clf = LogisticRegression(C=c_val, max_iter=1000)
                clf.fit(sc.transform(X_tr), y_tr)
                tmp_lp[va] = log_softmax_np(clf.decision_function(sc.transform(X_oof[va])))
            nll = float(-np.mean(tmp_lp[np.arange(len(y_oof)), y_oof]))
            if nll < best_nllb:
                best_nllb, best_cb = nll, c_val

        msb_oof_lp = np.zeros_like(u_oof_lp)
        msb_oof_slp = np.zeros_like(u_oof_slp)
        for f in range(5):
            tr = folds_arr != f
            va = folds_arr == f
            X_tr = np.concatenate([X_oof[tr], X_oof_sw[tr]], axis=0)
            y_tr = np.concatenate([y_oof[tr], y_oof_sw[tr]], axis=0)
            sc = StandardScaler().fit(X_tr)
            clf = LogisticRegression(C=best_cb, max_iter=1000)
            clf.fit(sc.transform(X_tr), y_tr)
            msb_oof_lp[va] = log_softmax_np(clf.decision_function(sc.transform(X_oof[va])))
            msb_oof_slp[va] = log_softmax_np(clf.decision_function(sc.transform(X_oof_sw[va])))
        sc_bal = StandardScaler().fit(X_all_sym)
        clf_bal = LogisticRegression(C=best_cb, max_iter=1000)
        clf_bal.fit(sc_bal.transform(X_all_sym), y_all_sym, sample_weight=w_all_bal)
        msb_dev_lp = log_softmax_np(clf_bal.decision_function(sc_bal.transform(X_dev)))
        msb_dev_slp = log_softmax_np(clf_bal.decision_function(sc_bal.transform(X_dev_sw)))
        strategies["v4_oof_meta_sym_bal"]["tracks"][t] = {
            "C": best_cb,
            "families": sel_names,
            "oof_indep": eval_preds("train", t, trows, decode(trows, msb_oof_lp, "indep")),
            "oof_selfswap": eval_preds("train", t, trows, decode_selfswap(trows, msb_oof_lp, msb_oof_slp)),
            "dev_indep": eval_preds("dev", t, drows, decode(drows, msb_dev_lp, "indep")),
            "dev_selfswap": eval_preds("dev", t, drows, decode_selfswap(drows, msb_dev_lp, msb_dev_slp)),
        }
        msb_sub_cfg = {
            "strategy": "meta_stack",
            "families": sel_names,
            "scaler_mean": sc_bal.mean_.tolist(),
            "scaler_scale": sc_bal.scale_.tolist(),
            "coef": clf_bal.coef_.tolist(),
            "intercept": clf_bal.intercept_.tolist(),
        }
        deploy_candidates["v4_oof_meta_sym_bal"][t] = dict(msb_sub_cfg)
        oof_cache["v4_oof_meta_sym_bal"][t] = (msb_oof_lp, msb_oof_slp)
        dev_cache["v4_oof_meta_sym_bal"][t] = (msb_dev_lp, msb_dev_slp)

        # 4. v4_oof_two_stage_sym
        y_rev = (y_oof != NEG).astype(np.int64)
        y_all_rev = np.concatenate([y_rev, y_rev], axis=0)
        best_c1, best_nll1 = 0.05, 1e9
        for c_val in C_GRID:
            tmp_p1 = np.zeros(len(y_oof), dtype=np.float64)
            for f in range(5):
                tr = folds_arr != f
                va = folds_arr == f
                X_tr = np.concatenate([X_oof[tr], X_oof_sw[tr]], axis=0)
                y_tr = np.concatenate([y_rev[tr], y_rev[tr]], axis=0)
                w_tr = np.concatenate([sw_orig[tr], sw_swap[tr]], axis=0)
                sc1 = StandardScaler().fit(X_tr)
                clf1 = LogisticRegression(C=c_val, max_iter=1000)
                clf1.fit(sc1.transform(X_tr), y_tr, sample_weight=w_tr)
                tmp_p1[va] = sigmoid_np(clf1.decision_function(sc1.transform(X_oof[va])))
            tmp_p1 = np.clip(tmp_p1, 1e-7, 1.0 - 1e-7)
            bll = float(-np.mean(y_rev * np.log(tmp_p1) + (1 - y_rev) * np.log(1.0 - tmp_p1)))
            if bll < best_nll1:
                best_nll1, best_c1 = bll, c_val

        rev_mask_all = y_oof != NEG
        best_c2, best_nll2 = 0.05, 1e9
        for c_val in C_GRID:
            tmp_lp2 = np.zeros((len(y_oof), 3), dtype=np.float64)
            for f in range(5):
                tr_rev = (folds_arr != f) & rev_mask_all
                va_rev = (folds_arr == f) & rev_mask_all
                X_tr2 = np.concatenate([X_oof[tr_rev], X_oof_sw[tr_rev]], axis=0)
                y_tr2 = np.concatenate([y_oof[tr_rev], y_oof_sw[tr_rev]], axis=0)
                sc2 = StandardScaler().fit(X_tr2)
                clf2 = LogisticRegression(C=c_val, max_iter=1000)
                clf2.fit(sc2.transform(X_tr2), y_tr2)
                tmp_lp2[va_rev] = log_softmax_np(clf2.decision_function(sc2.transform(X_oof[va_rev])))
            rev_idxs = np.where(rev_mask_all)[0]
            nll2 = float(-np.mean(tmp_lp2[rev_idxs, y_oof[rev_idxs]]))
            if nll2 < best_nll2:
                best_nll2, best_c2 = nll2, c_val

        ts_oof_lp = np.zeros_like(u_oof_lp)
        ts_oof_slp = np.zeros_like(u_oof_slp)
        for f in range(5):
            tr = folds_arr != f
            va = folds_arr == f
            tr_rev = tr & rev_mask_all
            X_tr1 = np.concatenate([X_oof[tr], X_oof_sw[tr]], axis=0)
            y_tr1 = np.concatenate([y_rev[tr], y_rev[tr]], axis=0)
            w_tr1 = np.concatenate([sw_orig[tr], sw_swap[tr]], axis=0)
            sc1 = StandardScaler().fit(X_tr1)
            clf1 = LogisticRegression(C=best_c1, max_iter=1000)
            clf1.fit(sc1.transform(X_tr1), y_tr1, sample_weight=w_tr1)
            p1_va = sigmoid_np(clf1.decision_function(sc1.transform(X_oof[va])))
            p1_vasw = sigmoid_np(clf1.decision_function(sc1.transform(X_oof_sw[va])))

            X_tr2 = np.concatenate([X_oof[tr_rev], X_oof_sw[tr_rev]], axis=0)
            y_tr2 = np.concatenate([y_oof[tr_rev], y_oof_sw[tr_rev]], axis=0)
            sc2 = StandardScaler().fit(X_tr2)
            clf2 = LogisticRegression(C=best_c2, max_iter=1000)
            clf2.fit(sc2.transform(X_tr2), y_tr2)
            p3_va = np.exp(log_softmax_np(clf2.decision_function(sc2.transform(X_oof[va]))))
            p3_vasw = np.exp(log_softmax_np(clf2.decision_function(sc2.transform(X_oof_sw[va]))))

            ts_oof_lp[va] = combine_two_stage(p1_va, p3_va)
            ts_oof_slp[va] = combine_two_stage(p1_vasw, p3_vasw)

        sc1_full = StandardScaler().fit(X_all_sym)
        clf1_full = LogisticRegression(C=best_c1, max_iter=1000)
        clf1_full.fit(sc1_full.transform(X_all_sym), y_all_rev, sample_weight=w_all_sym)
        X_all_rev2 = np.concatenate([X_oof[rev_mask_all], X_oof_sw[rev_mask_all]], axis=0)
        y_all_rev2 = np.concatenate([y_oof[rev_mask_all], y_oof_sw[rev_mask_all]], axis=0)
        sc2_full = StandardScaler().fit(X_all_rev2)
        clf2_full = LogisticRegression(C=best_c2, max_iter=1000)
        clf2_full.fit(sc2_full.transform(X_all_rev2), y_all_rev2)
        p1_dev = sigmoid_np(clf1_full.decision_function(sc1_full.transform(X_dev)))
        p1_dev_sw = sigmoid_np(clf1_full.decision_function(sc1_full.transform(X_dev_sw)))
        p3_dev = np.exp(log_softmax_np(clf2_full.decision_function(sc2_full.transform(X_dev))))
        p3_dev_sw = np.exp(log_softmax_np(clf2_full.decision_function(sc2_full.transform(X_dev_sw))))
        ts_dev_lp = combine_two_stage(p1_dev, p3_dev)
        ts_dev_slp = combine_two_stage(p1_dev_sw, p3_dev_sw)
        strategies["v4_oof_two_stage_sym"]["tracks"][t] = {
            "C1": best_c1,
            "C2": best_c2,
            "families": sel_names,
            "oof_indep": eval_preds("train", t, trows, decode(trows, ts_oof_lp, "indep")),
            "oof_selfswap": eval_preds("train", t, trows, decode_selfswap(trows, ts_oof_lp, ts_oof_slp)),
            "dev_indep": eval_preds("dev", t, drows, decode(drows, ts_dev_lp, "indep")),
            "dev_selfswap": eval_preds("dev", t, drows, decode_selfswap(drows, ts_dev_lp, ts_dev_slp)),
        }
        ts_sub_cfg = {
            "strategy": "two_stage_sym",
            "families": sel_names,
            "scaler1_mean": sc1_full.mean_.tolist(),
            "scaler1_scale": sc1_full.scale_.tolist(),
            "coef1": clf1_full.coef_.tolist(),
            "intercept1": clf1_full.intercept_.tolist(),
            "scaler2_mean": sc2_full.mean_.tolist(),
            "scaler2_scale": sc2_full.scale_.tolist(),
            "coef2": clf2_full.coef_.tolist(),
            "intercept2": clf2_full.intercept_.tolist(),
        }
        deploy_candidates["v4_oof_two_stage_sym"][t] = dict(ts_sub_cfg)
        oof_cache["v4_oof_two_stage_sym"][t] = (ts_oof_lp, ts_oof_slp)
        dev_cache["v4_oof_two_stage_sym"][t] = (ts_dev_lp, ts_dev_slp)

        # 5. v4_oof_lgbm_sym (when lightgbm is available)
        sub_names = ["v4_oof_meta_sym", "v4_oof_meta_sym_bal", "v4_oof_two_stage_sym"]
        sub_cfgs = {
            "v4_oof_meta_sym": ms_sub_cfg,
            "v4_oof_meta_sym_bal": msb_sub_cfg,
            "v4_oof_two_stage_sym": ts_sub_cfg,
        }
        if lgb is not None:
            lgb_params = dict(
                objective="multiclass",
                num_class=4,
                num_leaves=7,
                max_depth=3,
                min_child_samples=40,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.7,
                reg_lambda=5.0,
                reg_alpha=1.0,
                learning_rate=0.05,
                n_estimators=200,
                random_state=42,
                verbose=-1,
                n_jobs=4,
            )
            lgb_oof_lp = np.zeros_like(u_oof_lp)
            lgb_oof_slp = np.zeros_like(u_oof_slp)
            for f in range(5):
                tr = folds_arr != f
                va = folds_arr == f
                X_tr = np.concatenate([X_oof[tr], X_oof_sw[tr]], axis=0)
                y_tr = np.concatenate([y_oof[tr], y_oof_sw[tr]], axis=0)
                w_tr = np.concatenate([sw_orig[tr], sw_swap[tr]], axis=0)
                clf_l = lgb.LGBMClassifier(**lgb_params)
                clf_l.fit(X_tr, y_tr, sample_weight=w_tr)
                lgb_oof_lp[va] = probs_to_logp(clf_l.predict_proba(X_oof[va]))
                lgb_oof_slp[va] = probs_to_logp(clf_l.predict_proba(X_oof_sw[va]))
            clf_l_full = lgb.LGBMClassifier(**lgb_params)
            clf_l_full.fit(X_all_sym, y_all_sym, sample_weight=w_all_sym)
            lgb_dev_lp = probs_to_logp(clf_l_full.predict_proba(X_dev))
            lgb_dev_slp = probs_to_logp(clf_l_full.predict_proba(X_dev_sw))
            strategies["v4_oof_lgbm_sym"]["tracks"][t] = {
                "families": sel_names,
                "oof_indep": eval_preds("train", t, trows, decode(trows, lgb_oof_lp, "indep")),
                "oof_selfswap": eval_preds("train", t, trows, decode_selfswap(trows, lgb_oof_lp, lgb_oof_slp)),
                "dev_indep": eval_preds("dev", t, drows, decode(drows, lgb_dev_lp, "indep")),
                "dev_selfswap": eval_preds("dev", t, drows, decode_selfswap(drows, lgb_dev_lp, lgb_dev_slp)),
            }
            lgb_sub_cfg = {
                "strategy": "lgbm_sym",
                "families": sel_names,
                "lgbm_model_str": clf_l_full.booster_.model_to_string(),
            }
            deploy_candidates["v4_oof_lgbm_sym"][t] = dict(lgb_sub_cfg)
            oof_cache["v4_oof_lgbm_sym"][t] = (lgb_oof_lp, lgb_oof_slp)
            dev_cache["v4_oof_lgbm_sym"][t] = (lgb_dev_lp, lgb_dev_slp)
            sub_names.append("v4_oof_lgbm_sym")
            sub_cfgs["v4_oof_lgbm_sym"] = lgb_sub_cfg

        # 6. v4_oof_meta_blend_sym (nested OOF-NLL convex blend)
        sub_oof_ps = [np.exp(oof_cache[sn][t][0]) for sn in sub_names]
        sub_oof_sps = [np.exp(oof_cache[sn][t][1]) for sn in sub_names]
        sub_dev_ps = [np.exp(dev_cache[sn][t][0]) for sn in sub_names]
        sub_dev_sps = [np.exp(dev_cache[sn][t][1]) for sn in sub_names]

        mb_oof_lp = np.zeros_like(u_oof_lp)
        mb_oof_slp = np.zeros_like(u_oof_slp)
        for f in range(5):
            tr = folds_arr != f
            va = folds_arr == f
            wf = optimize_weights_val([p[tr] for p in sub_oof_ps], y_oof[tr])
            mb_oof_lp[va] = probs_to_logp(sum(wi * p[va] for wi, p in zip(wf, sub_oof_ps)))
            mb_oof_slp[va] = probs_to_logp(sum(wi * p[va] for wi, p in zip(wf, sub_oof_sps)))
        w_mb_full = optimize_weights_val(sub_oof_ps, y_oof)
        mb_dev_lp = probs_to_logp(sum(wi * p for wi, p in zip(w_mb_full, sub_dev_ps)))
        mb_dev_slp = probs_to_logp(sum(wi * p for wi, p in zip(w_mb_full, sub_dev_sps)))
        strategies["v4_oof_meta_blend_sym"]["tracks"][t] = {
            "families": sel_names,
            "blend_weights": {sn: round(float(wi), 4) for sn, wi in zip(sub_names, w_mb_full)},
            "oof_indep": eval_preds("train", t, trows, decode(trows, mb_oof_lp, "indep")),
            "oof_selfswap": eval_preds("train", t, trows, decode_selfswap(trows, mb_oof_lp, mb_oof_slp)),
            "dev_indep": eval_preds("dev", t, drows, decode(drows, mb_dev_lp, "indep")),
            "dev_selfswap": eval_preds("dev", t, drows, decode_selfswap(drows, mb_dev_lp, mb_dev_slp)),
        }
        mb_cfg = {
            "strategy": "meta_blend_sym",
            "families": sel_names,
            "blend_weights": {sn: round(float(wi), 6) for sn, wi in zip(sub_names, w_mb_full)},
            "sub_strategies": sub_cfgs,
        }
        deploy_candidates["v4_oof_meta_blend_sym"][t] = dict(mb_cfg)
        oof_cache["v4_oof_meta_blend_sym"][t] = (mb_oof_lp, mb_oof_slp)
        dev_cache["v4_oof_meta_blend_sym"][t] = (mb_dev_lp, mb_dev_slp)

        # 7 & 8. Symmetric 2-param OOF logit bias calibration (strictly nested CV!)
        for base_sn, cal_sn in (
            ("v4_oof_meta_sym", "v4_oof_meta_sym_cal"),
            ("v4_oof_meta_blend_sym", "v4_oof_meta_blend_sym_cal"),
        ):
            b_oof_lp, b_oof_slp = oof_cache[base_sn][t]
            b_dev_lp, b_dev_slp = dev_cache[base_sn][t]
            c_oof_lp = np.zeros_like(b_oof_lp)
            c_oof_slp = np.zeros_like(b_oof_slp)
            for f in range(5):
                tr_idx = np.where(folds_arr != f)[0]
                va_idx = np.where(folds_arr == f)[0]
                tr_rows = [trows[i] for i in tr_idx]
                bias_f = fit_sym_bias_oof(b_oof_lp[tr_idx], tr_rows, y_oof[tr_idx])
                c_oof_lp[va_idx] = apply_sym_bias(b_oof_lp[va_idx], bias_f)
                c_oof_slp[va_idx] = apply_sym_bias(b_oof_slp[va_idx], bias_f)
            bias_full = fit_sym_bias_oof(b_oof_lp, trows, y_oof)
            c_dev_lp = apply_sym_bias(b_dev_lp, bias_full)
            c_dev_slp = apply_sym_bias(b_dev_slp, bias_full)
            strategies[cal_sn]["tracks"][t] = {
                "families": sel_names,
                "sym_bias": bias_full,
                "oof_indep": eval_preds("train", t, trows, decode(trows, c_oof_lp, "indep")),
                "oof_selfswap": eval_preds("train", t, trows, decode_selfswap(trows, c_oof_lp, c_oof_slp)),
                "dev_indep": eval_preds("dev", t, drows, decode(drows, c_dev_lp, "indep")),
                "dev_selfswap": eval_preds("dev", t, drows, decode_selfswap(drows, c_dev_lp, c_dev_slp)),
            }
            cal_cfg = dict(deploy_candidates[base_sn][t])
            cal_cfg["sym_bias"] = bias_full
            deploy_candidates[cal_sn][t] = cal_cfg
            oof_cache[cal_sn][t] = (c_oof_lp, c_oof_slp)
            dev_cache[cal_sn][t] = (c_dev_lp, c_dev_slp)

        for sn in cand_list:
            deploy_candidates[sn][t]["models"] = [
                {"family": fn, "run_name": rn} for fn in sel_names for rn in fdict[fn]["run_names"]
            ]

        cand_scores = {
            sn: 0.5
            * (
                strategies[sn]["tracks"][t]["oof_indep"]["weighted_f1"]
                + strategies[sn]["tracks"][t]["oof_indep"]["hard_cons"]
            )
            for sn in cand_list
        }
        pt_win = max(cand_scores, key=cand_scores.get)
        strategies["v4_pertrack_winner"]["tracks"][t] = {
            "chosen_strategy": pt_win,
            "oof_scores": {k: round(100 * v, 2) for k, v in cand_scores.items()},
            **strategies[pt_win]["tracks"][t],
        }

    # Global winner strictly on 4-track avg OOF 0.5*(F1 + HardCons) under indep
    global_oof_scores = {}
    for sn in cand_list:
        ts_avail = [t for t in TRACKS if t in strategies[sn]["tracks"]]
        if ts_avail:
            global_oof_scores[sn] = float(
                np.mean(
                    [
                        0.5
                        * (
                            strategies[sn]["tracks"][t]["oof_indep"]["weighted_f1"]
                            + strategies[sn]["tracks"][t]["oof_indep"]["hard_cons"]
                        )
                        for t in ts_avail
                    ]
                )
            )
    global_winner = max(global_oof_scores, key=global_oof_scores.get)
    strategies["v4_winner"]["chosen_strategy"] = global_winner
    strategies["v4_winner"]["global_oof_scores"] = {k: round(100 * v, 2) for k, v in global_oof_scores.items()}

    export_dir = Path(args.export_teacher_oof) if args.export_teacher_oof else None
    teacher_strategy = global_winner
    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)
        if args.teacher_strategy == "best_ss":
            ss_oof_scores = {}
            for sn in cand_list:
                ts_avail = [t for t in TRACKS if t in strategies[sn]["tracks"]]
                if ts_avail:
                    ss_oof_scores[sn] = float(
                        np.mean(
                            [
                                0.5
                                * (
                                    strategies[sn]["tracks"][t]["oof_selfswap"]["weighted_f1"]
                                    + strategies[sn]["tracks"][t]["oof_selfswap"]["hard_cons"]
                                )
                                for t in ts_avail
                            ]
                        )
                    )
            if ss_oof_scores:
                teacher_strategy = max(ss_oof_scores, key=ss_oof_scores.get)
            print(
                f"[stack_v4] teacher_strategy={teacher_strategy} "
                f"(OOF_ss_scores={ {k: round(100*v, 2) for k, v in ss_oof_scores.items()} })",
                flush=True,
            )

    for t in TRACKS:
        if t not in strategies[global_winner]["tracks"]:
            continue
        trows = load_rows("train", t, "all")
        drows = load_rows("dev", t, "all")
        strategies["v4_winner"]["tracks"][t] = {
            "chosen_strategy": global_winner,
            "global_oof_scores": {k: round(100 * v, 2) for k, v in global_oof_scores.items()},
            **strategies[global_winner]["tracks"][t],
        }
        deploy_cfg["tracks"][t] = deploy_candidates[global_winner][t]

        if export_dir is not None:
            w_oof_lp, w_oof_slp = oof_cache[teacher_strategy][t]
            lp_ss = log_softmax_np(0.5 * (w_oof_lp + w_oof_slp[:, REV_PERM_ARR]))
            write_logp(export_dir / f"teacher_oof_ss_{t}.csv", trows, lp_ss)

        if not args.no_bootstrap:
            w_dev_lp, w_dev_slp = dev_cache[global_winner][t]
            win_ind = decode(drows, w_dev_lp, "indep")
            win_ss = decode_selfswap(drows, w_dev_lp, w_dev_slp)
            b_entry = {"v4_ss_vs_v4_ind": cluster_bootstrap(t, win_ss, win_ind)}
            if t in v3_preds:
                b_entry["v4_ind_vs_v3_ind"] = cluster_bootstrap(t, win_ind, v3_preds[t]["indep"])
                b_entry["v4_ss_vs_v3_ss"] = cluster_bootstrap(t, win_ss, v3_preds[t]["selfswap"])
            if t in v2_preds:
                b_entry["v4_ind_vs_v2_ind"] = cluster_bootstrap(t, win_ind, v2_preds[t]["indep"])
                b_entry["v4_ss_vs_v2_ss"] = cluster_bootstrap(t, win_ss, v2_preds[t]["selfswap"])
            bootstrap[t] = b_entry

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

    out_summary_p = Path(args.out_summary)
    out_best_p = Path(args.out_best)
    out_summary_p.parent.mkdir(parents=True, exist_ok=True)
    out_best_p.parent.mkdir(parents=True, exist_ok=True)
    out = {
        "families": fam_summary,
        "strategies": strategies,
        "bootstrap": bootstrap,
        "feature_mode": "v4_grouped",
        "surface_mt_cache_name": mt_cache_path.name if mt_cache else None,
        "lightgbm_available": lgb is not None,
    }
    out_summary_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    out_best_p.write_text(json.dumps(deploy_cfg, indent=2) + "\n", encoding="utf-8")

    print("\n=== V4 INDIVIDUAL FAMILIES (5-fold OOF & dev) ===")
    for fn, fd in fam_summary.items():
        if "dev_avg" in fd:
            oi = fd["dev_avg"]["indep"]
            os_ = fd["dev_avg"]["selfswap"]
            print(
                f"  {fn:34s} [ALL4] DEV_ind={100*oi['weighted_f1']:.1f}/{100*oi['soft_cons']:.1f}/{100*oi['hard_cons']:.1f}  "
                f"DEV_ss={100*os_['weighted_f1']:.1f}/{100*os_['soft_cons']:.1f}/{100*os_['hard_cons']:.1f}"
            )
        else:
            for t, td in fd["tracks"].items():
                oi = td["dev_indep"]
                os_ = td["dev_selfswap"]
                print(
                    f"  {fn:34s} [{TRACK_NAMES[t]:4s}] DEV_ind={100*oi['weighted_f1']:.1f}/{100*oi['soft_cons']:.1f}/{100*oi['hard_cons']:.1f}  "
                    f"DEV_ss={100*os_['weighted_f1']:.1f}/{100*os_['soft_cons']:.1f}/{100*os_['hard_cons']:.1f}"
                )

    print(f"\n=== V4 ENSEMBLE / STACKING STRATEGIES (4-track avg; global winner={global_winner}) ===")
    for sn in cand_list + ["v4_pertrack_winner", "v4_winner"]:
        sd = strategies[sn]
        if "dev_avg" in sd:
            oi, os_ = sd["oof_avg"]["indep"], sd["oof_avg"]["selfswap"]
            di, ds = sd["dev_avg"]["indep"], sd["dev_avg"]["selfswap"]
            sel_oof = 0.5 * (oi["weighted_f1"] + oi["hard_cons"])
            print(
                f"  {sn:26s} OOF_sel={100*sel_oof:.2f} OOF_ind={100*oi['weighted_f1']:.2f}/{100*oi['hard_cons']:.2f} | "
                f"DEV_ind={100*di['weighted_f1']:.2f}/{100*di['soft_cons']:.2f}/{100*di['hard_cons']:.2f} | "
                f"DEV_ss={100*ds['weighted_f1']:.2f}/{100*ds['soft_cons']:.2f}/{100*ds['hard_cons']:.2f}"
            )

    win_sd = strategies["v4_winner"]
    if "dev_avg" in win_sd:
        di = win_sd["dev_avg"]["indep"]
        ds = win_sd["dev_avg"]["selfswap"]
        print("\n=== TARGET GAP SUMMARY (vs v3 & clean Top-3 goal) ===")
        print(
            f"  INDEP    : {100*di['weighted_f1']:.2f} / {100*di['soft_cons']:.2f} / {100*di['hard_cons']:.2f} "
            f"| vs v3 ({100*di['weighted_f1']-V3_REF_INDEP[0]:+.2f} F1, {100*di['hard_cons']-V3_REF_INDEP[2]:+.2f} Hard) "
            f"| gap to Top-3 ({TOP3_TARGET_F1:.1f}/{TOP3_TARGET_HARD:.1f}): "
            f"{100*di['weighted_f1']-TOP3_TARGET_F1:+.2f} F1, {100*di['hard_cons']-TOP3_TARGET_HARD:+.2f} Hard"
        )
        print(
            f"  SELFSWAP : {100*ds['weighted_f1']:.2f} / {100*ds['soft_cons']:.2f} / {100*ds['hard_cons']:.2f} "
            f"| vs v3 ({100*ds['weighted_f1']-V3_REF_SS[0]:+.2f} F1, {100*ds['hard_cons']-V3_REF_SS[2]:+.2f} Hard) "
            f"| gap to Top-3 ({TOP3_TARGET_F1:.1f}/{TOP3_TARGET_HARD:.1f}): "
            f"{100*ds['weighted_f1']-TOP3_TARGET_F1:+.2f} F1, {100*ds['hard_cons']-TOP3_TARGET_HARD:+.2f} Hard"
        )

    if export_dir is not None:
        print(f"[stack_v4] exported strictly-OOF teacher self-swap CSVs -> {export_dir}", flush=True)
    print(f"Saved {out_summary_p} and {out_best_p}", flush=True)


if __name__ == "__main__":
    main()
