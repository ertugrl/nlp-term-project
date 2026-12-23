"""Per-track multi-architecture ensembling, val-only calibration, cluster bootstrap significance,
and full qualitative error analysis (EN/ES/EU/Mixed) for DiCo-NLI.

Strict discipline:
- Ensemble weights and temperature/NEG-bias calibration are optimized ONLY on the shared
  'stratified' validation slice (train hold-out), NEVER on dev!
- Reports both 'indep' (100% Rule 1 compliant) and 'selfswap' (per-instance symmetric, Issue #3 pending),
  plus 'joint' (legacy file-level decoding) for direct comparison with the interim report.
- Saves results/v2_summary.json and results/v2_best_ensemble.json.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from dico.common import (
    L2I,
    LABELS,
    NEG,
    REV_PERM,
    RESULTS,
    ROOT,
    TRACK_NAMES,
    TRACKS,
    decode,
    decode_selfswap,
    groups_of,
    load_rows,
    load_rows_split,
    read_logp,
    reference_path,
    reverse_label,
    score,
    swap_rows,
)
from analysis import decompose, neg_detection, lang_combo_scores

METRICS = ["weighted_f1", "soft_cons", "hard_cons"]
RUNS_DIR = RESULTS / "runs"


def read_swap_logp(path: Path, rows: list[dict]) -> np.ndarray:
    return read_logp(path, rows)


def list_family_runs(prefix: str, track: str | None = None) -> list[Path]:
    out = []
    for d in sorted(RUNS_DIR.iterdir()):
        if not d.is_dir() or not (d / "train_log.json").exists():
            continue
        if track is None:
            if d.name.startswith(prefix + "_s"):
                out.append(d)
        else:
            if d.name.startswith(f"{prefix}_{track}_s"):
                out.append(d)
    return out


def family_avg_probs(run_dirs: list[Path], split: str, track: str) -> tuple[np.ndarray, np.ndarray] | None:
    if not run_dirs:
        return None
    rows = load_rows_split("train", track, "val", "stratified") if split == "val" else load_rows("dev", track, "all")
    probs, sprobs = [], []
    for d in run_dirs:
        fp = d / f"logp_{split}_{track}.csv"
        sfp = d / f"swaplogp_{split}_{track}.csv"
        if not fp.exists() or not sfp.exists():
            return None
        probs.append(np.exp(read_logp(fp, rows)))
        sprobs.append(np.exp(read_swap_logp(sfp, rows)))
    return np.mean(probs, axis=0), np.mean(sprobs, axis=0)


def probs_to_logp(p: np.ndarray) -> np.ndarray:
    return np.log(np.clip(p, 1e-12, 1.0))


def apply_cal(logp: np.ndarray, temp: float, neg_bias: float) -> np.ndarray:
    z = logp / max(temp, 1e-6)
    if abs(neg_bias) > 1e-12:
        z = z.copy()
        z[:, NEG] += neg_bias
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def metric_bundle(split_name: str, track: str, rows: list[dict], lp: np.ndarray, slp: np.ndarray) -> dict:
    out = {}
    for mode, preds in [
        ("indep", decode(rows, lp, "indep")),
        ("selfswap", decode_selfswap(rows, lp, slp)),
        ("joint", decode(rows, lp, "joint")),
    ]:
        s = score(split_name, track, preds)
        out[mode] = {
            **{k: float(s[k]) for k in METRICS},
            **{k: float(v) for k, v in decompose(rows, preds).items()},
            **{k: float(v) for k, v in neg_detection(rows, preds).items()},
        }
        if split_name == "dev" and track == "track4":
            out[mode]["lang_combos"] = lang_combo_scores(rows, preds)
    return out


def val_nll(prob: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(prob[np.arange(len(y)), y], 1e-12, 1.0))))


def optimize_weights_val(val_probs: list[np.ndarray], val_y: np.ndarray) -> np.ndarray:
    k = len(val_probs)
    if k == 1:
        return np.array([1.0])
    # Minimize val NLL over the probability simplex (smooth, strictly convex, avoids overfitting discrete val F1!)
    def obj(w):
        p = sum(wi * pi for wi, pi in zip(w, val_probs))
        # Mild entropy/L2 shrinkage toward uniform to avoid collapsing to 1 model on small val
        reg = 0.02 * float(np.sum((w - 1.0 / k) ** 2))
        return val_nll(p, val_y) + reg

    w0 = np.full(k, 1.0 / k)
    res = minimize(
        obj,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / w.sum()


def fit_calibration_val(rows: list[dict], lp: np.ndarray, slp: np.ndarray, y: np.ndarray, mode: str, track: str) -> dict:
    # Step 1: Temperature scaling by NLL on stratified val
    def nll_t(t_arr):
        t = float(t_arr[0])
        z = apply_cal(lp, t, 0.0)
        return float(-np.mean(z[np.arange(len(y)), y]))

    t_res = minimize(nll_t, [1.0], bounds=[(0.4, 3.0)], method="L-BFGS-B")
    temp = float(t_res.x[0])

    # Step 2: Check NEG bias ONLY on stratified val (0.5*F1 + 0.5*HardCons), keep 0.0 unless clear gain >= +0.5 pt
    def eval_bias(b: float) -> float:
        cal_lp = apply_cal(lp, temp, b)
        cal_slp = apply_cal(slp, temp, b)
        preds = decode_selfswap(rows, cal_lp, cal_slp) if mode == "selfswap" else decode(rows, cal_lp, "indep")
        s = score("train", track, preds)
        return 0.5 * (s["weighted_f1"] + s["hard_cons"])

    base_score = eval_bias(0.0)
    best_b, best_s = 0.0, base_score
    for b in np.linspace(-0.6, 0.6, 25):
        sc = eval_bias(float(b))
        if sc > best_s + 1e-6:
            best_s, best_b = sc, float(b)
    if best_s - base_score < 0.005:
        best_b = 0.0
    return {"temperature": round(temp, 4), "neg_bias": round(best_b, 4), "val_gain": round(best_s - base_score, 4)}


def cluster_bootstrap(track: str, preds_a: dict[str, str], preds_b: dict[str, str], n_boot: int = 5000, seed: int = 42) -> dict:
    """Paired cluster bootstrap over source pair_ids on dev (preds_a - preds_b)."""
    rows = load_rows("dev", track, "all")
    by_pair: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_pair[r["pair_id"]].append(r)
    pids = sorted(by_pair.keys())
    rng = np.random.default_rng(seed)

    # Precompute per-pair confusion stats for fast exact weighted F1 and HardCons
    # For HardCons: reversible pairs only
    gold_by_id = {r["instance_id"]: L2I[r["label"]] for r in rows}
    pa_arr = np.array([L2I[preds_a[r["instance_id"]]] for r in rows])
    pb_arr = np.array([L2I[preds_b[r["instance_id"]]] for r in rows])
    pair_idx_rows = defaultdict(list)
    for i, r in enumerate(rows):
        pair_idx_rows[r["pair_id"]].append(i)

    # Precompute per-pair TP/FP/FN per class and hard_cons hit
    n_p = len(pids)
    tp_a = np.zeros((n_p, 4)); fp_a = np.zeros((n_p, 4)); fn_a = np.zeros((n_p, 4)); sup = np.zeros((n_p, 4))
    tp_b = np.zeros((n_p, 4)); fp_b = np.zeros((n_p, 4)); fn_b = np.zeros((n_p, 4))
    is_rev = np.zeros(n_p); hc_a = np.zeros(n_p); hc_b = np.zeros(n_p)

    for k, pid in enumerate(pids):
        idxs = pair_idx_rows[pid]
        rev_groups = groups_of([rows[i] for i in idxs])
        n_rev = 0
        ha = hb = 0
        for g in rev_groups:
            if len(g) == 2:
                i0, i1 = idxs[g[0]], idxs[g[1]]
                n_rev += 1
                if pa_arr[i0] == gold_by_id[rows[i0]["instance_id"]] and pa_arr[i1] == gold_by_id[rows[i1]["instance_id"]]:
                    ha += 1
                if pb_arr[i0] == gold_by_id[rows[i0]["instance_id"]] and pb_arr[i1] == gold_by_id[rows[i1]["instance_id"]]:
                    hb += 1
        is_rev[k] = n_rev
        hc_a[k] = ha
        hc_b[k] = hb
        for i in idxs:
            gi = gold_by_id[rows[i]["instance_id"]]
            sup[k, gi] += 1
            if pa_arr[i] == gi:
                tp_a[k, gi] += 1
            else:
                fp_a[k, pa_arr[i]] += 1
                fn_a[k, gi] += 1
            if pb_arr[i] == gi:
                tp_b[k, gi] += 1
            else:
                fp_b[k, pb_arr[i]] += 1
                fn_b[k, gi] += 1

    def calc_wf1(tp, fp, fn, s):
        denom = 2 * tp + fp + fn
        f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 0.0)
        tot = s.sum(axis=-1, keepdims=True)
        return (f1 * s).sum(axis=-1) / np.maximum(tot.squeeze(-1), 1e-12)

    d_f1 = np.empty(n_boot)
    d_hc = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n_p, size=n_p)
        s = sup[idx].sum(axis=0)
        f1_a = calc_wf1(tp_a[idx].sum(0), fp_a[idx].sum(0), fn_a[idx].sum(0), s)
        f1_b = calc_wf1(tp_b[idx].sum(0), fp_b[idx].sum(0), fn_b[idx].sum(0), s)
        rev_sum = max(is_rev[idx].sum(), 1.0)
        d_f1[b] = f1_a - f1_b
        d_hc[b] = (hc_a[idx].sum() - hc_b[idx].sum()) / rev_sum

    p_f1 = float(2 * min(np.mean(d_f1 <= 0), np.mean(d_f1 >= 0)))
    p_hc = float(2 * min(np.mean(d_hc <= 0), np.mean(d_hc >= 0)))
    obs_f1 = float(score("dev", track, preds_a)["weighted_f1"] - score("dev", track, preds_b)["weighted_f1"])
    obs_hc = float(score("dev", track, preds_a)["hard_cons"] - score("dev", track, preds_b)["hard_cons"])
    return {"diff_f1": round(100 * obs_f1, 2), "p_f1": round(p_f1, 4), "diff_hc": round(100 * obs_hc, 2), "p_hc": round(p_hc, 4)}


def extract_qualitative_errors(track: str, rows: list[dict], preds_ind: dict[str, str], preds_ss: dict[str, str], limit_per_cat: int = 3) -> dict:
    cats = {"fixed_by_selfswap": [], "rev_to_neg": [], "neg_to_rev": [], "eq_vs_ent": [], "fwd_vs_bwd": []}
    for g in groups_of(rows):
        if len(g) == 1:
            r = rows[g[0]]
            ps = preds_ss[r["instance_id"]]
            if r["label"] == "NEGATIVE_OTHER" and ps != "NEGATIVE_OTHER" and len(cats["neg_to_rev"]) < limit_per_cat:
                cats["neg_to_rev"].append({"a": r["text1"], "b": r["text2"], "langs": f"{r['text1_lang']}-{r['text2_lang']}", "gold": "NEG", "pred": ps})
        elif len(g) == 2:
            r0, r1 = rows[g[0]], rows[g[1]]
            i0, i1 = r0["instance_id"], r1["instance_id"]
            ok_ind = (preds_ind[i0] == r0["label"] and preds_ind[i1] == r1["label"])
            ok_ss = (preds_ss[i0] == r0["label"] and preds_ss[i1] == r1["label"])
            item = {
                "a": r0["text1"],
                "b": r0["text2"],
                "langs": f"{r0['text1_lang']}-{r0['text2_lang']}",
                "gold": f"{r0['label']}/{r1['label']}",
                "indep": f"{preds_ind[i0]}/{preds_ind[i1]}",
                "selfswap": f"{preds_ss[i0]}/{preds_ss[i1]}",
            }
            if not ok_ind and ok_ss and len(cats["fixed_by_selfswap"]) < limit_per_cat:
                cats["fixed_by_selfswap"].append(item)
            elif not ok_ss:
                if "NEGATIVE_OTHER" in (preds_ss[i0], preds_ss[i1]) and len(cats["rev_to_neg"]) < limit_per_cat:
                    cats["rev_to_neg"].append(item)
                elif ({r0["label"], preds_ss[i0]} == {"FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT"}) and len(cats["fwd_vs_bwd"]) < limit_per_cat:
                    cats["fwd_vs_bwd"].append(item)
                elif ("EQUIVALENCE" in (r0["label"], preds_ss[i0])) and len(cats["eq_vs_ent"]) < limit_per_cat:
                    cats["eq_vs_ent"].append(item)
    return cats


def consistent_wrong_breakdown(track: str, rows: list[dict], preds: dict[str, str]) -> dict:
    eq_ent = fwd_bwd = 0
    for g in groups_of(rows):
        if len(g) != 2:
            continue
        a, b = rows[g[0]], rows[g[1]]
        pa, pb = preds[a["instance_id"]], preds[b["instance_id"]]
        if pa == a["label"] and pb == b["label"]:
            continue
        if "NEGATIVE_OTHER" in (pa, pb) or pb != reverse_label(pa):
            continue
        if {a["label"], pa} == {"FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT"}:
            fwd_bwd += 1
        else:
            eq_ent += 1
    tot = max(eq_ent + fwd_bwd, 1)
    return {"eq_ent": eq_ent, "fwd_bwd": fwd_bwd, "eq_ent_pct": round(100 * eq_ent / tot, 1), "fwd_bwd_pct": round(100 * fwd_bwd / tot, 1)}


def main() -> None:
    # 1. Legacy baseline ensembles (from original 54 runs) for exact paired bootstrap comparison
    legacy_nli = {}
    for t in TRACKS:
        rows = load_rows("dev", t, "all")
        dirs = [RUNS_DIR / f"mdeberta-xnli_{t}_s{s}" for s in (1, 2, 3)]
        p = np.mean([np.exp(read_logp(d / f"logp_dev_{t}.csv", rows)) for d in dirs], axis=0)
        lp = probs_to_logp(p)
        legacy_nli[t] = {"indep": decode(rows, lp, "indep"), "joint": decode(rows, lp, "joint")}

    # 2. Gather Stage A ablation families (md5 split: lambda 0.1, 0.3 vs legacy 1.0)
    lambda_ablation = {}
    for name, prefix in [
        ("lambda_0.0", "mdeberta"),
        ("lambda_0.1", "v2-mdeberta-cons01"),
        ("lambda_0.3", "v2-mdeberta-cons03"),
        ("lambda_1.0", "mdeberta-cons"),
    ]:
        per_t = {}
        for t in TRACKS:
            dirs = list_family_runs(prefix, t)
            if not dirs:
                continue
            rows = load_rows("dev", t, "all")
            has_ss = all((d / f"swaplogp_dev_{t}.csv").exists() for d in dirs)
            m_scores = {"indep": [], "joint": [], "selfswap": []}
            for d in dirs:
                lp = read_logp(d / f"logp_dev_{t}.csv", rows)
                m_scores["indep"].append(score("dev", t, decode(rows, lp, "indep")))
                m_scores["joint"].append(score("dev", t, decode(rows, lp, "joint")))
                if has_ss:
                    slp = read_swap_logp(d / f"swaplogp_dev_{t}.csv", rows)
                    m_scores["selfswap"].append(score("dev", t, decode_selfswap(rows, lp, slp)))
            per_t[t] = {
                mode: {k: float(np.mean([s[k] for s in lst])) for k in METRICS}
                for mode, lst in m_scores.items()
                if lst
            }
        if len(per_t) == 4:
            lambda_ablation[name] = {
                "per_track": per_t,
                "avg": {
                    mode: {k: float(np.mean([per_t[t][mode][k] for t in TRACKS])) for k in METRICS}
                    for mode in ("indep", "joint", "selfswap")
                    if all(mode in per_t[t] for t in TRACKS)
                },
            }

    # 3. Zero-shot LLM check
    zeroshot = {}
    zs_dir = RUNS_DIR / "qwen25-3b-zeroshot_s1"
    if (zs_dir / "scores_v2.json").exists():
        zs = json.loads((zs_dir / "scores_v2.json").read_text(encoding="utf-8"))["dev"]
        zeroshot = {
            "per_track": zs,
            "avg": {
                mode: {k: float(np.mean([zs[t][mode][k] for t in TRACKS])) for k in METRICS}
                for mode in ("indep", "selfswap", "joint")
            },
        }

    # 4. Individual v2 stratified model families (all share exact stratified val split!)
    family_specs = [
        ("mdeberta-xnli-pooled", "v2-mdeberta-xnli-pooled", None),
        ("mdeberta-xnli-pooled-enh", "v2-mdeberta-xnli-pooled-enh", None),
        ("mdeberta-xnli-enh", "v2-mdeberta-xnli-enh", "per_track"),
        ("deberta-large-nli", "v2-deberta-large-nli", "track1"),
        ("beto-es-xnli", "v2-beto-es-xnli", "track2"),
        ("roberta-eus-large", "v2-roberta-eus-large", "track3"),
        ("bge-m3-pooled", "v2-bge-m3-pooled", None),
        ("xlmr-large-xnli-pooled", "v2-xlmr-large-xnli-pooled", None),
        ("qwen-pooled", "v2-qwen-pooled", None),
    ]

    families: dict = {}
    for fam_name, prefix, scope in family_specs:
        fam_entry = {"tracks": {}, "run_dirs": {}}
        for t in TRACKS:
            if scope == "track1" and t != "track1":
                continue
            if scope == "track2" and t != "track2":
                continue
            if scope == "track3" and t != "track3":
                continue
            dirs = list_family_runs(prefix, t if scope in ("per_track", "track1", "track2", "track3") else None)
            if not dirs:
                continue
            vp = family_avg_probs(dirs, "val", t)
            dp = family_avg_probs(dirs, "dev", t)
            if vp is None or dp is None:
                continue
            vrows = load_rows_split("train", t, "val", "stratified")
            drows = load_rows("dev", t, "all")
            # Seed-mean (single-model average) and family-ensemble scores
            seed_ind, seed_ss = [], []
            for d in dirs:
                lp_d = read_logp(d / f"logp_dev_{t}.csv", drows)
                slp_d = read_swap_logp(d / f"swaplogp_dev_{t}.csv", drows)
                seed_ind.append(score("dev", t, decode(drows, lp_d, "indep")))
                seed_ss.append(score("dev", t, decode_selfswap(drows, lp_d, slp_d)))
            fam_entry["run_dirs"][t] = [d.name for d in dirs]
            fam_entry["tracks"][t] = {
                "n_seeds": len(dirs),
                "val": metric_bundle("train", t, vrows, probs_to_logp(vp[0]), probs_to_logp(vp[1])),
                "dev": metric_bundle("dev", t, drows, probs_to_logp(dp[0]), probs_to_logp(dp[1])),
                "dev_seed_mean": {
                    "indep": {k: float(np.mean([s[k] for s in seed_ind])) for k in METRICS},
                    "selfswap": {k: float(np.mean([s[k] for s in seed_ss])) for k in METRICS},
                },
            }
        if fam_entry["tracks"]:
            if len(fam_entry["tracks"]) == 4:
                fam_entry["dev_avg"] = {
                    mode: {k: float(np.mean([fam_entry["tracks"][t]["dev"][mode][k] for t in TRACKS])) for k in METRICS}
                    for mode in ("indep", "selfswap", "joint")
                }
            families[fam_name] = fam_entry

    # 5. Per-track Multi-Architecture Ensembles (uniform, NLL-val-weighted, and val-calibrated)
    # Candidate pool for each track = all available stratified v2 families covering that track
    # (excluding un-enhanced pooled if enhanced pooled is present — we compare both cleanly!)
    ens_candidates = [
        "deberta-large-nli",
        "beto-es-xnli",
        "roberta-eus-large",
        "bge-m3-pooled",
        "xlmr-large-xnli-pooled",
        "mdeberta-xnli-pooled",
        "mdeberta-xnli-pooled-enh",
        "mdeberta-xnli-enh",
        "qwen-pooled",
    ]

    # Also build Stage-A-only ensemble (mdeberta-xnli-pooled-enh + mdeberta-xnli-enh) for clean ablation!
    stage_a_ens_res: dict = {"tracks": {}}
    if "mdeberta-xnli-pooled-enh" in families and "mdeberta-xnli-enh" in families:
        for t in TRACKS:
            drows = load_rows("dev", t, "all")
            ps, sps = [], []
            for fn in ("mdeberta-xnli-pooled-enh", "mdeberta-xnli-enh"):
                dirs = [RUNS_DIR / n for n in families[fn]["run_dirs"][t]]
                dp = family_avg_probs(dirs, "dev", t)
                ps.append(dp[0]); sps.append(dp[1])
            p, sp = np.mean(ps, axis=0), np.mean(sps, axis=0)
            stage_a_ens_res["tracks"][t] = metric_bundle("dev", t, drows, probs_to_logp(p), probs_to_logp(sp))
        stage_a_ens_res["dev_avg"] = {
            mode: {k: float(np.mean([stage_a_ens_res["tracks"][t][mode][k] for t in TRACKS])) for k in METRICS}
            for mode in ("indep", "selfswap", "joint")
        }

    ens_results = {
        "uniform": {"tracks": {}},
        "encoder_uniform": {"tracks": {}},
        "val_weighted": {"tracks": {}},
        "val_weighted_cal": {"tracks": {}},
    }
    best_cfg: dict = {"tracks": {}}
    bootstrap_vs_legacy: dict = {}
    qual_errors: dict = {}
    cw_breakdown: dict = {}

    for t in TRACKS:
        avail = [fn for fn in ens_candidates if fn in families and t in families[fn]["run_dirs"]]
        if not avail:
            continue
        vrows = load_rows_split("train", t, "val", "stratified")
        drows = load_rows("dev", t, "all")
        vy = np.array([L2I[r["label"]] for r in vrows])

        v_probs, v_sprobs, d_probs, d_sprobs = [], [], [], []
        v_f1s = []
        run_entries = []
        for fn in avail:
            dirs = [RUNS_DIR / n for n in families[fn]["run_dirs"][t]]
            vp = family_avg_probs(dirs, "val", t)
            dp = family_avg_probs(dirs, "dev", t)
            assert vp is not None and dp is not None
            v_probs.append(vp[0]); v_sprobs.append(vp[1])
            d_probs.append(dp[0]); d_sprobs.append(dp[1])
            v_f1s.append(float(families[fn]["tracks"][t]["val"]["indep"]["weighted_f1"]))
            run_entries.append((fn, dirs))

        # 1. Uniform average across ALL available v2 families (incl. Qwen LoRA)
        w_uni = np.full(len(avail), 1.0 / len(avail))
        du_p, du_sp = sum(wi * pi for wi, pi in zip(w_uni, d_probs)), sum(wi * pi for wi, pi in zip(w_uni, d_sprobs))
        ens_results["uniform"]["tracks"][t] = metric_bundle("dev", t, drows, probs_to_logp(du_p), probs_to_logp(du_sp))

        # 2. Strictly val-filtered uniform encoder ensemble (drop any family > 10 F1 pts below best val family)
        best_vf1 = max(v_f1s)
        enc_idx = [i for i, vf in enumerate(v_f1s) if (best_vf1 - vf) <= 0.10]
        enc_names = [avail[i] for i in enc_idx]
        w_enc = np.full(len(enc_idx), 1.0 / len(enc_idx))
        de_p = sum(wi * d_probs[i] for wi, i in zip(w_enc, enc_idx))
        de_sp = sum(wi * d_sprobs[i] for wi, i in zip(w_enc, enc_idx))
        ve_p = sum(wi * v_probs[i] for wi, i in zip(w_enc, enc_idx))
        ve_sp = sum(wi * v_sprobs[i] for wi, i in zip(w_enc, enc_idx))
        enc_lp = probs_to_logp(de_p)
        enc_slp = probs_to_logp(de_sp)
        ens_results["encoder_uniform"]["tracks"][t] = {
            "families": enc_names,
            "val_indep_f1": float(score("train", t, decode(vrows, probs_to_logp(ve_p), "indep"))["weighted_f1"]),
            "val_indep_hard": float(score("train", t, decode(vrows, probs_to_logp(ve_p), "indep"))["hard_cons"]),
            **metric_bundle("dev", t, drows, enc_lp, enc_slp),
        }

        # 3. Val-only NLL-weighted average (same val-filtered families to avoid noisy weak models)
        w_opt = optimize_weights_val([v_probs[i] for i in enc_idx], vy)
        vu_p = sum(wi * v_probs[i] for wi, i in zip(w_opt, enc_idx))
        vu_sp = sum(wi * v_sprobs[i] for wi, i in zip(w_opt, enc_idx))
        dw_p = sum(wi * d_probs[i] for wi, i in zip(w_opt, enc_idx))
        dw_sp = sum(wi * d_sprobs[i] for wi, i in zip(w_opt, enc_idx))
        ens_results["val_weighted"]["tracks"][t] = {
            "weights": {enc_names[j]: round(float(w_opt[j]), 4) for j in range(len(enc_idx))},
            **metric_bundle("dev", t, drows, probs_to_logp(dw_p), probs_to_logp(dw_sp)),
        }

        # 4. Val-only calibration (temperature + NEG bias kept for ablation only — note F1/HardCons tradeoff!)
        cal_ind = fit_calibration_val(vrows, probs_to_logp(vu_p), probs_to_logp(vu_sp), vy, "indep", t)
        cal_ss = fit_calibration_val(vrows, probs_to_logp(vu_p), probs_to_logp(vu_sp), vy, "selfswap", t)
        lp_ind_cal = apply_cal(probs_to_logp(dw_p), cal_ind["temperature"], cal_ind["neg_bias"])
        lp_ss_cal = apply_cal(probs_to_logp(dw_p), cal_ss["temperature"], cal_ss["neg_bias"])
        slp_ss_cal = apply_cal(probs_to_logp(dw_sp), cal_ss["temperature"], cal_ss["neg_bias"])

        preds_ind_cal = decode(drows, lp_ind_cal, "indep")
        preds_ss_cal = decode_selfswap(drows, lp_ss_cal, slp_ss_cal)
        ens_results["val_weighted_cal"]["tracks"][t] = {
            "weights": {enc_names[j]: round(float(w_opt[j]), 4) for j in range(len(enc_idx))},
            "calibration_indep": cal_ind,
            "calibration_selfswap": cal_ss,
            "indep": {**{k: float(score("dev", t, preds_ind_cal)[k]) for k in METRICS}, **decompose(drows, preds_ind_cal), **neg_detection(drows, preds_ind_cal)},
            "selfswap": {**{k: float(score("dev", t, preds_ss_cal)[k]) for k in METRICS}, **decompose(drows, preds_ss_cal), **neg_detection(drows, preds_ss_cal)},
        }

        # Deployable & primary reported system: encoder_uniform (zero NEG-bias distortion, zero val-weight overfitting!)
        preds_ind_final = decode(drows, enc_lp, "indep")
        preds_ss_final = decode_selfswap(drows, enc_lp, enc_slp)
        bootstrap_vs_legacy[t] = {
            "new_indep_vs_legacy_indep": cluster_bootstrap(t, preds_ind_final, legacy_nli[t]["indep"]),
            "new_indep_vs_legacy_joint": cluster_bootstrap(t, preds_ind_final, legacy_nli[t]["joint"]),
            "new_selfswap_vs_new_indep": cluster_bootstrap(t, preds_ss_final, preds_ind_final),
            "new_selfswap_vs_legacy_joint": cluster_bootstrap(t, preds_ss_final, legacy_nli[t]["joint"]),
        }
        qual_errors[t] = extract_qualitative_errors(t, drows, preds_ind_final, preds_ss_final, limit_per_cat=3)
        cw_breakdown[t] = {
            "indep": consistent_wrong_breakdown(t, drows, preds_ind_final),
            "selfswap": consistent_wrong_breakdown(t, drows, preds_ss_final),
        }

        # Build deployable ensemble config (only models that actually have saved weights on disk!)
        model_list = []
        for idx_i, wi in zip(enc_idx, w_enc):
            fn, dirs = run_entries[idx_i]
            saved_dirs = [d for d in dirs if (ROOT / "models" / d.name / "dico_meta.json").exists()]
            if not saved_dirs:
                continue
            per_seed_w = float(wi) / len(saved_dirs)
            for d in saved_dirs:
                cfg_j = json.loads((d / "config.json").read_text(encoding="utf-8"))
                model_list.append(
                    {
                        "family": fn,
                        "run_name": d.name,
                        "base_model": cfg_j["model"],
                        "weight": round(per_seed_w, 6),
                    }
                )
        # Renormalize in case any model lacked weights
        wsum = sum(x["weight"] for x in model_list)
        if wsum > 0:
            for x in model_list:
                x["weight"] = round(x["weight"] / wsum, 6)
        best_cfg["tracks"][t] = {
            "strategy": "encoder_uniform",
            "models": model_list,
            "calibration_indep": None,
            "calibration_selfswap": None,
        }

    for ename in ("uniform", "encoder_uniform", "val_weighted", "val_weighted_cal"):
        if len(ens_results[ename]["tracks"]) == 4:
            modes = ("indep", "selfswap") if ename == "val_weighted_cal" else ("indep", "selfswap", "joint")
            ens_results[ename]["dev_avg"] = {
                mode: {k: float(np.mean([ens_results[ename]["tracks"][t][mode][k] for t in TRACKS])) for k in METRICS}
                for mode in modes
            }

    # Legacy average summary for reference
    legacy_summary = {}
    for t in TRACKS:
        rows = load_rows("dev", t, "all")
        legacy_summary[t] = {
            mode: {k: float(score("dev", t, legacy_nli[t][mode])[k]) for k in METRICS}
            for mode in ("indep", "joint")
        }
    legacy_avg = {
        mode: {k: float(np.mean([legacy_summary[t][mode][k] for t in TRACKS])) for k in METRICS}
        for mode in ("indep", "joint")
    }

    summary = {
        "legacy_nli_ens": {"tracks": legacy_summary, "dev_avg": legacy_avg},
        "lambda_ablation": lambda_ablation,
        "zeroshot_llm": zeroshot,
        "families": {k: {kk: vv for kk, vv in v.items() if kk != "run_dirs"} for k, v in families.items()},
        "stage_a_mdeberta_ens": stage_a_ens_res,
        "ensembles": ens_results,
        "bootstrap_vs_legacy": bootstrap_vs_legacy,
        "consistent_wrong_breakdown": cw_breakdown,
        "qualitative_errors": qual_errors,
    }
    (RESULTS / "v2_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (RESULTS / "v2_best_ensemble.json").write_text(json.dumps(best_cfg, indent=2) + "\n", encoding="utf-8")

    # Pretty console report
    print("\n=== LEGACY INTERIM BEST (mDeBERTa-NLI 3-seed ens) ===")
    for mode in ("indep", "joint"):
        a = legacy_avg[mode]
        print(f"  {mode:9s}: F1={100*a['weighted_f1']:.1f}  Soft={100*a['soft_cons']:.1f}  Hard={100*a['hard_cons']:.1f}")

    if lambda_ablation:
        print("\n=== LAMBDA ABLATION (mDeBERTa, md5 split, dev avg) ===")
        for name, d in lambda_ablation.items():
            for mode, a in d["avg"].items():
                print(f"  {name:11s} {mode:9s}: F1={100*a['weighted_f1']:.1f}  Soft={100*a['soft_cons']:.1f}  Hard={100*a['hard_cons']:.1f}")

    if zeroshot:
        print("\n=== ZERO-SHOT LLM (Qwen2.5-3B-Instruct, dev avg) ===")
        for mode, a in zeroshot["avg"].items():
            print(f"  {mode:9s}: F1={100*a['weighted_f1']:.1f}  Soft={100*a['soft_cons']:.1f}  Hard={100*a['hard_cons']:.1f}")

    print("\n=== V2 MODEL FAMILIES (stratified split, dev) ===")
    for fn, fdata in families.items():
        if "dev_avg" in fdata:
            ind, ss = fdata["dev_avg"]["indep"], fdata["dev_avg"]["selfswap"]
            print(f"  {fn:26s} [ALL4] indep={100*ind['weighted_f1']:.1f}/{100*ind['soft_cons']:.1f}/{100*ind['hard_cons']:.1f}  ss={100*ss['weighted_f1']:.1f}/{100*ss['soft_cons']:.1f}/{100*ss['hard_cons']:.1f}")
        for t, td in fdata["tracks"].items():
            ind, ss = td["dev"]["indep"], td["dev"]["selfswap"]
            if "dev_avg" not in fdata:
                print(f"  {fn:26s} [{TRACK_NAMES[t]:4s}] indep={100*ind['weighted_f1']:.1f}/{100*ind['soft_cons']:.1f}/{100*ind['hard_cons']:.1f}  ss={100*ss['weighted_f1']:.1f}/{100*ss['soft_cons']:.1f}/{100*ss['hard_cons']:.1f}")

    print("\n=== MULTI-ARCHITECTURE ENSEMBLES (dev avg) ===")
    if "dev_avg" in stage_a_ens_res:
        ind, ss = stage_a_ens_res["dev_avg"]["indep"], stage_a_ens_res["dev_avg"]["selfswap"]
        print(f"  {'stage_a_mdeberta_ens':20s} indep={100*ind['weighted_f1']:.1f}/{100*ind['soft_cons']:.1f}/{100*ind['hard_cons']:.1f}  ss={100*ss['weighted_f1']:.1f}/{100*ss['soft_cons']:.1f}/{100*ss['hard_cons']:.1f}")
    for ename in ("uniform", "encoder_uniform", "val_weighted", "val_weighted_cal"):
        if "dev_avg" in ens_results[ename]:
            ind, ss = ens_results[ename]["dev_avg"]["indep"], ens_results[ename]["dev_avg"]["selfswap"]
            print(f"  {ename:20s} indep={100*ind['weighted_f1']:.1f}/{100*ind['soft_cons']:.1f}/{100*ind['hard_cons']:.1f}  ss={100*ss['weighted_f1']:.1f}/{100*ss['soft_cons']:.1f}/{100*ss['hard_cons']:.1f}")

    print("\nSaved results/v2_summary.json and results/v2_best_ensemble.json")


if __name__ == "__main__":
    main()
