"""Official SemEval-2027 Task 2 (DiCo-NLI) v4 inference, validation, and ZIP packaging pipeline.

Supports:
- Standard encoder checkpoints, v3 4-bit QLoRA LLMs (llm_next_token), and v4 LLMs
  (llm_next_token_v4, bf16 LoRA or 4-bit QLoRA, Qwen3 enable_thinking=False).
- Dual MT cache routing: nllb33b_clean_to_en.json (MT v2) for v4 models and
  nllb_to_en.json (1.3B) for legacy v3 models, strictly per-instance.
- All 4 stacking strategies: blend, meta_stack, two_stage_sym, and lgbm_sym.
- Official Task Website Rule 6 metadata lines in description.txt.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
import zipfile
from pathlib import Path

if os.name == "nt":
    os.environ.setdefault("HF_HOME", r"D:\SemEval\hf_cache")
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", r"D:\SemEval\hf_cache\hub")

import numpy as np
import torch

from dico.common import RESULTS, ROOT, TRACKS, decode, decode_selfswap, swap_rows
from mt_pivot import DEFAULT_CACHE_PATH as LEGACY_MT_CACHE
from mt_pivot import DEFAULT_MT_MODEL as LEGACY_MT_MODEL
from mt_pivot import load_mt_cache, save_mt_cache, translate_rows_to_en
from mt_pivot_v4 import DEFAULT_MT_V4_CACHE, DEFAULT_MT_V4_MODEL, translate_rows_to_en_v4
from predict_submission import (
    find_input_csv,
    find_template_csv,
    read_unlabeled_csv,
    validate_csv_strict,
    validate_zip_strict,
)
from stack_and_eval_v3 import build_meta_features, log_softmax_np
from stack_and_eval_v4 import combine_two_stage, sigmoid_np
from train_llm_v3 import load_saved_llm_next_token, predict_llm_logp
from train_llm_v4 import load_saved_llm_v4, predict_llm_logp_v4
from train_v2 import load_saved_model, predict_logp_v2

try:
    import lightgbm as lgb
except ImportError:
    lgb = None

sys.path.insert(0, str(ROOT / "third_party" / "dico-nli"))
from evaluation_functions.io import read_prediction_file, read_reference_file  # noqa: E402
from evaluation_functions.metrics import compute_evaluation  # noqa: E402
from evaluation_functions.validation import validate_prediction_records, validate_reference_records  # noqa: E402


def find_model_dir(run_name: str, extra_models_dir: Path | None) -> Path:
    if extra_models_dir is not None:
        cand = extra_models_dir / run_name
        if cand.exists():
            return cand
    return ROOT / "models" / run_name


def is_mt_v4_meta(meta: dict) -> bool:
    mt_model = str(meta.get("mt_model") or "")
    mt_cname = str(meta.get("mt_cache_name") or "")
    return ("3.3b" in mt_model.lower()) or ("33b" in mt_cname.lower()) or ("clean" in mt_cname.lower())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input_dir", required=True)
    p.add_argument("--system_config", required=True)
    p.add_argument("--mode", choices=["indep", "selfswap"], default="indep")
    p.add_argument("--output_zip", required=True)
    p.add_argument("--phase", choices=["dev", "final"], default="dev")
    p.add_argument("--tracks", nargs="+", default=TRACKS, choices=TRACKS)
    p.add_argument("--extra_models_dir", default=None, help="Optional extra models dir (e.g., Google Drive)")
    p.add_argument("--mt_cache_v3", default=str(LEGACY_MT_CACHE))
    p.add_argument("--mt_cache_v4", default=str(DEFAULT_MT_V4_CACHE))
    p.add_argument("--team_name", default="ITU-DiCo-NLI")
    p.add_argument("--contact_email", default="sahinert21@itu.edu.tr")
    p.add_argument("--eval_bs", type=int, default=64)
    p.add_argument("--ref_dir", default=None)
    args = p.parse_args()

    input_dir = Path(args.input_dir)
    extra_models = Path(args.extra_models_dir) if args.extra_models_dir else None
    cfg = json.loads(Path(args.system_config).read_text(encoding="utf-8"))
    out_zip = Path(args.output_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    work_dir = out_zip.parent / f"_stage_{out_zip.stem}"
    work_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    track_rows: dict[str, list[dict]] = {}
    track_expected_ids: dict[str, list[str]] = {}
    for t in args.tracks:
        in_csv = find_input_csv(input_dir, t)
        if in_csv is None:
            raise FileNotFoundError(f"No input CSV found for {t} in {input_dir}")
        track_rows[t] = read_unlabeled_csv(in_csv)
        tmpl = find_template_csv(input_dir, t)
        if tmpl is not None:
            with open(tmpl, newline="", encoding="utf-8-sig") as f:
                track_expected_ids[t] = [r["instance_id"] for r in csv.DictReader(f)]
        else:
            track_expected_ids[t] = [r["instance_id"] for r in track_rows[t]]

    needed_models: dict[str, dict] = {}
    surf_cache_name = str(cfg.get("surface_mt_cache_name") or "")
    needs_mt_v3 = bool(cfg.get("surface_use_en_pivot")) and ("33b" not in surf_cache_name.lower() and "clean" not in surf_cache_name.lower())
    needs_mt_v4 = bool(cfg.get("surface_use_en_pivot")) and ("33b" in surf_cache_name.lower() or "clean" in surf_cache_name.lower())

    for t in args.tracks:
        for e in cfg["tracks"][t]["models"]:
            rn = e["run_name"]
            mdir = find_model_dir(rn, extra_models)
            meta = json.loads((mdir / "dico_meta.json").read_text(encoding="utf-8"))
            if meta.get("en_pivot"):
                if is_mt_v4_meta(meta):
                    needs_mt_v4 = True
                else:
                    needs_mt_v3 = True
            needed_models.setdefault(rn, {"tracks": [], "meta": meta, "mdir": mdir, "family": e["family"]})["tracks"].append(t)

    track_rows_en_v3: dict[str, list[dict]] = {}
    track_rows_en_v4: dict[str, list[dict]] = {}
    used_mt_models: set[str] = set()

    if needs_mt_v3:
        c3_path = Path(args.mt_cache_v3)
        c3 = load_mt_cache(c3_path)
        for t in args.tracks:
            piv, c3 = translate_rows_to_en(track_rows[t], cache=c3, mt_model_name=LEGACY_MT_MODEL, device=device)
            track_rows_en_v3[t] = piv
        save_mt_cache(c3, c3_path)
        used_mt_models.add(LEGACY_MT_MODEL)

    if needs_mt_v4:
        c4_path = Path(args.mt_cache_v4)
        c4 = load_mt_cache(c4_path)
        for t in args.tracks:
            piv, c4 = translate_rows_to_en_v4(track_rows[t], cache=c4, mt_model_name=DEFAULT_MT_V4_MODEL, device=device)
            track_rows_en_v4[t] = piv
        save_mt_cache(c4, c4_path)
        used_mt_models.add(DEFAULT_MT_V4_MODEL)

    model_logps: dict[tuple[str, str], np.ndarray] = {}
    model_slogps: dict[tuple[str, str], np.ndarray] = {}
    used_base_models: set[str] = set()

    for rn, info in sorted(needed_models.items()):
        mdir = info["mdir"]
        meta = info["meta"]
        mode = meta.get("mode", "encoder")
        used_base_models.add(meta["base_model"])
        print(
            f"[submit_v4] loading {rn} (mode={mode}, en_pivot={meta.get('en_pivot', False)}, mt_v4={is_mt_v4_meta(meta)}) "
            f"for {info['tracks']} ...",
            flush=True,
        )
        if mode == "llm_next_token_v4":
            model, tok, meta = load_saved_llm_v4(mdir, device)
            bs_run = min(args.eval_bs, 32)
        elif mode == "llm_next_token":
            model, tok, meta = load_saved_llm_next_token(mdir, device)
            bs_run = min(args.eval_bs, 16)
        else:
            model, tok, meta = load_saved_model(mdir, device)
            bs_run = args.eval_bs

        for t in info["tracks"]:
            if meta.get("en_pivot"):
                rows_in = track_rows_en_v4[t] if is_mt_v4_meta(meta) else track_rows_en_v3[t]
            else:
                rows_in = track_rows[t]

            if mode == "llm_next_token_v4":
                dthink = bool(meta.get("disable_thinking", True))
                lp = predict_llm_logp_v4(model, tok, rows_in, list(meta["letter_ids"]), int(meta["max_len"]), device, bs=bs_run, disable_thinking=dthink)
                if args.mode == "selfswap":
                    slp = predict_llm_logp_v4(model, tok, swap_rows(rows_in), list(meta["letter_ids"]), int(meta["max_len"]), device, bs=bs_run, disable_thinking=dthink)
            elif mode == "llm_next_token":
                lp = predict_llm_logp(model, tok, rows_in, list(meta["letter_ids"]), int(meta["max_len"]), device, bs=bs_run)
                if args.mode == "selfswap":
                    slp = predict_llm_logp(model, tok, swap_rows(rows_in), list(meta["letter_ids"]), int(meta["max_len"]), device, bs=bs_run)
            else:
                lp = predict_logp_v2(model, tok, rows_in, int(meta["max_len"]), device, bool(meta["is_causal"]), bool(meta["lang_prefix"]), str(meta["precision"]), bs=bs_run)
                if args.mode == "selfswap":
                    slp = predict_logp_v2(model, tok, swap_rows(rows_in), int(meta["max_len"]), device, bool(meta["is_causal"]), bool(meta["lang_prefix"]), str(meta["precision"]), bs=bs_run)

            model_logps[(rn, t)] = lp
            if args.mode == "selfswap":
                model_slogps[(rn, t)] = slp

        del model, tok
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    written: set[str] = set()
    for t in args.tracks:
        tcfg = cfg["tracks"][t]
        fams = tcfg["families"]
        fam_lps: list[np.ndarray] = []
        fam_slps: list[np.ndarray] = []
        for fn in fams:
            rns = [e["run_name"] for e in tcfg["models"] if e["family"] == fn]
            p_arr = np.mean([np.exp(model_logps[(rn, t)]) for rn in rns], axis=0)
            fam_lps.append(np.log(np.clip(p_arr, 1e-12, 1.0)))
            if args.mode == "selfswap":
                sp_arr = np.mean([np.exp(model_slogps[(rn, t)]) for rn in rns], axis=0)
                fam_slps.append(np.log(np.clip(sp_arr, 1e-12, 1.0)))

        strat = tcfg["strategy"]
        if strat == "blend":
            ws = np.array([float(tcfg["family_weights"][fn]) for fn in fams], dtype=np.float64)
            ws /= ws.sum()
            lp_f = np.log(np.clip(sum(wi * np.exp(lp) for wi, lp in zip(ws, fam_lps)), 1e-12, 1.0))
            if args.mode == "selfswap":
                slp_f = np.log(np.clip(sum(wi * np.exp(slp) for wi, slp in zip(ws, fam_slps)), 1e-12, 1.0))
        else:
            if cfg.get("surface_use_en_pivot"):
                srows_feat = track_rows_en_v4[t] if needs_mt_v4 and ("33b" in surf_cache_name.lower() or "clean" in surf_cache_name.lower()) else track_rows_en_v3[t]
            else:
                srows_feat = track_rows[t]
            X_raw = build_meta_features(fam_lps, srows_feat)
            Xsw_raw = build_meta_features(fam_slps, swap_rows(srows_feat)) if args.mode == "selfswap" else None

            if strat == "meta_stack":
                mean = np.array(tcfg["scaler_mean"], dtype=np.float64)
                scale = np.array(tcfg["scaler_scale"], dtype=np.float64)
                coef = np.array(tcfg["coef"], dtype=np.float64)
                inter = np.array(tcfg["intercept"], dtype=np.float64)
                lp_f = log_softmax_np(((X_raw - mean) / scale) @ coef.T + inter)
                if args.mode == "selfswap":
                    slp_f = log_softmax_np(((Xsw_raw - mean) / scale) @ coef.T + inter)
            elif strat == "two_stage_sym":
                m1 = np.array(tcfg["scaler1_mean"], dtype=np.float64)
                s1 = np.array(tcfg["scaler1_scale"], dtype=np.float64)
                c1 = np.array(tcfg["coef1"], dtype=np.float64)
                i1 = np.array(tcfg["intercept1"], dtype=np.float64)
                m2 = np.array(tcfg["scaler2_mean"], dtype=np.float64)
                s2 = np.array(tcfg["scaler2_scale"], dtype=np.float64)
                c2 = np.array(tcfg["coef2"], dtype=np.float64)
                i2 = np.array(tcfg["intercept2"], dtype=np.float64)
                p_rev = sigmoid_np((((X_raw - m1) / s1) @ c1.T + i1).reshape(-1))
                p3 = np.exp(log_softmax_np(((X_raw - m2) / s2) @ c2.T + i2))
                lp_f = combine_two_stage(p_rev, p3)
                if args.mode == "selfswap":
                    p_rev_sw = sigmoid_np((((Xsw_raw - m1) / s1) @ c1.T + i1).reshape(-1))
                    p3_sw = np.exp(log_softmax_np(((Xsw_raw - m2) / s2) @ c2.T + i2))
                    slp_f = combine_two_stage(p_rev_sw, p3_sw)
            elif strat == "lgbm_sym":
                if lgb is None:
                    raise ImportError("lightgbm is required to run lgbm_sym inference.")
                booster = lgb.Booster(model_str=tcfg["lgbm_model_str"])
                lp_f = np.log(np.clip(booster.predict(X_raw), 1e-12, 1.0))
                if args.mode == "selfswap":
                    slp_f = np.log(np.clip(booster.predict(Xsw_raw), 1e-12, 1.0))
            else:
                raise ValueError(f"Unknown stacking strategy: {strat}")

        rows = track_rows[t]
        preds = decode_selfswap(rows, lp_f, slp_f) if args.mode == "selfswap" else decode(rows, lp_f, "indep")
        fname = f"{t}_predictions.csv"
        fpath = work_dir / fname
        with open(fpath, "w", newline="\n", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["instance_id", "label"])
            for iid in track_expected_ids[t]:
                w.writerow([iid, preds[iid]])
        validate_csv_strict(fpath, track_expected_ids[t])
        written.add(fname)
        print(f"[submit_v4] validated {fname} ({len(preds)} rows, strategy={strat})", flush=True)

        if args.ref_dir:
            ref_p = Path(args.ref_dir) / f"dico_nli_dev_{t}_reference.csv"
            if ref_p.exists():
                gold = validate_reference_records(read_reference_file(ref_p))
                pmap = validate_prediction_records(read_prediction_file(fpath), gold)
                rep = compute_evaluation(gold, pmap).to_dict()
                print(
                    f"[submit_v4] OFFICIAL SCORE {t} ({args.mode}): "
                    f"F1={100*rep['weighted_f1']:.2f} Soft={100*rep['soft_cons']:.2f} Hard={100*rep['hard_cons']:.2f}",
                    flush=True,
                )

    if args.phase == "final":
        has_llm = any(any(k in bm.lower() for k in ("qwen", "llama", "latxa", "mistral", "gemma")) for bm in used_base_models)
        has_enc = any(not any(k in bm.lower() for k in ("qwen", "llama", "latxa", "mistral", "gemma")) for bm in used_base_models)
        arch_parts = []
        if has_enc:
            arch_parts.append("encoder-only")
        if has_llm:
            arch_parts.append("decoder-only")
        if used_mt_models:
            arch_parts.append("encoder-decoder")
        arch_family = " + ".join(arch_parts) if arch_parts else "encoder-only"
        strats_used = sorted({cfg["tracks"][t]["strategy"] for t in args.tracks})
        all_models = sorted(used_base_models | used_mt_models)
        indep_txt = (
            "Yes: each instance is predicted strictly independently from its own two phrases and languages only (no ids, row order, or cross-row lookup)."
            if args.mode == "indep"
            else "Each instance is scored using only its own two phrases (a,b) and (b,a) independently; no ids, row order, or cross-row lookup is used."
        )
        desc = (
            f"Team: {args.team_name}\n"
            f"Contact: {args.contact_email}\n"
            f"Access regime: open-weight (hybrid/ensemble)\n"
            f"Architecture family: {arch_family}\n"
            f"External data use: public data (NLI/MT pretraining inside public Hugging Face checkpoints only; no PhrasIS)\n"
            f"System type: Fine-tuned 5-fold multilingual v4 ensemble ({', '.join(strats_used)})\n"
            f"Decoding mode: {args.mode}\n"
            f"Models: {', '.join(all_models)}\n"
            f"External data: Only NLI/MT pretraining inside public Hugging Face checkpoints (no PhrasIS).\n"
            f"Instance independence: {indep_txt}\n"
        )
        (work_dir / "description.txt").write_text(desc, encoding="utf-8")
        written.add("description.txt")

    if out_zip.exists():
        out_zip.unlink()
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fn in sorted(written):
            zf.write(work_dir / fn, arcname=fn)
    validate_zip_strict(out_zip, written)
    print(f"[submit_v4] PASS! Created verified ZIP: {out_zip} ({sorted(written)})", flush=True)


if __name__ == "__main__":
    main()
