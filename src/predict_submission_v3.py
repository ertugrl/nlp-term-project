"""Official SemEval-2027 Task 2 (DiCo-NLI) v3 inference, validation, and ZIP packaging pipeline.

Supports:
- Standard encoder checkpoints AND 4-bit QLoRA next-token {A, B, C, D} LLM adapters.
- Strictly per-instance NLLB English translation pivot for en_pivot=True models.
- Both simplex probability blend AND OOF equivariant meta-stacker.
- Full CodaBench pre-flight validation + flat ZIP + accurate description.txt.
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

from dico.common import LABELS, ROOT, TRACKS, decode, decode_selfswap, swap_rows
from mt_pivot import DEFAULT_CACHE_PATH, DEFAULT_MT_MODEL, load_mt_cache, save_mt_cache, translate_rows_to_en
from predict_submission import find_input_csv, find_template_csv, read_unlabeled_csv, validate_csv_strict, validate_zip_strict
from stack_and_eval_v3 import build_meta_features, log_softmax_np
from train_llm_v3 import load_saved_llm_next_token, predict_llm_logp
from train_v2 import load_saved_model, predict_logp_v2

sys.path.insert(0, str(ROOT / "third_party" / "dico-nli"))
from evaluation_functions.io import read_prediction_file, read_reference_file  # noqa: E402
from evaluation_functions.metrics import compute_evaluation  # noqa: E402
from evaluation_functions.validation import validate_prediction_records, validate_reference_records  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input_dir", required=True)
    p.add_argument("--system_config", required=True)
    p.add_argument("--mode", choices=["indep", "selfswap"], default="indep")
    p.add_argument("--output_zip", required=True)
    p.add_argument("--phase", choices=["dev", "final"], default="dev")
    p.add_argument("--tracks", nargs="+", default=TRACKS, choices=TRACKS)
    p.add_argument("--mt_cache", default=str(DEFAULT_CACHE_PATH))
    p.add_argument("--team_name", default="ITU-DiCo-NLI")
    p.add_argument("--contact_email", default="sahinert21@itu.edu.tr")
    p.add_argument("--eval_bs", type=int, default=64)
    p.add_argument("--ref_dir", default=None)
    args = p.parse_args()

    input_dir = Path(args.input_dir)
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

    # Check if any model or meta-stacker needs EN-pivot MT translation
    needed_models: dict[str, dict] = {}
    needs_mt = bool(cfg.get("surface_use_en_pivot", False))
    mt_model_name = DEFAULT_MT_MODEL
    for t in args.tracks:
        for e in cfg["tracks"][t]["models"]:
            rn = e["run_name"]
            mdir = ROOT / "models" / rn
            meta = json.loads((mdir / "dico_meta.json").read_text(encoding="utf-8"))
            if meta.get("en_pivot"):
                needs_mt = True
                if meta.get("mt_model"):
                    mt_model_name = meta["mt_model"]
            needed_models.setdefault(rn, {"tracks": [], "meta": meta, "family": e["family"]})["tracks"].append(t)

    track_rows_en: dict[str, list[dict]] = {}
    used_mt = False
    if needs_mt:
        cache = load_mt_cache(Path(args.mt_cache))
        for t in args.tracks:
            piv, cache = translate_rows_to_en(track_rows[t], cache=cache, mt_model_name=mt_model_name, device=device)
            track_rows_en[t] = piv
        save_mt_cache(cache, Path(args.mt_cache))
        used_mt = True

    # Run inference one unique model at a time across all tracks that use it
    model_logps: dict[tuple[str, str], np.ndarray] = {}
    model_slogps: dict[tuple[str, str], np.ndarray] = {}
    used_base_models: set[str] = set()

    for rn, info in sorted(needed_models.items()):
        mdir = ROOT / "models" / rn
        meta = info["meta"]
        used_base_models.add(meta["base_model"])
        is_llm_nt = meta.get("mode") == "llm_next_token"
        print(f"[submit_v3] loading {rn} (llm={is_llm_nt}, en_pivot={meta.get('en_pivot', False)}) for {info['tracks']} ...", flush=True)
        if is_llm_nt:
            model, tok, meta = load_saved_llm_next_token(mdir, device)
            bs_run = min(args.eval_bs, 16)
        else:
            model, tok, meta = load_saved_model(mdir, device)
            bs_run = args.eval_bs

        for t in info["tracks"]:
            rows_in = track_rows_en[t] if meta.get("en_pivot") else track_rows[t]
            if is_llm_nt:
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
            p = np.mean([np.exp(model_logps[(rn, t)]) for rn in rns], axis=0)
            fam_lps.append(np.log(np.clip(p, 1e-12, 1.0)))
            if args.mode == "selfswap":
                sp = np.mean([np.exp(model_slogps[(rn, t)]) for rn in rns], axis=0)
                fam_slps.append(np.log(np.clip(sp, 1e-12, 1.0)))

        if tcfg["strategy"] == "blend":
            ws = np.array([float(tcfg["family_weights"][fn]) for fn in fams], dtype=np.float64)
            ws /= ws.sum()
            lp_f = np.log(np.clip(sum(wi * np.exp(lp) for wi, lp in zip(ws, fam_lps)), 1e-12, 1.0))
            if args.mode == "selfswap":
                slp_f = np.log(np.clip(sum(wi * np.exp(slp) for wi, slp in zip(ws, fam_slps)), 1e-12, 1.0))
        else:
            srows_feat = track_rows_en[t] if cfg.get("surface_use_en_pivot") else track_rows[t]
            mean = np.array(tcfg["scaler_mean"], dtype=np.float64)
            scale = np.array(tcfg["scaler_scale"], dtype=np.float64)
            coef = np.array(tcfg["coef"], dtype=np.float64)
            inter = np.array(tcfg["intercept"], dtype=np.float64)
            X = (build_meta_features(fam_lps, srows_feat) - mean) / scale
            lp_f = log_softmax_np(X @ coef.T + inter)
            if args.mode == "selfswap":
                Xsw = (build_meta_features(fam_slps, swap_rows(srows_feat)) - mean) / scale
                slp_f = log_softmax_np(Xsw @ coef.T + inter)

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
        print(f"[submit_v3] validated {fname} ({len(preds)} rows)", flush=True)

        if args.ref_dir:
            ref_p = Path(args.ref_dir) / f"dico_nli_dev_{t}_reference.csv"
            if ref_p.exists():
                gold = validate_reference_records(read_reference_file(ref_p))
                pmap = validate_prediction_records(read_prediction_file(fpath), gold)
                rep = compute_evaluation(gold, pmap).to_dict()
                print(
                    f"[submit_v3] OFFICIAL SCORE {t} ({args.mode}): "
                    f"F1={100*rep['weighted_f1']:.2f} Soft={100*rep['soft_cons']:.2f} Hard={100*rep['hard_cons']:.2f}",
                    flush=True,
                )

    if args.phase == "final":
        has_llm = any(any(k in bm.lower() for k in ("qwen", "llama", "latxa", "mistral", "gemma")) for bm in used_base_models)
        has_enc = any(not any(k in bm.lower() for k in ("qwen", "llama", "latxa", "mistral", "gemma")) for bm in used_base_models)
        has_meta = any(cfg["tracks"][t]["strategy"] == "meta_stack" for t in args.tracks)
        arch_parts = []
        if has_enc:
            arch_parts.append("encoder-only")
        if has_llm:
            arch_parts.append("decoder-only")
        if used_mt:
            arch_parts.append("encoder-decoder")
        arch_family = " + ".join(arch_parts) if arch_parts else "encoder-only"
        parts = ["encoders/cross-encoder"]
        if has_llm:
            parts.append("QLoRA LLM")
        if has_meta:
            parts.append("meta-stacking")
        sys_type = f"Fine-tuned 5-fold multilingual ensemble ({' + '.join(parts)})"
        all_models = sorted(used_base_models | ({mt_model_name} if used_mt else set()))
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
            f"System type: {sys_type}\n"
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
    print(f"[submit_v3] PASS! Created verified ZIP: {out_zip} ({sorted(written)})", flush=True)


if __name__ == "__main__":
    main()
