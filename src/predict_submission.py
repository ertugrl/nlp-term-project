"""Official SemEval-2027 Task 2 (DiCo-NLI) inference, validation, and ZIP packaging pipeline.

Strictly Rule 1 compliant in 'indep' mode (and per-instance symmetric in 'selfswap' mode):
reads ONLY each row's (text1_lang, text2_lang, text1, text2) independently without pair_id,
row order, or cross-row matching. Validates every generated file against the official
evaluation_functions rules and CodaBench ZIP format rules.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

from dico.common import LABELS, ROOT, TRACKS, decode, decode_selfswap, swap_rows
from train_v2 import load_saved_model, predict_logp_v2

sys.path.insert(0, str(ROOT / "third_party" / "dico-nli"))
from evaluation_functions.io import read_prediction_file  # noqa: E402
from evaluation_functions.validation import validate_prediction_records, validate_reference_records  # noqa: E402
from evaluation_functions.io import read_reference_file  # noqa: E402
from evaluation_functions.metrics import compute_evaluation  # noqa: E402


def read_unlabeled_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    required = {"instance_id", "text1_lang", "text2_lang", "text1", "text2"}
    missing = required - set(rows[0].keys() if rows else [])
    if missing:
        raise ValueError(f"{path}: missing required columns {sorted(missing)}")
    return rows


def find_input_csv(input_dir: Path, track: str) -> Path | None:
    candidates = sorted(input_dir.glob(f"*{track}*.csv"))
    for pat in ("test", "participant", "input"):
        for c in candidates:
            if pat in c.name.lower() and "template" not in c.name.lower() and "reference" not in c.name.lower():
                return c
    for c in candidates:
        if "template" not in c.name.lower() and "reference" not in c.name.lower():
            return c
    return None


def find_template_csv(input_dir: Path, track: str) -> Path | None:
    for c in sorted(input_dir.glob(f"*{track}*template*.csv")):
        return c
    return None


def apply_calibration(logp: np.ndarray, cal: dict | None) -> np.ndarray:
    if not cal:
        return logp
    temp = float(cal.get("temperature", 1.0))
    neg_bias = float(cal.get("neg_bias", 0.0))
    z = logp / max(temp, 1e-6)
    if abs(neg_bias) > 1e-12:
        z = z.copy()
        z[:, 3] += neg_bias
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def validate_csv_strict(csv_path: Path, expected_ids: list[str]) -> None:
    raw = csv_path.read_bytes()
    if b"\x00" in raw:
        raise ValueError(f"{csv_path}: contains NUL bytes!")
    recs = read_prediction_file(csv_path, allow_extra_fields=False)
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    if lines[0].strip() != "instance_id,label":
        raise ValueError(f"{csv_path}: bad header {lines[0]!r}")
    seen = [r.instance_id for r in recs]
    if len(seen) != len(set(seen)):
        raise ValueError(f"{csv_path}: duplicate instance_ids!")
    if set(seen) != set(expected_ids):
        miss = sorted(set(expected_ids) - set(seen))[:5]
        extra = sorted(set(seen) - set(expected_ids))[:5]
        raise ValueError(f"{csv_path}: id mismatch! missing={miss} extra={extra}")
    for r in recs:
        if r.label not in LABELS:
            raise ValueError(f"{csv_path}: invalid label {r.label!r}")


def validate_zip_strict(zip_path: Path, expected_files: set[str]) -> None:
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        if any("/" in n or "\\" in n for n in names):
            raise ValueError(f"{zip_path}: contains folders: {names}")
        if set(names) != expected_files:
            raise ValueError(f"{zip_path}: file set mismatch: got {set(names)} expected {expected_files}")
        if len(names) != len(set(names)):
            raise ValueError(f"{zip_path}: duplicate archive members!")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input_dir", required=True)
    p.add_argument("--ensemble_config", required=True)
    p.add_argument("--mode", choices=["indep", "selfswap"], default="indep")
    p.add_argument("--output_zip", required=True)
    p.add_argument("--phase", choices=["dev", "final"], default="dev")
    p.add_argument("--tracks", nargs="+", default=TRACKS, choices=TRACKS)
    p.add_argument("--team_name", default="ITU-DiCo-NLI")
    p.add_argument("--contact_email", default="sahinert21@itu.edu.tr")
    p.add_argument("--eval_bs", type=int, default=64)
    p.add_argument("--ref_dir", default=None, help="Optional reference CSV dir to print official scores after validating ZIP")
    args = p.parse_args()

    input_dir = Path(args.input_dir)
    cfg = json.loads(Path(args.ensemble_config).read_text(encoding="utf-8"))
    out_zip = Path(args.output_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    work_dir = out_zip.parent / f"_stage_{out_zip.stem}"
    work_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Gather all rows per track
    track_rows: dict[str, list[dict]] = {}
    track_expected_ids: dict[str, list[str]] = {}
    for t in args.tracks:
        in_csv = find_input_csv(input_dir, t)
        if in_csv is None:
            raise FileNotFoundError(f"No input CSV found for {t} in {input_dir}")
        rows = read_unlabeled_csv(in_csv)
        track_rows[t] = rows
        tmpl = find_template_csv(input_dir, t)
        if tmpl is not None:
            with open(tmpl, newline="", encoding="utf-8-sig") as f:
                track_expected_ids[t] = [r["instance_id"] for r in csv.DictReader(f)]
        else:
            track_expected_ids[t] = [r["instance_id"] for r in rows]

    # Run inference one unique model at a time across all tracks that use it (minimizes disk loads & VRAM)
    needed_models: dict[str, list[str]] = {}
    for t in args.tracks:
        for m in cfg["tracks"][t]["models"]:
            needed_models.setdefault(m["run_name"], []).append(t)

    model_probs: dict[tuple[str, str], np.ndarray] = {}
    model_sprobs: dict[tuple[str, str], np.ndarray] = {}
    for run_name, t_list in sorted(needed_models.items()):
        model_dir = ROOT / "models" / run_name
        if not model_dir.exists():
            raise FileNotFoundError(f"Saved model missing: {model_dir}")
        print(f"[submit] loading {run_name} for tracks {t_list} ...", flush=True)
        model, tok, meta = load_saved_model(model_dir, device)
        for t in t_list:
            rows = track_rows[t]
            lp = predict_logp_v2(
                model,
                tok,
                rows,
                int(meta["max_len"]),
                device,
                bool(meta["is_causal"]),
                bool(meta["lang_prefix"]),
                str(meta["precision"]),
                bs=args.eval_bs,
            )
            model_probs[(run_name, t)] = np.exp(lp)
            if args.mode == "selfswap":
                slp = predict_logp_v2(
                    model,
                    tok,
                    swap_rows(rows),
                    int(meta["max_len"]),
                    device,
                    bool(meta["is_causal"]),
                    bool(meta["lang_prefix"]),
                    str(meta["precision"]),
                    bs=args.eval_bs,
                )
                model_sprobs[(run_name, t)] = np.exp(slp)
        del model, tok
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    written_files: set[str] = set()
    used_models_desc: set[str] = set()
    for t in args.tracks:
        tcfg = cfg["tracks"][t]
        entries = tcfg["models"]
        weights = np.array([float(e["weight"]) for e in entries], dtype=np.float64)
        weights = weights / weights.sum()
        prob = sum(w * model_probs[(e["run_name"], t)] for w, e in zip(weights, entries))
        logp = np.log(np.clip(prob, 1e-12, 1.0))
        cal = tcfg.get(f"calibration_{args.mode}")
        logp = apply_calibration(logp, cal)
        used_models_desc.update(e["base_model"] for e in entries)

        rows = track_rows[t]
        if args.mode == "selfswap":
            sprob = sum(w * model_sprobs[(e["run_name"], t)] for w, e in zip(weights, entries))
            slogp = np.log(np.clip(sprob, 1e-12, 1.0))
            slogp = apply_calibration(slogp, cal)
            preds = decode_selfswap(rows, logp, slogp)
        else:
            preds = decode(rows, logp, "indep")

        fname = f"{t}_predictions.csv"
        fpath = work_dir / fname
        with open(fpath, "w", newline="\n", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["instance_id", "label"])
            for iid in track_expected_ids[t]:
                w.writerow([iid, preds[iid]])

        validate_csv_strict(fpath, track_expected_ids[t])
        written_files.add(fname)
        print(f"[submit] validated {fname} ({len(preds)} rows)", flush=True)

        if args.ref_dir:
            ref_path = Path(args.ref_dir) / f"dico_nli_dev_{t}_reference.csv"
            if ref_path.exists():
                gold_by_id = validate_reference_records(read_reference_file(ref_path))
                pred_map = validate_prediction_records(read_prediction_file(fpath), gold_by_id)
                rep = compute_evaluation(gold_by_id, pred_map).to_dict()
                print(
                    f"[submit] OFFICIAL SCORE {t} ({args.mode}): "
                    f"F1={100*rep['weighted_f1']:.2f} Soft={100*rep['soft_cons']:.2f} Hard={100*rep['hard_cons']:.2f}",
                    flush=True,
                )

    if args.phase == "final":
        desc_path = work_dir / "description.txt"
        indep_txt = (
            "Yes: each instance is predicted strictly independently from its own two phrases and languages only "
            "(no ids, row order, or cross-row lookup)."
            if args.mode == "indep"
            else "Each instance is scored using only its own two phrases (a,b) and (b,a) inside the model; "
            "no ids, row order, or cross-row lookup is used."
        )
        sys_type = (
            "Fine-tuned multilingual ensemble (encoder/cross-encoder + LoRA LLM)"
            if any(any(k in bm.lower() for k in ("qwen", "llama", "mistral", "gemma")) for bm in used_models_desc)
            else "Fine-tuned multilingual encoder/cross-encoder ensemble"
        )
        desc = (
            f"Team: {args.team_name}\n"
            f"Contact: {args.contact_email}\n"
            f"System type: {sys_type}\n"
            f"Decoding mode: {args.mode}\n"
            f"Models: {', '.join(sorted(used_models_desc))}\n"
            f"External data: Only NLI pretraining inside public Hugging Face checkpoints (no PhrasIS).\n"
            f"Instance independence: {indep_txt}\n"
        )
        desc_path.write_text(desc, encoding="utf-8")
        written_files.add("description.txt")

    if out_zip.exists():
        out_zip.unlink()
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in sorted(written_files):
            zf.write(work_dir / fname, arcname=fname)

    validate_zip_strict(out_zip, written_files)
    print(f"[submit] PASS! Created verified ZIP: {out_zip} ({sorted(written_files)})", flush=True)


if __name__ == "__main__":
    main()
