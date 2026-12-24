"""Fail-safe High-ROI finish runner for DiCo-NLI v4 on low Colab compute units.

Skips low-ROI heavy stages (qwen3-14b-native, 32B models) and saves a complete
`v4_results_bundle.zip` snapshot on Google Drive BEFORE every longer stage so zero
completed progress can ever be stranded if compute units run out:

  F1: Finish remaining folds of v4-qwen3-14b-enpivot-mtv3 (--skip_existing)
  F2: Snapshot #1 — stack_and_eval_v4.py + export train-OOF teacher + bundle ZIP
  F3: v4-distill-deberta-large-mtv3 (~10 min on A100, Rule-1-safe self-swap -> indep)
  F4: Snapshot #2 — FULL 5,000-resample paired bootstrap + bundle ZIP
  F5: v4-distill-latxa-8b-all (~1.4h on A100, bf16 LoRA; optional via --skip_latxa_distill)
  F6: Snapshot #3 — Final FULL stack + paired bootstrap + bundle ZIP
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from dico.common import RESULTS
from run_v4_autopilot import (
    build_bundle_zip,
    run_five_fold_family,
    run_stack_milestone,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--drive_root", default="/content/drive/MyDrive/SemEval_DiCoNLI_v4")
    p.add_argument("--target_f1", type=float, default=87.5)
    p.add_argument("--target_hard", type=float, default=91.5)
    p.add_argument("--min_free_gb", type=float, default=55.0)
    p.add_argument("--skip_latxa_distill", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    drive_root = Path(args.drive_root)
    if not args.dry_run:
        for d in ("runs", "models", "mt_cache", "teacher_oof", "logs"):
            (drive_root / d).mkdir(parents=True, exist_ok=True)

    mt_v2_local = RESULTS / "mt_cache" / "nllb33b_clean_to_en.json"
    mt_v2_drive = drive_root / "mt_cache" / "nllb33b_clean_to_en.json"
    mt_v3_local = RESULTS / "mt_cache" / "llm_clean_to_en.json"
    mt_v3_drive = drive_root / "mt_cache" / "llm_clean_to_en.json"

    if not args.dry_run:
        if mt_v2_drive.exists() and not mt_v2_local.exists():
            mt_v2_local.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(mt_v2_drive, mt_v2_local)
        if mt_v3_drive.exists() and not mt_v3_local.exists():
            mt_v3_local.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(mt_v3_drive, mt_v3_local)

    best_mt = mt_v3_local if (args.dry_run or mt_v3_local.exists()) else mt_v2_local
    best_mt_tag = "mtv3-llm" if best_mt == mt_v3_local else "facebook/nllb-200-3.3B"

    vram_gb = 40.0
    if not args.dry_run:
        try:
            import torch
            if torch.cuda.is_available():
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                print(f"[high_roi] GPU={torch.cuda.get_device_name(0)} VRAM={vram_gb:.1f} GB", flush=True)
        except Exception as e:
            print(f"[high_roi] warn checking GPU: {e}", flush=True)

    q8 = "bf16" if vram_gb >= 36.0 else "4bit"
    q14 = "bf16" if vram_gb >= 72.0 else "4bit"
    mbs8 = 16 if vram_gb >= 72.0 else 8
    mbs14 = 8 if vram_gb >= 36.0 else 4
    ebs_14 = 32 if vram_gb >= 36.0 else 16
    ebs_8 = 64 if vram_gb >= 36.0 else 32

    print(
        f"[high_roi] START F1 -> F6 | drive={drive_root} | mt={best_mt.name} | "
        f"skip_latxa={args.skip_latxa_distill} | dry_run={args.dry_run}",
        flush=True,
    )

    # ---------------- F1: Finish remaining folds of v4-qwen3-14b-enpivot-mtv3 ----------------
    print("\n========== F1: Finish v4-qwen3-14b-enpivot-mtv3 ==========", flush=True)
    run_five_fold_family(
        "v4-qwen3-14b-enpivot-mtv3",
        "src/train_llm_v4.py",
        "Qwen/Qwen3-14B",
        [
            "--train_tracks", "track1", "track2", "track3",
            "--eval_tracks", "track1", "track2", "track3", "track4",
            "--epochs", "2", "--lr", "1.0e-4", "--bs", "32",
            "--micro_bs", str(mbs14), "--eval_bs", str(ebs_14),
            "--max_len", "256", "--lora_r", "32", "--lora_alpha", "64", "--quant", q14,
            "--en_pivot", "--mt_cache", str(best_mt), "--mt_model", best_mt_tag,
        ],
        drive_root, args.min_free_gb, args.dry_run,
    )

    # ---------------- F2: Snapshot #1 + Teacher OOF Export + Bundle ZIP ----------------
    print("\n========== F2: Snapshot #1 + Teacher OOF Export ==========", flush=True)
    run_stack_milestone(
        "f2_qwen3_snapshot1", drive_root, best_mt,
        args.target_f1, args.target_hard, args.dry_run,
        export_teacher=True, with_bootstrap=False,
    )
    build_bundle_zip(drive_root, mt_v3_drive, mt_v2_drive, args.dry_run)

    # ---------------- F3: Self-Distilled DeBERTa-v3-large (~10 min) ----------------
    print("\n========== F3: Self-Distilled v4-distill-deberta-large-mtv3 ==========", flush=True)
    teacher_dir = drive_root / "teacher_oof"
    run_five_fold_family(
        "v4-distill-deberta-large-mtv3",
        "src/train_distill_encoder_v4.py",
        "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
        [
            "--train_tracks", "track1", "track2", "track3",
            "--eval_tracks", "track1", "track2", "track3", "track4",
            "--epochs", "4", "--lr", "1.5e-5", "--bs", "32", "--micro_bs", "16", "--max_len", "96",
            "--cons_lambda", "0.35",
            "--en_pivot", "--mt_cache", str(best_mt), "--mt_model", best_mt_tag,
            "--teacher_oof_dir", str(teacher_dir), "--distill_alpha", "0.5", "--distill_temp", "1.5",
        ],
        drive_root, args.min_free_gb, args.dry_run,
    )

    # ---------------- F4: Snapshot #2 (FULL 5k bootstrap + Bundle ZIP) ----------------
    print("\n========== F4: Snapshot #2 (Full Bootstrap + Bundle ZIP) ==========", flush=True)
    run_stack_milestone(
        "f4_distill_deberta_full", drive_root, best_mt,
        args.target_f1, args.target_hard, args.dry_run,
        export_teacher=False, with_bootstrap=True,
    )
    build_bundle_zip(drive_root, mt_v3_drive, mt_v2_drive, args.dry_run)

    # ---------------- F5: High-ROI Bonus — Self-Distilled Latxa-8B (~1.4h bf16) ----------------
    if not args.skip_latxa_distill:
        print("\n========== F5: Self-Distilled v4-distill-latxa-8b-all ==========", flush=True)
        run_five_fold_family(
            "v4-distill-latxa-8b-all",
            "src/train_llm_v4.py",
            "HiTZ/Latxa-Llama-3.1-8B-Instruct",
            [
                "--train_tracks", "track1", "track2", "track3",
                "--eval_tracks", "track1", "track2", "track3", "track4",
                "--epochs", "2", "--lr", "1.2e-4", "--bs", "32",
                "--micro_bs", str(mbs8), "--eval_bs", str(ebs_8),
                "--max_len", "256", "--lora_r", "32", "--lora_alpha", "64", "--quant", q8,
                "--cons_lambda", "0.35",
                "--teacher_oof_dir", str(teacher_dir), "--distill_alpha", "0.5", "--distill_temp", "1.5",
            ],
            drive_root, args.min_free_gb, args.dry_run,
        )

        # ---------------- F6: Snapshot #3 (Final Full Stack + Bootstrap + Bundle ZIP) ----------------
        print("\n========== F6: Snapshot #3 (Final Bootstrap + Bundle ZIP) ==========", flush=True)
        run_stack_milestone(
            "f6_final_high_roi", drive_root, best_mt,
            args.target_f1, args.target_hard, args.dry_run,
            export_teacher=False, with_bootstrap=True,
        )
        build_bundle_zip(drive_root, mt_v3_drive, mt_v2_drive, args.dry_run)

    print("\n[high_roi] HIGH-ROI FINISH COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
