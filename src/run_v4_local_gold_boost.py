"""Zero-cost local RTX 5060 (8 GB) GOLD-LABEL ES/MIX booster for DiCo-NLI v4.

Targets our two remaining weakest tracks (ES #18, MIX #14) using strictly pure gold labels
(zero teacher echo!) and locally cached HF weights in D:\\SemEval\\hf_cache (0 GB downloads!):

  G1 (~20 min): v4-roberta-bne-es         (PlanTL-GOB-ES/roberta-large-bne, 5-fold track2)
  G2 (~3h):     v4-qwen25-7b-native-gold  (Qwen/Qwen2.5-7B-Instruct, 4-bit QLoRA T1..T4)
  G3 (~2h):     v4-qwen25-7b-enpivot-mtv3 (Qwen/Qwen2.5-7B-Instruct, 4-bit QLoRA MT v3 T1..T3)
  G4 (~3 min):  Final clean non_distill + --auto_oof_gap stack + 5,000-resample bootstrap
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

if os.name == "nt":
    os.environ.setdefault("HF_HOME", r"D:\SemEval\hf_cache")
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", r"D:\SemEval\hf_cache\hub")

from dico.common import RESULTS
from run_v4_autopilot import run_cmd_logged
from run_v4_local_zero_cost import run_local_five_fold


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logs_dir = RESULTS / "logs" / "local_gold_boost"
    mt_v3 = RESULTS / "mt_cache" / "llm_clean_to_en.json"
    if not args.dry_run and not mt_v3.exists():
        raise FileNotFoundError(f"Missing MT v3 cache: {mt_v3}")

    print(f"[gold_boost] START G1 -> G4 | HF_HOME={os.environ.get('HF_HOME')} | dry_run={args.dry_run}", flush=True)

    # G1: Spanish specialist RoBERTa-large-bne (mirrors Baskca Latxa win!)
    print("\n========== G1: v4-roberta-bne-es (track2 specialist) ==========", flush=True)
    run_local_five_fold(
        "v4-roberta-bne-es",
        "src/train_distill_encoder_v4.py",
        "PlanTL-GOB-ES/roberta-large-bne",
        [
            "--train_tracks", "track2",
            "--eval_tracks", "track2",
            "--epochs", "5", "--lr", "1.5e-5", "--bs", "32", "--micro_bs", "8",
            "--max_len", "96", "--grad_ckpt", "--cons_lambda", "0.25",
            "--distill_alpha", "0.0",
        ],
        logs_dir,
        args.dry_run,
    )

    # G2: Gold-label native 7B LLM (targets ES + cross-lingual Mixed track4!)
    print("\n========== G2: v4-qwen25-7b-native-gold (T1..T4) ==========", flush=True)
    run_local_five_fold(
        "v4-qwen25-7b-native-gold",
        "src/train_llm_v4.py",
        "Qwen/Qwen2.5-7B-Instruct",
        [
            "--train_tracks", "track1", "track2", "track3", "track4",
            "--eval_tracks", "track1", "track2", "track3", "track4",
            "--subsample_track4", "0.35",
            "--epochs", "2", "--lr", "1.2e-4", "--bs", "32", "--micro_bs", "2",
            "--eval_bs", "8", "--max_len", "224",
            "--lora_r", "16", "--lora_alpha", "32", "--quant", "4bit",
            "--cons_lambda", "0.25",
        ],
        logs_dir,
        args.dry_run,
    )

    # G3: Gold-label MT v3 7B LLM
    print("\n========== G3: v4-qwen25-7b-enpivot-mtv3 (T1..T3 -> ALL4) ==========", flush=True)
    run_local_five_fold(
        "v4-qwen25-7b-enpivot-mtv3",
        "src/train_llm_v4.py",
        "Qwen/Qwen2.5-7B-Instruct",
        [
            "--train_tracks", "track1", "track2", "track3",
            "--eval_tracks", "track1", "track2", "track3", "track4",
            "--epochs", "2", "--lr", "1.2e-4", "--bs", "32", "--micro_bs", "2",
            "--eval_bs", "8", "--max_len", "224",
            "--lora_r", "16", "--lora_alpha", "32", "--quant", "4bit",
            "--cons_lambda", "0.25",
            "--en_pivot", "--mt_cache", str(mt_v3), "--mt_model", "mtv3-llm",
        ],
        logs_dir,
        args.dry_run,
    )

    # G4: Final clean non_distill + auto_oof_gap stack WITH 5,000-resample paired bootstrap
    print("\n========== G4: Final Clean Stack + Bootstrap ==========", flush=True)
    cmd = [
        sys.executable,
        "src/stack_and_eval_v4.py",
        "--family_mode", "non_distill",
        "--auto_oof_gap",
        "--mt_cache", str(mt_v3),
        "--out_summary", str(RESULTS / "v4_clean_summary.json"),
        "--out_best", str(RESULTS / "v4_clean_best.json"),
    ]
    run_cmd_logged(cmd, logs_dir / "stack_G4_final.log", dry_run=args.dry_run)
    print("\n[gold_boost] ALL GOLD BOOST STAGES COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
