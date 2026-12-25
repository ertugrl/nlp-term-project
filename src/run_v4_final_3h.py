"""3-Hour High-ROI Finalizer for SemEval-2027 Task 2 (DiCo-NLI) v4 (RTX 5060 8 GB).

Strict wall-clock cutoff (--cutoff_hhmm, default 13:50 local time) ensures final
5,000-resample bootstrap stacking, PDF updates, GitHub push, and Drive backup all
finish cleanly inside the 3-hour window (11:52 -> 14:52 GMT+3).

Stages:
  F1 (~25-30 min): v4-roberta-bne-es (PlanTL-GOB-ES/roberta-large-bne, 5-fold track2 ES)
  F2 (cutoff-guarded): v4-roberta-large-nli-mtv3 (ynie/roberta-large-...-nli, 5-fold MT v3)
  F3 (~6 min): Final 5,000-resample paired cluster bootstrap stacking:
               - Clean main ensemble (non_distill + --auto_oof_gap)
                 -> results/v4_clean_summary.json, v4_clean_best.json
                 -> mirrored to results/v4_summary.json, v4_best_system.json
               - Standalone distilled indep student ensemble (distill_only)
                 -> results/v4_distill_only_summary.json, v4_distill_only_best.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import shutil
import sys
from pathlib import Path

if os.name == "nt":
    os.environ.setdefault("HF_HOME", r"D:\SemEval\hf_cache")
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", r"D:\SemEval\hf_cache\hub")

from dico.common import RESULTS, ROOT
from run_v4_autopilot import get_flag_int, is_oom_text, run_cmd_logged, set_flag_val


def past_cutoff(cutoff_hhmm: str) -> bool:
    hh, mm = [int(x) for x in cutoff_hhmm.split(":")]
    now = dt.datetime.now()
    cutoff = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    return now >= cutoff


def run_fold_with_cutoff(
    prefix: str,
    script: str,
    base_model: str,
    extra_args: list[str],
    logs_dir: Path,
    cutoff_hhmm: str | None,
    dry_run: bool,
) -> bool:
    runs_dir = RESULTS / "runs"
    models_dir = ROOT / "models"
    done_count = 0
    for fold in range(5):
        rname = f"{prefix}_f{fold}"
        done_marker = runs_dir / rname / "train_log.json"
        if not dry_run and done_marker.exists():
            print(f"[final_3h] SKIP completed {rname}", flush=True)
            done_count += 1
            continue
        if cutoff_hhmm and not dry_run and past_cutoff(cutoff_hhmm):
            print(f"[final_3h] CUTOFF {cutoff_hhmm} reached before {rname}; stopping {prefix} cleanly ({done_count}/5 done).", flush=True)
            break
        cmd = [
            sys.executable,
            script,
            "--model", base_model,
            "--run_name", rname,
            "--fold", str(fold),
            "--n_folds", "5",
            "--seed", "42",
            "--runs_root", str(runs_dir),
            "--models_root", str(models_dir),
            "--save_model",
            "--skip_existing",
            *extra_args,
        ]
        log_path = logs_dir / f"{rname}.log"
        rc, tail = run_cmd_logged(cmd, log_path, dry_run=dry_run)
        if rc != 0 and not dry_run and is_oom_text(tail):
            cur_mbs = get_flag_int(cmd, "--micro_bs", 4)
            new_mbs = max(1, cur_mbs // 2)
            if new_mbs < cur_mbs:
                print(f"[final_3h] OOM in {rname}; retrying with --micro_bs {new_mbs}", flush=True)
                rc, _ = run_cmd_logged(set_flag_val(cmd, "--micro_bs", str(new_mbs)), log_path, dry_run=dry_run)
        if rc != 0:
            print(f"[final_3h] ERROR in {rname} (exit={rc}); aborting remaining folds of {prefix}.", flush=True)
            break
        done_count += 1
    return done_count == 5


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--cutoff_hhmm", default="13:50")
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logs_dir = RESULTS / "logs" / "final_3h"
    mt_v3 = RESULTS / "mt_cache" / "llm_clean_to_en.json"
    if not args.dry_run and not mt_v3.exists():
        raise FileNotFoundError(f"Missing MT v3 cache: {mt_v3}")

    print(
        f"[final_3h] START F1 -> F3 | now={dt.datetime.now().strftime('%H:%M:%S')} "
        f"| cutoff={args.cutoff_hhmm} | dry_run={args.dry_run}",
        flush=True,
    )

    # F1: Spanish specialist RoBERTa-large-bne (5-fold track2, always runs!)
    print("\n========== F1: v4-roberta-bne-es (track2 specialist) ==========", flush=True)
    ok_bne = run_fold_with_cutoff(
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
        cutoff_hhmm=None,
        dry_run=args.dry_run,
    )
    print(f"[final_3h] F1 complete={ok_bne} at {dt.datetime.now().strftime('%H:%M:%S')}", flush=True)

    # F2: Gold-label RoBERTa-large-NLI on MT v3 (guarded by cutoff!)
    print("\n========== F2: v4-roberta-large-nli-mtv3 (cutoff-guarded) ==========", flush=True)
    ok_rob = run_fold_with_cutoff(
        "v4-roberta-large-nli-mtv3",
        "src/train_distill_encoder_v4.py",
        "ynie/roberta-large-snli_mnli_fever_anli_R1_R2_R3-nli",
        [
            "--train_tracks", "track1", "track2", "track3",
            "--eval_tracks", "track1", "track2", "track3", "track4",
            "--epochs", "4", "--lr", "1.5e-5", "--bs", "32", "--micro_bs", "8",
            "--max_len", "96", "--grad_ckpt", "--cons_lambda", "0.25",
            "--en_pivot", "--mt_cache", str(mt_v3), "--mt_model", "mtv3-llm",
            "--distill_alpha", "0.0",
        ],
        logs_dir,
        cutoff_hhmm=args.cutoff_hhmm,
        dry_run=args.dry_run,
    )
    print(f"[final_3h] F2 complete={ok_rob} at {dt.datetime.now().strftime('%H:%M:%S')}", flush=True)

    # F3: Final 5,000-resample paired cluster bootstrap stacking
    print("\n========== F3: Final Bootstrap Stacking ==========", flush=True)
    cmd_clean = [
        sys.executable, "src/stack_and_eval_v4.py",
        "--family_mode", "non_distill",
        "--auto_oof_gap",
        "--mt_cache", str(mt_v3),
        "--out_summary", str(RESULTS / "v4_clean_summary.json"),
        "--out_best", str(RESULTS / "v4_clean_best.json"),
    ]
    rc_c, _ = run_cmd_logged(cmd_clean, logs_dir / "stack_F3_clean.log", dry_run=args.dry_run)
    if not args.dry_run and rc_c == 0:
        shutil.copy2(RESULTS / "v4_clean_summary.json", RESULTS / "v4_summary.json")
        shutil.copy2(RESULTS / "v4_clean_best.json", RESULTS / "v4_best_system.json")
        print("[final_3h] Mirrored v4_clean_{summary,best}.json -> v4_{summary,best_system}.json", flush=True)

    cmd_dist = [
        sys.executable, "src/stack_and_eval_v4.py",
        "--family_mode", "distill_only",
        "--max_oof_gap", "0.12",
        "--mt_cache", str(mt_v3),
        "--out_summary", str(RESULTS / "v4_distill_only_summary.json"),
        "--out_best", str(RESULTS / "v4_distill_only_best.json"),
    ]
    run_cmd_logged(cmd_dist, logs_dir / "stack_F3_distill_only.log", dry_run=args.dry_run)
    print(f"\n[final_3h] ALL FINAL 3H STAGES COMPLETE at {dt.datetime.now().strftime('%H:%M:%S')}!", flush=True)


if __name__ == "__main__":
    main()
