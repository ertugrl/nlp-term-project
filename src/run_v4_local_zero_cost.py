"""Zero-cost local RTX 5060 (8 GB) self-distillation pipeline for DiCo-NLI v4.

Uses strictly locally cached HF weights in D:\\SemEval\\hf_cache (0 GB downloads!)
and strictly train-OOF teacher self-swap probabilities exported from our 7 completed
v4 Colab families + 10 v3 families (`--teacher_strategy best_ss`).

Stages (all resumable per fold via --skip_existing, auto-OOM micro_bs halving):
  L0: Export strictly train-OOF best_ss teacher CSVs -> results/v4_teacher_oof/
  L1: v4-distill-mdeberta-xnli-native    (5-fold native, ~25 min)
  L2: v4-distill-deberta-large-mtv3      (5-fold MT v3,  ~1.2h)
  L3: v4-distill-roberta-large-mtv3      (5-fold MT v3,  ~1.2h)
  L4: v4-distill-xlmr-large-native       (5-fold native, ~1.2h)
  L5: v4-distill-qwen25-3b-mtv3          (5-fold 4-bit QLoRA MT v3, ~1.8h)
  L6: v4-distill-latxa-8b-local          (5-fold 4-bit QLoRA native)
      v4-distill-qwen25-7b-mtv3          (5-fold 4-bit QLoRA MT v3)
  L7: Final full stack_and_eval_v4.py with 5,000-resample paired cluster bootstrap
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

if os.name == "nt":
    os.environ.setdefault("HF_HOME", r"D:\SemEval\hf_cache")
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", r"D:\SemEval\hf_cache\hub")

from dico.common import RESULTS, ROOT
from run_v4_autopilot import get_flag_int, is_oom_text, run_cmd_logged, set_flag_val


def run_stack_local(
    stage_label: str,
    mt_cache: Path,
    logs_dir: Path,
    lb_path: Path,
    dry_run: bool,
    export_teacher_dir: Path | None = None,
    with_bootstrap: bool = False,
) -> None:
    out_sum = RESULTS / ("v4_summary.json" if with_bootstrap else "v4_local_live_summary.json")
    out_best = RESULTS / ("v4_best_system.json" if with_bootstrap else "v4_local_live_best.json")
    cmd = [
        sys.executable,
        "src/stack_and_eval_v4.py",
        "--mt_cache", str(mt_cache),
        "--out_summary", str(out_sum),
        "--out_best", str(out_best),
    ]
    if export_teacher_dir is not None:
        cmd.extend([
            "--export_teacher_oof", str(export_teacher_dir),
            "--teacher_strategy", "best_ss",
        ])
    if not with_bootstrap:
        cmd.append("--no_bootstrap")
    rc, _ = run_cmd_logged(cmd, logs_dir / f"stack_{stage_label}.log", dry_run=dry_run)
    if dry_run or rc != 0 or not out_sum.exists():
        return
    data = json.loads(out_sum.read_text(encoding="utf-8"))
    win = data.get("strategies", {}).get("v4_winner", {})
    ms = data.get("strategies", {}).get("v4_oof_meta_sym", {})
    msb = data.get("strategies", {}).get("v4_oof_meta_sym_bal", {})
    if "dev_avg" not in win:
        return
    rec = {
        "timestamp": dt.datetime.now().isoformat(),
        "stage": stage_label,
        "n_v4_families": sum(1 for k in data.get("families", {}) if k.startswith("v4-")),
        "winner_strategy": win.get("chosen_strategy"),
        "winner_ind": {k: round(100 * v, 2) for k, v in win["dev_avg"]["indep"].items()},
        "winner_ss": {k: round(100 * v, 2) for k, v in win["dev_avg"]["selfswap"].items()},
        "meta_sym_ind": {k: round(100 * v, 2) for k, v in ms.get("dev_avg", {}).get("indep", {}).items()},
        "meta_sym_ss": {k: round(100 * v, 2) for k, v in ms.get("dev_avg", {}).get("selfswap", {}).items()},
        "meta_sym_bal_ind": {k: round(100 * v, 2) for k, v in msb.get("dev_avg", {}).get("indep", {}).items()},
    }
    lb_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lb_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(
        f"\n*** LOCAL MILESTONE [{stage_label}] winner={rec['winner_strategy']} "
        f"IND={rec['winner_ind']['weighted_f1']}/{rec['winner_ind']['soft_cons']}/{rec['winner_ind']['hard_cons']} "
        f"SS={rec['winner_ss']['weighted_f1']}/{rec['winner_ss']['soft_cons']}/{rec['winner_ss']['hard_cons']} | "
        f"meta_sym IND={rec['meta_sym_ind'].get('weighted_f1')}/{rec['meta_sym_ind'].get('hard_cons')} "
        f"SS={rec['meta_sym_ss'].get('weighted_f1')}/{rec['meta_sym_ss'].get('hard_cons')} ***\n",
        flush=True,
    )


def run_local_five_fold(
    prefix: str,
    script: str,
    base_model: str,
    extra_args: list[str],
    logs_dir: Path,
    dry_run: bool,
) -> bool:
    runs_dir = RESULTS / "runs"
    models_dir = ROOT / "models"
    ok_all = True
    for fold in range(5):
        rname = f"{prefix}_f{fold}"
        done_marker = runs_dir / rname / "train_log.json"
        if not dry_run and done_marker.exists():
            print(f"[local_v4] SKIP completed {rname}", flush=True)
            continue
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
                print(f"[local_v4] OOM detected in {rname}; retrying with --micro_bs {new_mbs}", flush=True)
                retry_cmd = set_flag_val(cmd, "--micro_bs", str(new_mbs))
                rc, _ = run_cmd_logged(retry_cmd, log_path, dry_run=dry_run)
        if rc != 0:
            print(f"[local_v4] ERROR in {rname} (exit={rc}); continuing to next family.", flush=True)
            ok_all = False
            break
    return ok_all


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logs_dir = RESULTS / "logs" / "local_v4"
    teacher_dir = RESULTS / "v4_teacher_oof"
    lb_path = RESULTS / "local_zero_cost_leaderboard.jsonl"
    mt_v3 = RESULTS / "mt_cache" / "llm_clean_to_en.json"
    if not args.dry_run and not mt_v3.exists():
        raise FileNotFoundError(f"Missing MT v3 cache: {mt_v3}")

    print(f"[local_v4] START L0 -> L7 | HF_HOME={os.environ.get('HF_HOME')} | dry_run={args.dry_run}", flush=True)

    # L0: Export strictly train-OOF best_ss teacher CSVs
    print("\n========== L0: Export best_ss train-OOF teacher ==========", flush=True)
    run_stack_local("L0_teacher_export", mt_v3, logs_dir, lb_path, args.dry_run, export_teacher_dir=teacher_dir, with_bootstrap=False)

    # L1-L4: Locally cached encoder self-distillation (8 GB RTX 5060 safe with --grad_ckpt)
    enc_jobs = [
        ("L1", "v4-distill-mdeberta-xnli-native", "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7", 2e-5, 16, False),
        ("L2", "v4-distill-deberta-large-mtv3", "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli", 1.5e-5, 8, True),
        ("L3", "v4-distill-roberta-large-mtv3", "ynie/roberta-large-snli_mnli_fever_anli_R1_R2_R3-nli", 1.5e-5, 8, True),
        ("L4", "v4-distill-xlmr-large-native", "joeddav/xlm-roberta-large-xnli", 1.5e-5, 8, False),
    ]
    for stage, pfx, model_id, lr, mbs, use_mt in enc_jobs:
        print(f"\n========== {stage}: {pfx} ==========", flush=True)
        eargs = [
            "--train_tracks", "track1", "track2", "track3",
            "--eval_tracks", "track1", "track2", "track3", "track4",
            "--epochs", "4", "--lr", str(lr), "--bs", "32", "--micro_bs", str(mbs),
            "--max_len", "96", "--grad_ckpt", "--cons_lambda", "0.35",
            "--teacher_oof_dir", str(teacher_dir), "--distill_alpha", "0.5", "--distill_temp", "1.5",
        ]
        if use_mt:
            eargs.extend(["--en_pivot", "--mt_cache", str(mt_v3), "--mt_model", "mtv3-llm"])
        if run_local_five_fold(pfx, "src/train_distill_encoder_v4.py", model_id, eargs, logs_dir, args.dry_run):
            run_stack_local(f"{stage}_{pfx}", mt_v3, logs_dir, lb_path, args.dry_run, with_bootstrap=False)

    # L5-L6: Locally cached 4-bit QLoRA LLMs (8 GB RTX 5060 safe)
    llm_jobs = [
        ("L5", "v4-distill-qwen25-3b-mtv3", "Qwen/Qwen2.5-3B-Instruct", 1.5e-4, 4, 16, True),
        ("L6a", "v4-distill-latxa-8b-local", "HiTZ/Latxa-Llama-3.1-8B-Instruct", 1.2e-4, 2, 8, False),
        ("L6b", "v4-distill-qwen25-7b-mtv3", "Qwen/Qwen2.5-7B-Instruct", 1.2e-4, 2, 8, True),
    ]
    for stage, pfx, model_id, lr, mbs, ebs, use_mt in llm_jobs:
        print(f"\n========== {stage}: {pfx} ==========", flush=True)
        eargs = [
            "--train_tracks", "track1", "track2", "track3",
            "--eval_tracks", "track1", "track2", "track3", "track4",
            "--epochs", "2", "--lr", str(lr), "--bs", "32", "--micro_bs", str(mbs),
            "--eval_bs", str(ebs), "--max_len", "224",
            "--lora_r", "16", "--lora_alpha", "32", "--quant", "4bit",
            "--cons_lambda", "0.35",
            "--teacher_oof_dir", str(teacher_dir), "--distill_alpha", "0.5", "--distill_temp", "1.5",
        ]
        if use_mt:
            eargs.extend(["--en_pivot", "--mt_cache", str(mt_v3), "--mt_model", "mtv3-llm"])
        if run_local_five_fold(pfx, "src/train_llm_v4.py", model_id, eargs, logs_dir, args.dry_run):
            run_stack_local(f"{stage}_{pfx}", mt_v3, logs_dir, lb_path, args.dry_run, with_bootstrap=False)

    # L7: Final full stack + 5,000-resample paired cluster bootstrap
    print("\n========== L7: Final Full Stack + Bootstrap ==========", flush=True)
    run_stack_local("L7_final", mt_v3, logs_dir, lb_path, args.dry_run, with_bootstrap=True)
    print("\n[local_v4] ALL ZERO-COST STAGES COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
