"""Autonomous self-healing Wave 1 -> Wave 5 Colab A100 orchestrator for DiCo-NLI v4.

Features:
- Streams stdout/stderr live AND tees every stage log to $DRIVE_ROOT/logs/.
- Resumable per-fold via --skip_existing (zero repeated compute across disconnects).
- Auto-OOM recovery: halves --micro_bs (down to 1) and retries once on CUDA OOM.
- Auto-SSD cleanup: prunes unused HuggingFace hub model caches under /content/hf_cache/hub
  whenever free disk drops below --min_free_gb (default 55 GB).
- After EVERY completed 5-fold family, runs stack_and_eval_v4.py and logs a live milestone
  to $DRIVE_ROOT/autopilot_leaderboard.jsonl with gap to Top-3 (87.5 F1 / 91.5 HardCons).
- Wave 4 exports strictly train-OOF teacher self-swap probabilities and trains Rule-1-safe
  self-swap -> indep self-distilled student models.
- Wave 5 runs full 5,000-resample paired bootstrap and writes $DRIVE_ROOT/v4_results_bundle.zip.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from dico.common import RESULTS, ROOT


def hf_cache_dir_name(repo_id: str) -> str:
    return "models--" + repo_id.replace("/", "--")


def prune_hf_cache_if_needed(keep_models: set[str], min_free_gb: float, dry_run: bool) -> None:
    if dry_run or os.name == "nt":
        return
    hf_home = Path(os.environ.get("HF_HOME", "/content/hf_cache"))
    hub_dir = Path(os.environ.get("HUGGINGFACE_HUB_CACHE", str(hf_home / "hub")))
    if not hub_dir.exists():
        return
    check_path = Path("/content") if Path("/content").exists() else hub_dir
    free_gb = shutil.disk_usage(check_path).free / (1024**3)
    if free_gb >= min_free_gb:
        return
    keep_dirs = {hf_cache_dir_name(m) for m in keep_models}
    print(f"[autopilot] DISK LOW ({free_gb:.1f} GB < {min_free_gb:.1f} GB); pruning unused HF caches (keeping {sorted(keep_dirs)})", flush=True)
    for child in sorted(hub_dir.iterdir()):
        if child.is_dir() and child.name.startswith("models--") and child.name not in keep_dirs:
            try:
                sz = sum(f.stat().st_size for f in child.rglob("*") if f.is_file()) / (1024**3)
                shutil.rmtree(child)
                print(f"[autopilot]   removed {child.name} ({sz:.2f} GB)", flush=True)
            except Exception as e:
                print(f"[autopilot]   warn: failed to remove {child.name}: {e}", flush=True)
    free_after = shutil.disk_usage(check_path).free / (1024**3)
    print(f"[autopilot] DISK AFTER PRUNE: {free_after:.1f} GB free", flush=True)


def run_cmd_logged(cmd: list[str], log_path: Path, dry_run: bool) -> tuple[int, str]:
    printable = " ".join(cmd)
    if dry_run:
        print(f"  [DRY-RUN] {printable}", flush=True)
        return 0, ""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    tail_lines: list[str] = []
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(f"\n=== {dt.datetime.now().isoformat()} CMD: {printable} ===\n")
        lf.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            tail_lines.append(line)
            if len(tail_lines) > 200:
                tail_lines.pop(0)
        rc = proc.wait()
        lf.write(f"=== EXIT {rc} ===\n")
    return rc, "".join(tail_lines)


def is_oom_text(txt: str) -> bool:
    low = txt.lower()
    return ("out of memory" in low) or ("cuda oom" in low) or ("cudnn_status_alloc_failed" in low)


def set_flag_val(cmd: list[str], flag: str, new_val: str) -> list[str]:
    out = list(cmd)
    if flag in out:
        idx = out.index(flag)
        if idx + 1 < len(out):
            out[idx + 1] = new_val
    return out


def get_flag_int(cmd: list[str], flag: str, default: int) -> int:
    if flag in cmd:
        idx = cmd.index(flag)
        if idx + 1 < len(cmd):
            return int(cmd[idx + 1])
    return default


def run_stack_milestone(
    stage_label: str,
    drive_root: Path,
    mt_cache: Path,
    target_f1: float,
    target_hard: float,
    dry_run: bool,
    export_teacher: bool = False,
    with_bootstrap: bool = False,
) -> dict | None:
    runs_dir = drive_root / "runs"
    out_sum = drive_root / ("v4_summary.json" if with_bootstrap else "v4_live_summary.json")
    out_best = drive_root / ("v4_best_system.json" if with_bootstrap else "v4_live_best.json")
    cmd = [
        sys.executable,
        "src/stack_and_eval_v4.py",
        "--extra_runs_dir", str(runs_dir),
        "--mt_cache", str(mt_cache),
        "--out_summary", str(out_sum),
        "--out_best", str(out_best),
    ]
    if export_teacher:
        cmd.extend(["--export_teacher_oof", str(drive_root / "teacher_oof")])
    if not with_bootstrap:
        cmd.append("--no_bootstrap")
    rc, _ = run_cmd_logged(cmd, drive_root / "logs" / f"stack_{stage_label}.log", dry_run=dry_run)
    if dry_run or rc != 0 or not out_sum.exists():
        return None
    data = json.loads(out_sum.read_text(encoding="utf-8"))
    win = data.get("strategies", {}).get("v4_winner", {})
    if "dev_avg" not in win:
        return None
    di = win["dev_avg"]["indep"]
    ds = win["dev_avg"]["selfswap"]
    oi = win["oof_avg"]["indep"]
    rec = {
        "timestamp": dt.datetime.now().isoformat(),
        "stage": stage_label,
        "completed_v4_families": sorted(k for k in data.get("families", {}) if k.startswith("v4-")),
        "best_strategy": win.get("chosen_strategy"),
        "oof_sel": round(100 * 0.5 * (oi["weighted_f1"] + oi["hard_cons"]), 2),
        "dev_indep": {k: round(100 * v, 2) for k, v in di.items()},
        "dev_ss": {k: round(100 * v, 2) for k, v in ds.items()},
        "hit_top3_indep": (100 * di["weighted_f1"] >= target_f1 and 100 * di["hard_cons"] >= target_hard),
        "hit_top3_ss": (100 * ds["weighted_f1"] >= target_f1 and 100 * ds["hard_cons"] >= target_hard),
    }
    lb_path = drive_root / "autopilot_leaderboard.jsonl"
    with open(lb_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(
        f"\n*** MILESTONE [{stage_label}] winner={rec['best_strategy']} "
        f"INDEP={rec['dev_indep']['weighted_f1']}/{rec['dev_indep']['soft_cons']}/{rec['dev_indep']['hard_cons']} "
        f"SS={rec['dev_ss']['weighted_f1']}/{rec['dev_ss']['soft_cons']}/{rec['dev_ss']['hard_cons']} ***\n",
        flush=True,
    )
    return rec


def run_five_fold_family(
    prefix: str,
    script: str,
    base_model: str,
    extra_args: list[str],
    drive_root: Path,
    min_free_gb: float,
    dry_run: bool,
    keep_extra: set[str] | None = None,
) -> bool:
    keep = {base_model} | (keep_extra or set())
    prune_hf_cache_if_needed(keep, min_free_gb, dry_run)
    runs_dir = drive_root / "runs"
    models_dir = drive_root / "models"
    ok_all = True
    for fold in range(5):
        rname = f"{prefix}_f{fold}"
        done_marker = runs_dir / rname / "train_log.json"
        if not dry_run and done_marker.exists():
            print(f"[autopilot] SKIP completed {rname}", flush=True)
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
        log_path = drive_root / "logs" / f"{rname}.log"
        rc, tail = run_cmd_logged(cmd, log_path, dry_run=dry_run)
        if rc != 0 and not dry_run and is_oom_text(tail):
            cur_mbs = get_flag_int(cmd, "--micro_bs", 4)
            new_mbs = max(1, cur_mbs // 2)
            if new_mbs < cur_mbs:
                print(f"[autopilot] OOM detected in {rname}; retrying with --micro_bs {new_mbs}", flush=True)
                retry_cmd = set_flag_val(cmd, "--micro_bs", str(new_mbs))
                rc, _ = run_cmd_logged(retry_cmd, log_path, dry_run=dry_run)
        if rc != 0:
            print(f"[autopilot] ERROR in {rname} (exit={rc}); skipping rest of {prefix} and continuing.", flush=True)
            ok_all = False
            break
    return ok_all


def build_bundle_zip(drive_root: Path, mt_v3_drive: Path, mt_v2_drive: Path, dry_run: bool) -> None:
    if dry_run:
        print(f"  [DRY-RUN] Create bundle ZIP -> {drive_root / 'v4_results_bundle.zip'}", flush=True)
        return
    bundle_path = drive_root / "v4_results_bundle.zip"
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        runs_dir = drive_root / "runs"
        if runs_dir.exists():
            for p in sorted(runs_dir.rglob("*")):
                if p.is_file():
                    zf.write(p, arcname=str(p.relative_to(drive_root)))
        for extra in (
            mt_v3_drive,
            mt_v2_drive,
            drive_root / "v4_summary.json",
            drive_root / "v4_best_system.json",
            drive_root / "v4_live_summary.json",
            drive_root / "autopilot_leaderboard.jsonl",
        ):
            if extra.exists():
                zf.write(extra, arcname=str(extra.relative_to(drive_root)))
    print(f"[autopilot] BUNDLE READY: {bundle_path} ({bundle_path.stat().st_size / (1024**2):.2f} MB)", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--drive_root", default="/content/drive/MyDrive/SemEval_DiCoNLI_v4")
    p.add_argument("--target_f1", type=float, default=87.5)
    p.add_argument("--target_hard", type=float, default=91.5)
    p.add_argument("--min_free_gb", type=float, default=55.0)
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

    if not args.dry_run and mt_v2_drive.exists() and not mt_v2_local.exists():
        mt_v2_local.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(mt_v2_drive, mt_v2_local)
    if not args.dry_run and mt_v3_drive.exists() and not mt_v3_local.exists():
        mt_v3_local.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(mt_v3_drive, mt_v3_local)

    # Detect GPU tier when not dry_run
    vram_gb = 40.0
    if not args.dry_run:
        try:
            import torch
            if torch.cuda.is_available():
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                print(f"[autopilot] GPU={torch.cuda.get_device_name(0)} VRAM={vram_gb:.1f} GB", flush=True)
        except Exception as e:
            print(f"[autopilot] warn checking GPU: {e}", flush=True)

    q8 = "bf16" if vram_gb >= 36.0 else "4bit"
    q14 = "bf16" if vram_gb >= 72.0 else "4bit"
    mbs8 = 16 if vram_gb >= 72.0 else 8
    mbs14 = 8 if vram_gb >= 36.0 else 4
    ebs_llm = 32 if vram_gb >= 36.0 else 16

    print(
        f"[autopilot] START Wave 1 -> Wave 5 | drive={drive_root} | target={args.target_f1}/{args.target_hard} | "
        f"q8={q8} q14={q14} dry_run={args.dry_run}",
        flush=True,
    )

    # ---------------- WAVE 1: Foundations & Fragment-Faithful MT v3 ----------------
    print("\n========== WAVE 1: Foundations & MT v3 ==========", flush=True)
    ok = run_five_fold_family(
        "v4-latxa-8b-eu",
        "src/train_llm_v4.py",
        "HiTZ/Latxa-Llama-3.1-8B-Instruct",
        [
            "--train_tracks", "track3",
            "--eval_tracks", "track3", "track4",
            "--epochs", "2", "--lr", "1.2e-4", "--bs", "32",
            "--micro_bs", str(mbs8), "--eval_bs", str(ebs_llm),
            "--max_len", "256", "--lora_r", "32", "--lora_alpha", "64", "--quant", q8,
        ],
        drive_root, args.min_free_gb, args.dry_run,
    )
    if ok:
        run_stack_milestone("w1_latxa_eu", drive_root, mt_v2_local, args.target_f1, args.target_hard, args.dry_run)

    # Build MT v3 (keeps Latxa-8B cached, then adds Qwen2.5-14B for ES)
    prune_hf_cache_if_needed({"HiTZ/Latxa-Llama-3.1-8B-Instruct", "Qwen/Qwen2.5-14B-Instruct"}, args.min_free_gb, args.dry_run)
    rc_mt, _ = run_cmd_logged(
        [
            sys.executable, "src/mt_pivot_llm_v4.py",
            "--cache_path", str(mt_v3_local),
            "--mirror_path", str(mt_v3_drive),
            "--fallback_cache", str(mt_v2_local),
            "--skip_existing",
        ],
        drive_root / "logs" / "mt_v3_llm.log",
        dry_run=args.dry_run,
    )
    best_mt = mt_v3_local if (args.dry_run or (rc_mt == 0 and mt_v3_local.exists())) else mt_v2_local
    best_mt_tag = "mtv3-llm" if best_mt == mt_v3_local else "facebook/nllb-200-3.3B"

    wave1_encs = [
        ("v4-deberta-large-nli-mtv3", "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"),
        ("v4-deberta-large-tasksource-mtv3", "sileod/deberta-v3-large-tasksource-nli"),
    ]
    for pfx, model_id in wave1_encs:
        ok = run_five_fold_family(
            pfx,
            "src/train_distill_encoder_v4.py",
            model_id,
            [
                "--train_tracks", "track1", "track2", "track3",
                "--eval_tracks", "track1", "track2", "track3", "track4",
                "--epochs", "4", "--lr", "1.5e-5", "--bs", "32", "--micro_bs", "16", "--max_len", "96",
                "--en_pivot", "--mt_cache", str(best_mt), "--mt_model", best_mt_tag,
                "--distill_alpha", "0.0",
            ],
            drive_root, args.min_free_gb, args.dry_run,
        )
        if ok:
            run_stack_milestone(f"w1_{pfx}", drive_root, best_mt, args.target_f1, args.target_hard, args.dry_run)

    # ---------------- WAVE 2: 3 Independent Large LLM Families ----------------
    print("\n========== WAVE 2: Multi-Family Large LLMs ==========", flush=True)
    wave2_specs = [
        (
            "v4-latxa-8b-multi", "HiTZ/Latxa-Llama-3.1-8B-Instruct",
            [
                "--train_tracks", "track1", "track2", "track3", "track4",
                "--eval_tracks", "track1", "track2", "track3", "track4",
                "--subsample_track4", "0.35",
                "--epochs", "2", "--lr", "1.2e-4", "--bs", "32",
                "--micro_bs", str(mbs8), "--eval_bs", str(ebs_llm),
                "--max_len", "256", "--lora_r", "32", "--lora_alpha", "64", "--quant", q8,
            ],
        ),
        (
            "v4-qwen25-14b-enpivot-mtv3", "Qwen/Qwen2.5-14B-Instruct",
            [
                "--train_tracks", "track1", "track2", "track3",
                "--eval_tracks", "track1", "track2", "track3", "track4",
                "--epochs", "2", "--lr", "1.0e-4", "--bs", "32",
                "--micro_bs", str(mbs14), "--eval_bs", str(ebs_llm),
                "--max_len", "256", "--lora_r", "32", "--lora_alpha", "64", "--quant", q14,
                "--en_pivot", "--mt_cache", str(best_mt), "--mt_model", best_mt_tag,
            ],
        ),
        (
            "v4-qwen25-14b-native", "Qwen/Qwen2.5-14B-Instruct",
            [
                "--train_tracks", "track1", "track2", "track3", "track4",
                "--eval_tracks", "track1", "track2", "track3", "track4",
                "--subsample_track4", "0.35",
                "--epochs", "2", "--lr", "1.0e-4", "--bs", "32",
                "--micro_bs", str(mbs14), "--eval_bs", str(ebs_llm),
                "--max_len", "256", "--lora_r", "32", "--lora_alpha", "64", "--quant", q14,
            ],
        ),
        (
            "v4-qwen3-14b-enpivot-mtv3", "Qwen/Qwen3-14B",
            [
                "--train_tracks", "track1", "track2", "track3",
                "--eval_tracks", "track1", "track2", "track3", "track4",
                "--epochs", "2", "--lr", "1.0e-4", "--bs", "32",
                "--micro_bs", str(mbs14), "--eval_bs", str(ebs_llm),
                "--max_len", "256", "--lora_r", "32", "--lora_alpha", "64", "--quant", q14,
                "--en_pivot", "--mt_cache", str(best_mt), "--mt_model", best_mt_tag,
            ],
        ),
        (
            "v4-qwen3-14b-native", "Qwen/Qwen3-14B",
            [
                "--train_tracks", "track1", "track2", "track3", "track4",
                "--eval_tracks", "track1", "track2", "track3", "track4",
                "--subsample_track4", "0.35",
                "--epochs", "2", "--lr", "1.0e-4", "--bs", "32",
                "--micro_bs", str(mbs14), "--eval_bs", str(ebs_llm),
                "--max_len", "256", "--lora_r", "32", "--lora_alpha", "64", "--quant", q14,
            ],
        ),
    ]
    for pfx, model_id, eargs in wave2_specs:
        ok = run_five_fold_family(
            pfx, "src/train_llm_v4.py", model_id, eargs,
            drive_root, args.min_free_gb, args.dry_run,
        )
        if ok:
            run_stack_milestone(f"w2_{pfx}", drive_root, best_mt, args.target_f1, args.target_hard, args.dry_run)

    # ---------------- WAVE 3: 32B Heavyweights (4-bit NF4 QLoRA) ----------------
    print("\n========== WAVE 3: 32B Heavyweights (4-bit QLoRA) ==========", flush=True)
    wave3_specs = [
        ("v4-qwen3-32b-enpivot-mtv3", "Qwen/Qwen3-32B"),
        ("v4-qwen25-32b-enpivot-mtv3", "Qwen/Qwen2.5-32B-Instruct"),
    ]
    for pfx, model_id in wave3_specs:
        ok = run_five_fold_family(
            pfx, "src/train_llm_v4.py", model_id,
            [
                "--train_tracks", "track1", "track2", "track3",
                "--eval_tracks", "track1", "track2", "track3", "track4",
                "--epochs", "2", "--lr", "8.0e-5", "--bs", "32",
                "--micro_bs", "2", "--eval_bs", "16",
                "--max_len", "256", "--lora_r", "16", "--lora_alpha", "32", "--quant", "4bit",
                "--en_pivot", "--mt_cache", str(best_mt), "--mt_model", best_mt_tag,
            ],
            drive_root, args.min_free_gb, args.dry_run,
        )
        if ok:
            run_stack_milestone(f"w3_{pfx}", drive_root, best_mt, args.target_f1, args.target_hard, args.dry_run)

    # ---------------- WAVE 4: Rule-1-Safe self-swap -> indep Self-Distillation ----------------
    print("\n========== WAVE 4: Self-Distillation (self-swap -> indep) ==========", flush=True)
    run_stack_milestone(
        "w4_teacher_export", drive_root, best_mt,
        args.target_f1, args.target_hard, args.dry_run,
        export_teacher=True, with_bootstrap=False,
    )
    teacher_dir = drive_root / "teacher_oof"
    ok = run_five_fold_family(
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
    if ok:
        run_stack_milestone("w4_distill_deberta", drive_root, best_mt, args.target_f1, args.target_hard, args.dry_run)

    for pfx, model_id in (
        ("v4-distill-qwen25-14b-mtv3", "Qwen/Qwen2.5-14B-Instruct"),
        ("v4-distill-qwen3-14b-mtv3", "Qwen/Qwen3-14B"),
    ):
        ok = run_five_fold_family(
            pfx, "src/train_llm_v4.py", model_id,
            [
                "--train_tracks", "track1", "track2", "track3",
                "--eval_tracks", "track1", "track2", "track3", "track4",
                "--epochs", "2", "--lr", "1.0e-4", "--bs", "32",
                "--micro_bs", str(mbs14), "--eval_bs", str(ebs_llm),
                "--max_len", "256", "--lora_r", "32", "--lora_alpha", "64", "--quant", q14,
                "--cons_lambda", "0.35",
                "--en_pivot", "--mt_cache", str(best_mt), "--mt_model", best_mt_tag,
                "--teacher_oof_dir", str(teacher_dir), "--distill_alpha", "0.5", "--distill_temp", "1.5",
            ],
            drive_root, args.min_free_gb, args.dry_run,
        )
        if ok:
            run_stack_milestone(f"w4_{pfx}", drive_root, best_mt, args.target_f1, args.target_hard, args.dry_run)

    # ---------------- WAVE 5: Final Stack, Bootstrap & Bundle ZIP ----------------
    print("\n========== WAVE 5: Final Stack, Bootstrap & Bundle ==========", flush=True)
    run_stack_milestone(
        "w5_final", drive_root, best_mt,
        args.target_f1, args.target_hard, args.dry_run,
        export_teacher=False, with_bootstrap=True,
    )
    build_bundle_zip(drive_root, mt_v3_drive, mt_v2_drive, args.dry_run)
    print("\n[autopilot] ALL WAVES COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
