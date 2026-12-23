"""Master sequential, resumable, crash-proof pipeline runner for DiCo-NLI.

Runs strictly ONE GPU job at a time (each in its own subprocess for clean VRAM release).
Reads verified (precision, micro_bs, grad_ckpt, lora, load_in_4bit) from results/smoke_test.json.
Skips completed jobs (where results/runs/<run_name>/train_log.json exists).
Retries once on transient error; logs failures cleanly and continues to remaining jobs.
Updates results/pipeline_status.md after every job.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from dico.common import RESULTS, ROOT, TRACKS


def build_jobs(smoke: dict, stage: str) -> list[dict]:
    m = smoke["models"]
    jobs: list[dict] = []

    def add_train(
        run_name: str,
        model_key: str,
        train_tracks: list[str],
        epochs: int,
        lr: float,
        seed: int,
        extra: list[str],
        stage_tag: str,
    ) -> None:
        cfg = m.get(model_key)
        if not cfg or not cfg.get("ok"):
            print(f"[pipeline] SKIP {run_name}: model {model_key} did not pass smoke_test", flush=True)
            return
        cmd = [
            sys.executable,
            str(ROOT / "src" / "train_v2.py"),
            "--model",
            cfg["model"],
            "--train_tracks",
            *train_tracks,
            "--eval_tracks",
            *(TRACKS if len(train_tracks) == 4 else train_tracks),
            "--run_name",
            run_name,
            "--seed",
            str(seed),
            "--epochs",
            str(epochs),
            "--lr",
            str(lr),
            "--precision",
            cfg["precision"],
            "--micro_bs",
            str(cfg["micro_bs"]),
            "--max_len",
            str(cfg["max_len"]),
        ]
        if cfg.get("grad_ckpt"):
            cmd.append("--grad_ckpt")
        if cfg.get("lora"):
            cmd.append("--lora")
        if cfg.get("load_in_4bit"):
            cmd.append("--load_in_4bit")
        cmd.extend(extra)
        jobs.append({"run_name": run_name, "stage": stage_tag, "model_key": model_key, "cmd": cmd})

    # ================= STAGE A: Course Final Report §7 =================
    if stage in ("A", "all"):
        # §7(iv) Open LLM Zero-shot (Qwen2.5-3B-Instruct fits in bf16 on 8GB = ~6GB VRAM!)
        jobs.append(
            {
                "run_name": "qwen25-3b-zeroshot_s1",
                "stage": "A",
                "model_key": "qwen-zeroshot",
                "cmd": [
                    sys.executable,
                    str(ROOT / "src" / "eval_llm_zeroshot.py"),
                    "--model",
                    "Qwen/Qwen2.5-3B-Instruct",
                    "--run_name",
                    "qwen25-3b-zeroshot_s1",
                    "--bs",
                    "16",
                    "--load_in_4bit",
                ],
            }
        )

        # §7(i) Fixed NLI + Pooled (low LR 2e-5, 6 epochs, label_smoothing 0.05, stratified split)
        for s in (1, 2, 3):
            add_train(
                f"v2-mdeberta-xnli-pooled_s{s}",
                "mdeberta-xnli",
                TRACKS,
                epochs=6,
                lr=2e-5,
                seed=s,
                extra=[
                    "--split_mode", "stratified",
                    "--label_smoothing", "0.05",
                    "--select_metric", "f1_hard",
                    "--save_model",
                ],
                stage_tag="A",
            )

        # §7(ii) Enhanced NLI + Pooled (reversed-NEG 0.5 + JS cons 0.15 w1 + aux 0.15 + ls 0.05)
        for s in (1, 2, 3):
            add_train(
                f"v2-mdeberta-xnli-pooled-enh_s{s}",
                "mdeberta-xnli",
                TRACKS,
                epochs=6,
                lr=2e-5,
                seed=s,
                extra=[
                    "--split_mode", "stratified",
                    "--aug_neg_weight", "0.5",
                    "--cons_lambda", "0.15",
                    "--cons_type", "js",
                    "--cons_warmup_epochs", "1",
                    "--aux_weight", "0.15",
                    "--label_smoothing", "0.05",
                    "--select_metric", "f1_hard",
                    "--save_model",
                ],
                stage_tag="A",
            )

        # §7(i/ii) Saved In-Track Enhanced mDeBERTa-NLI
        for t in TRACKS:
            ep = 5 if t == "track4" else 10
            for s in (1, 2, 3):
                add_train(
                    f"v2-mdeberta-xnli-enh_{t}_s{s}",
                    "mdeberta-xnli",
                    [t],
                    epochs=ep,
                    lr=3e-5,
                    seed=s,
                    extra=[
                        "--split_mode", "stratified",
                        "--aug_neg_weight", "0.5",
                        "--cons_lambda", "0.15",
                        "--cons_type", "js",
                        "--cons_warmup_epochs", "1",
                        "--aux_weight", "0.15",
                        "--label_smoothing", "0.05",
                        "--select_metric", "f1_hard",
                        "--save_model",
                    ],
                    stage_tag="A",
                )

        # §7(iii) λ Tuning Ablation (apples-to-apples md5 split, KL loss, no aux/aug)
        for lam, tag in [(0.1, "01"), (0.3, "03")]:
            for t in TRACKS:
                ep = 4 if t == "track4" else 10
                for s in (1, 2, 3):
                    add_train(
                        f"v2-mdeberta-cons{tag}_{t}_s{s}",
                        "mdeberta",
                        [t],
                        epochs=ep,
                        lr=5e-5,
                        seed=s,
                        extra=[
                            "--split_mode", "md5",
                            "--cons_lambda", str(lam),
                            "--cons_type", "kl",
                            "--cons_warmup_epochs", "0",
                            "--select_metric", "f1",
                        ],
                        stage_tag="A",
                    )

    # ================= STAGE B: Multi-Architecture High-Performance Models =================
    if stage in ("B", "all"):
        enh_common = [
            "--split_mode", "stratified",
            "--aug_neg_weight", "0.5",
            "--cons_lambda", "0.15",
            "--cons_type", "js",
            "--cons_warmup_epochs", "1",
            "--aux_weight", "0.15",
            "--label_smoothing", "0.05",
            "--select_metric", "f1_hard",
            "--save_model",
        ]

        # Track 1 (EN) Large Specialist: DeBERTa-v3-large-NLI
        for s in (1, 2, 3):
            add_train(
                f"v2-deberta-large-nli_track1_s{s}",
                "deberta-large-nli",
                ["track1"],
                epochs=8,
                lr=1.5e-5,
                seed=s,
                extra=enh_common,
                stage_tag="B",
            )

        # Track 2 (ES) Language-Specific Specialist: BETO Spanish XNLI (PlanTL-GOB-ES/roberta-large-bne removed from HF)
        for s in (1, 2, 3):
            add_train(
                f"v2-beto-es-xnli_track2_s{s}",
                "beto-es-xnli",
                ["track2"],
                epochs=10,
                lr=3e-5,
                seed=s,
                extra=enh_common,
                stage_tag="B",
            )

        # Track 3 (EU) Language-Specific Large Specialist: RoBERTa-eus-large
        for s in (1, 2, 3):
            add_train(
                f"v2-roberta-eus-large_track3_s{s}",
                "roberta-eus-large",
                ["track3"],
                epochs=8,
                lr=1.5e-5,
                seed=s,
                extra=enh_common,
                stage_tag="B",
            )

        # All-Tracks Multilingual Large Cross-Encoder: BGE-reranker-v2-m3 (pooled)
        for s in (1, 2, 3):
            add_train(
                f"v2-bge-m3-pooled_s{s}",
                "bge-m3",
                TRACKS,
                epochs=5,
                lr=1.5e-5,
                seed=s,
                extra=[*enh_common, "--lang_prefix"],
                stage_tag="B",
            )

        # All-Tracks Multilingual Large XNLI: XLM-R-large-XNLI (pooled)
        for s in (1, 2):
            add_train(
                f"v2-xlmr-large-xnli-pooled_s{s}",
                "xlmr-large-xnli",
                TRACKS,
                epochs=5,
                lr=1e-5,
                seed=s,
                extra=enh_common,
                stage_tag="B",
            )

        # Fine-Tuned Multilingual Decoder LLM Classifier (Qwen LoRA / QLoRA, pooled)
        for s in (1,):
            add_train(
                f"v2-qwen-pooled_s{s}",
                "qwen-llm",
                TRACKS,
                epochs=2,
                lr=1e-4,
                seed=s,
                extra=[
                    "--split_mode", "stratified",
                    "--aug_neg_weight", "0.5",
                    "--cons_lambda", "0.15",
                    "--cons_type", "js",
                    "--cons_warmup_epochs", "1",
                    "--label_smoothing", "0.05",
                    "--select_metric", "f1_hard",
                    "--eval_bs", "32",
                    "--save_model",
                ],
                stage_tag="B",
            )

    return jobs


def summarize_run(run_name: str) -> dict | None:
    run_dir = RESULTS / "runs" / run_name
    tl = run_dir / "train_log.json"
    sv2 = run_dir / "scores_v2.json"
    if not tl.exists():
        return None
    tl_j = json.loads(tl.read_text(encoding="utf-8"))
    info = {
        "run_name": run_name,
        "status": "OK",
        "elapsed_s": tl_j.get("elapsed_s", 0),
        "best_epoch": tl_j.get("best_epoch", "-"),
        "peak_vram_gb": tl_j.get("peak_vram_gb", "-"),
    }
    if sv2.exists():
        s = json.loads(sv2.read_text(encoding="utf-8"))
        dev = s.get("dev", {})
        tracks = sorted(dev.keys())
        if tracks:
            info["dev_indep_f1"] = round(100 * float(np.mean([dev[t]["indep"]["weighted_f1"] for t in tracks])), 1)
            info["dev_indep_soft"] = round(100 * float(np.mean([dev[t]["indep"]["soft_cons"] for t in tracks])), 1)
            info["dev_indep_hard"] = round(100 * float(np.mean([dev[t]["indep"]["hard_cons"] for t in tracks])), 1)
            info["dev_ss_f1"] = round(100 * float(np.mean([dev[t]["selfswap"]["weighted_f1"] for t in tracks])), 1)
            info["dev_ss_soft"] = round(100 * float(np.mean([dev[t]["selfswap"]["soft_cons"] for t in tracks])), 1)
            info["dev_ss_hard"] = round(100 * float(np.mean([dev[t]["selfswap"]["hard_cons"] for t in tracks])), 1)
    return info


def write_status_md(records: list[dict], total_jobs: int) -> None:
    lines = [
        "# DiCo-NLI Pipeline Status",
        "",
        f"Updated: {time.strftime('%Y-%m-%d %H:%M:%S')} | Completed/Logged: {len(records)} / {total_jobs}",
        "",
        "| Run | Stage | Status | Best Ep | VRAM (GB) | Time (s) | Dev indep (F1/Soft/Hard) | Dev selfswap (F1/Soft/Hard) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in records:
        ind = (
            f"{r['dev_indep_f1']}/{r['dev_indep_soft']}/{r['dev_indep_hard']}"
            if "dev_indep_f1" in r
            else "-"
        )
        ss = (
            f"{r['dev_ss_f1']}/{r['dev_ss_soft']}/{r['dev_ss_hard']}"
            if "dev_ss_f1" in r
            else "-"
        )
        lines.append(
            f"| `{r['run_name']}` | {r.get('stage', '-')} | {r['status']} | {r.get('best_epoch', '-')} | "
            f"{r.get('peak_vram_gb', '-')} | {r.get('elapsed_s', '-')} | {ind} | {ss} |"
        )
    (RESULTS / "pipeline_status.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["A", "B", "all"], default="A")
    p.add_argument("--only_substr", default="", help="Optional substring filter on run_name")
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()

    smoke_path = RESULTS / "smoke_test.json"
    if not smoke_path.exists():
        raise FileNotFoundError(f"Missing {smoke_path}; run src/smoke_test.py first!")
    smoke = json.loads(smoke_path.read_text(encoding="utf-8"))
    jobs = build_jobs(smoke, args.stage)
    if args.only_substr:
        jobs = [j for j in jobs if args.only_substr in j["run_name"]]

    print(f"[pipeline] stage={args.stage} total_jobs={len(jobs)}", flush=True)
    if args.dry_run:
        for i, j in enumerate(jobs, 1):
            print(f"  {i:2d}. [{j['stage']}] {j['run_name']}: {' '.join(j['cmd'])}")
        return

    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONUTF8"] = "1"
    (RESULTS / "logs").mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    failures: list[str] = []
    t_start = time.time()

    for idx, job in enumerate(jobs, 1):
        rn = job["run_name"]
        existing = summarize_run(rn)
        if existing is not None:
            existing["stage"] = job["stage"]
            records.append(existing)
            print(f"[pipeline] ({idx}/{len(jobs)}) SKIP completed {rn}", flush=True)
            write_status_md(records, len(jobs))
            continue

        log_path = RESULTS / "logs" / f"{rn}.log"
        ok = False
        for attempt in (1, 2):
            print(f"[pipeline] ({idx}/{len(jobs)}) START {rn} (attempt {attempt}) ...", flush=True)
            t0 = time.time()
            with open(log_path, "w", encoding="utf-8") as lf:
                proc = subprocess.run(job["cmd"], cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
            if proc.returncode == 0 and summarize_run(rn) is not None:
                info = summarize_run(rn)
                assert info is not None
                info["stage"] = job["stage"]
                records.append(info)
                print(
                    f"[pipeline] ({idx}/{len(jobs)}) DONE {rn} in {time.time()-t0:.0f}s | "
                    f"indep={info.get('dev_indep_f1')}/{info.get('dev_indep_hard')} "
                    f"ss={info.get('dev_ss_f1')}/{info.get('dev_ss_hard')}",
                    flush=True,
                )
                ok = True
                break
            tail = ""
            if log_path.exists():
                tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-10:])
            print(f"[pipeline] FAIL {rn} (attempt {attempt}, rc={proc.returncode}):\n{tail}", flush=True)
            time.sleep(3)

        if not ok:
            failures.append(rn)
            records.append({"run_name": rn, "stage": job["stage"], "status": "FAIL", "elapsed_s": 0})
        write_status_md(records, len(jobs))

    print(
        f"\n[pipeline] FINISHED stage={args.stage} in {(time.time()-t_start)/60:.1f} min | "
        f"ok={len(jobs)-len(failures)} fail={len(failures)} {failures}",
        flush=True,
    )


if __name__ == "__main__":
    main()
