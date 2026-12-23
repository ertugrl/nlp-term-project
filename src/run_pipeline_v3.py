"""Sequential, resumable, crash-proof runner for DiCo-NLI v3 (5-fold CV + EN-Pivot + Fixed QLoRA LLMs).

Reads verified configs from results/smoke_test_v3.json (and results/smoke_test.json for existing encoders).
Runs strictly ONE GPU job at a time; skips completed runs; retries once on transient error;
updates results/pipeline_v3_status.md after every run.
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


def build_jobs(sv3: dict, sv2: dict, stage: str) -> list[dict]:
    jobs: list[dict] = []
    mt_model = sv3.get("nllb-mt", {}).get("model", "facebook/nllb-200-distilled-1.3B")

    def enc_cfg(model_name: str, fallback_bs: int = 8, fallback_gc: bool = True) -> tuple[int, bool]:
        for src in (sv3, sv2.get("models", {})):
            for v in src.values():
                if isinstance(v, dict) and v.get("ok") and v.get("model") == model_name:
                    return int(v["micro_bs"]), bool(v.get("grad_ckpt", False))
        return fallback_bs, fallback_gc

    def add_enc(run_name: str, model_name: str, train_tracks: list[str], eval_tracks: list[str], fold: int, epochs: int, lr: float, llrd: float, extra: list[str], stage_tag: str) -> None:
        mbs, gc = enc_cfg(model_name)
        cmd = [
            sys.executable, str(ROOT / "src" / "train_v3.py"),
            "--model", model_name,
            "--train_tracks", *train_tracks,
            "--eval_tracks", *eval_tracks,
            "--run_name", run_name,
            "--fold", str(fold), "--n_folds", "5", "--seed", "42",
            "--epochs", str(epochs), "--lr", str(lr), "--llrd", str(llrd),
            "--micro_bs", str(mbs), "--max_len", "64",
            "--aug_neg_weight", "0.35",
            "--cons_lambda", "0.25", "--cons_type", "js", "--cons_warmup_epochs", "1",
            "--aux_weight", "0.15", "--label_smoothing", "0.05",
            "--select_metric", "f1_hard", "--save_model",
        ]
        if gc:
            cmd.append("--grad_ckpt")
        cmd.extend(extra)
        jobs.append({"run_name": run_name, "stage": stage_tag, "cmd": cmd})

    def add_llm(run_name: str, sv3_key: str, train_tracks: list[str], eval_tracks: list[str], fold: int, epochs: int, lr: float, sub_t4: float, stage_tag: str, eval_bs: int = 32, extra: list[str] | None = None) -> None:
        cfg = sv3.get(sv3_key, {})
        if not cfg.get("ok"):
            print(f"[pipeline_v3] SKIP {run_name}: {sv3_key} did not pass smoke_test_v3", flush=True)
            return
        cmd = [
            sys.executable, str(ROOT / "src" / "train_llm_v3.py"),
            "--model", cfg["model"],
            "--train_tracks", *train_tracks,
            "--eval_tracks", *eval_tracks,
            "--run_name", run_name,
            "--fold", str(fold), "--n_folds", "5", "--seed", "42",
            "--epochs", str(epochs), "--lr", str(lr),
            "--micro_bs", str(cfg["micro_bs"]), "--max_len", str(cfg["max_len"]),
            "--aug_neg_weight", "0.35", "--cons_lambda", "0.25", "--cons_warmup_epochs", "0",
            "--label_smoothing", "0.05", "--subsample_track4", str(sub_t4),
            "--eval_bs", str(eval_bs), "--save_model",
        ]
        if extra:
            cmd.extend(extra)
        jobs.append({"run_name": run_name, "stage": stage_tag, "cmd": cmd})

    # ================= STAGE V3-1: High-ROI 5-Fold Core =================
    if stage in ("1", "all"):
        en_piv_args = ["--en_pivot", "--mt_model", mt_model, "--mt_track_weight", "0.5"]
        for f in range(5):
            # Track 1 clean EN + MT-pivoted ES/EU/Mixed -> evaluates ALL 4 tracks!
            add_enc(
                f"v3-enpivot-deberta-large-nli_f{f}",
                "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
                ["track1", "track2", "track3"], TRACKS, f, epochs=4, lr=1.5e-5, llrd=0.92,
                extra=en_piv_args, stage_tag="V3-1",
            )
        if sv3.get("deberta-large-tasksource", {}).get("ok"):
            for f in range(5):
                add_enc(
                    f"v3-enpivot-deberta-large-tasksource_f{f}",
                    "sileod/deberta-v3-large-tasksource-nli",
                    ["track1", "track2", "track3"], TRACKS, f, epochs=4, lr=1.5e-5, llrd=0.92,
                    extra=en_piv_args, stage_tag="V3-1",
                )
        if sv3.get("roberta-large-nli", {}).get("ok"):
            for f in range(5):
                add_enc(
                    f"v3-enpivot-roberta-large-nli_f{f}",
                    "ynie/roberta-large-snli_mnli_fever_anli_R1_R2_R3-nli",
                    ["track1", "track2", "track3"], TRACKS, f, epochs=4, lr=1.5e-5, llrd=0.92,
                    extra=en_piv_args, stage_tag="V3-1",
                )
        if sv3.get("mdeberta-tasksource", {}).get("ok"):
            for f in range(5):
                add_enc(
                    f"v3-mdeberta-tasksource-pooled_f{f}",
                    "sileod/mdeberta-v3-base-tasksource-nli",
                    TRACKS, TRACKS, f, epochs=5, lr=2.5e-5, llrd=0.95,
                    extra=[], stage_tag="V3-1",
                )
        for f in range(5):
            add_enc(
                f"v3-mdeberta-xnli-pooled_f{f}",
                "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
                TRACKS, TRACKS, f, epochs=5, lr=2.5e-5, llrd=0.95,
                extra=[], stage_tag="V3-1",
            )
        for f in range(5):
            add_enc(
                f"v3-roberta-eus-large_track3_f{f}",
                "ixa-ehu/roberta-eus-euscrawl-large-cased",
                ["track3"], ["track3"], f, epochs=8, lr=1.5e-5, llrd=0.92,
                extra=[], stage_tag="V3-1",
            )
        for f in range(5):
            add_llm(
                f"v3-latxa-8b-qlora_track3_f{f}",
                "latxa-8b-v3",
                ["track3"], ["track3"], f, epochs=3, lr=1.5e-4, sub_t4=1.0,
                stage_tag="V3-1",
            )

    # ================= STAGE V3-2: Heavy 5-Fold Multilingual + Qwen QLoRA =================
    if stage in ("2", "all"):
        for f in range(5):
            add_enc(
                f"v3-xlmr-large-xnli-pooled_f{f}",
                "joeddav/xlm-roberta-large-xnli",
                TRACKS, TRACKS, f, epochs=3, lr=1.2e-5, llrd=0.92,
                extra=[], stage_tag="V3-2",
            )
        for f in range(5):
            add_enc(
                f"v3-bge-m3-pooled_f{f}",
                "BAAI/bge-reranker-v2-m3",
                TRACKS, TRACKS, f, epochs=3, lr=1.5e-5, llrd=0.92,
                extra=["--lang_prefix"], stage_tag="V3-2",
            )
        # Native Qwen2.5-3B: tracks 1-3 train & eval (f0 already done; skips ~12 min/fold unseen Track 4 eval)
        for f in range(5):
            add_llm(
                f"v3-qwen-qlora-pooled_f{f}",
                "qwen-llm-v3",
                ["track1", "track2", "track3"], ["track1", "track2", "track3"], f, epochs=1, lr=2e-4, sub_t4=1.0,
                stage_tag="V3-2", eval_bs=32,
            )
        # EN-pivot Qwen2.5-3B: tracks 1-3 EN-pivoted train, ALL 4 tracks eval (eval_bs=16 avoids Track 4 WDDM paging!)
        en_piv_args = ["--en_pivot", "--mt_model", mt_model, "--mt_track_weight", "0.5"]
        for f in range(5):
            add_llm(
                f"v3-enpivot-qwen-qlora_f{f}",
                "qwen-llm-v3",
                ["track1", "track2", "track3"], TRACKS, f, epochs=1, lr=2e-4, sub_t4=1.0,
                stage_tag="V3-2", eval_bs=16, extra=en_piv_args,
            )

    return jobs


def summarize_run(run_name: str) -> dict | None:
    d = RESULTS / "runs" / run_name
    tl = d / "train_log.json"
    sv2 = d / "scores_v2.json"
    if not tl.exists():
        return None
    tj = json.loads(tl.read_text(encoding="utf-8"))
    info = {
        "run_name": run_name,
        "status": "OK",
        "best_epoch": tj.get("best_epoch", "-"),
        "peak_vram_gb": tj.get("peak_vram_gb", "-"),
        "elapsed_s": tj.get("elapsed_s", 0),
    }
    if sv2.exists():
        dev = json.loads(sv2.read_text(encoding="utf-8")).get("dev", {})
        ts = sorted(dev.keys())
        if ts:
            info["ind"] = f"{100*np.mean([dev[t]['indep']['weighted_f1'] for t in ts]):.1f}/{100*np.mean([dev[t]['indep']['soft_cons'] for t in ts]):.1f}/{100*np.mean([dev[t]['indep']['hard_cons'] for t in ts]):.1f}"
            info["ss"] = f"{100*np.mean([dev[t]['selfswap']['weighted_f1'] for t in ts]):.1f}/{100*np.mean([dev[t]['selfswap']['soft_cons'] for t in ts]):.1f}/{100*np.mean([dev[t]['selfswap']['hard_cons'] for t in ts]):.1f}"
    return info


def write_status(recs: list[dict], total: int) -> None:
    lines = [
        "# DiCo-NLI v3 Pipeline Status",
        "",
        f"Updated: {time.strftime('%Y-%m-%d %H:%M:%S')} | Completed: {len(recs)} / {total}",
        "",
        "| Run | Stage | Status | Best Ep | VRAM (GB) | Time (s) | Dev indep (F1/S/H) | Dev selfswap (F1/S/H) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in recs:
        lines.append(
            f"| `{r['run_name']}` | {r.get('stage','-')} | {r['status']} | {r.get('best_epoch','-')} | "
            f"{r.get('peak_vram_gb','-')} | {r.get('elapsed_s','-')} | {r.get('ind','-')} | {r.get('ss','-')} |"
        )
    (RESULTS / "pipeline_v3_status.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["1", "2", "all"], default="1")
    p.add_argument("--only_substr", default="")
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()

    sv3 = json.loads((RESULTS / "smoke_test_v3.json").read_text(encoding="utf-8"))
    sv2 = json.loads((RESULTS / "smoke_test.json").read_text(encoding="utf-8")) if (RESULTS / "smoke_test.json").exists() else {}
    jobs = build_jobs(sv3, sv2, args.stage)
    if args.only_substr:
        jobs = [j for j in jobs if args.only_substr in j["run_name"]]

    print(f"[pipeline_v3] stage={args.stage} total_jobs={len(jobs)}", flush=True)
    if args.dry_run:
        for i, j in enumerate(jobs, 1):
            print(f"  {i:2d}. [{j['stage']}] {j['run_name']}")
        return

    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONUTF8"] = "1"
    env["HF_HOME"] = r"D:\SemEval\hf_cache"
    env["HUGGINGFACE_HUB_CACHE"] = r"D:\SemEval\hf_cache\hub"
    (RESULTS / "logs").mkdir(parents=True, exist_ok=True)

    recs, fails = [], []
    t0_all = time.time()
    for idx, job in enumerate(jobs, 1):
        rn = job["run_name"]
        ex = summarize_run(rn)
        if ex is not None:
            ex["stage"] = job["stage"]
            recs.append(ex)
            print(f"[pipeline_v3] ({idx}/{len(jobs)}) SKIP {rn}", flush=True)
            write_status(recs, len(jobs))
            continue

        log_p = RESULTS / "logs" / f"{rn}.log"
        ok = False
        for att in (1, 2):
            print(f"[pipeline_v3] ({idx}/{len(jobs)}) START {rn} (attempt {att}) ...", flush=True)
            t0 = time.time()
            with open(log_p, "w", encoding="utf-8") as lf:
                proc = subprocess.run(job["cmd"], cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
            if proc.returncode == 0 and summarize_run(rn) is not None:
                info = summarize_run(rn)
                assert info is not None
                info["stage"] = job["stage"]
                recs.append(info)
                print(f"[pipeline_v3] ({idx}/{len(jobs)}) DONE {rn} in {time.time()-t0:.0f}s | ind={info.get('ind')} ss={info.get('ss')}", flush=True)
                ok = True
                break
            tail = "\n".join(log_p.read_text(encoding="utf-8", errors="replace").splitlines()[-10:]) if log_p.exists() else ""
            print(f"[pipeline_v3] FAIL {rn} (att {att}, rc={proc.returncode}):\n{tail}", flush=True)
            time.sleep(3)
        if not ok:
            fails.append(rn)
            recs.append({"run_name": rn, "stage": job["stage"], "status": "FAIL", "elapsed_s": 0})
        write_status(recs, len(jobs))

    print(f"\n[pipeline_v3] FINISHED stage={args.stage} in {(time.time()-t0_all)/60:.1f} min | ok={len(jobs)-len(fails)} fail={len(fails)} {fails}", flush=True)


if __name__ == "__main__":
    main()
