"""Mandatory VRAM / NaN / gradient smoke test for every planned HF model architecture.

Runs in isolated subprocesses per model so CUDA memory measurements are exact and clean.
Writes results/smoke_test.json with verified (precision, micro_bs, grad_ckpt, lora, load_in_4bit, peak_vram_gb, sec_per_step).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from dico.common import L2I, REV_PERM, RESULTS, load_rows_split, swap_rows
from train_v2 import (
    DiCoAuxHeads,
    autocast_ctx,
    build_model_and_tokenizer,
    compute_consistency_loss,
    encode_batch,
    is_causal_model_name,
    pooled_hidden,
    predict_logp_v2,
)


def check_one_worker(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    rows = load_rows_split("train", "track1", "val", "stratified")[: max(args.micro_bs * 2, 16)]
    y = torch.tensor([L2I[r["label"]] for r in rows], dtype=torch.long)
    w = torch.ones(len(rows), dtype=torch.float32)
    rev_perm = torch.tensor(REV_PERM, device=device)

    # Keep fp32 master weights for non-quantized training so AdamW updates never underflow in bf16!
    load_precision = "fp32" if not args.load_in_4bit else args.precision
    t_load = time.time()
    model, tok, is_causal = build_model_and_tokenizer(
        args.model,
        device=device,
        precision=load_precision,
        grad_ckpt=args.grad_ckpt,
        train_embeddings=False,
        use_lora=args.lora,
        lora_r=16,
        lora_alpha=32,
        load_in_4bit=args.load_in_4bit,
    )
    load_s = round(time.time() - t_load, 2)

    aux_heads = None
    if args.aux:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(args.model)
        hs = getattr(cfg, "hidden_size", getattr(cfg, "d_model", 768))
        aux_heads = DiCoAuxHeads(hs).to(device=device, dtype=torch.float32)

    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if aux_heads is not None:
        named += [(f"aux.{n}", p) for n, p in aux_heads.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW([p for _, p in named], lr=1e-5 if not args.lora else 1e-4)
    use_scaler = device.type == "cuda" and args.precision == "fp16" and not args.load_in_4bit
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    model.train()
    step_times = []
    losses = []
    grad_norms = []
    for step in range(2):
        idxs = list(range(step * args.micro_bs, (step + 1) * args.micro_bs))
        pairs = [(0, 1)] if len(idxs) >= 2 else []
        enc = encode_batch(tok, rows, idxs, args.max_len, device, is_causal, False)
        targets = y[idxs].to(device)
        sw = w[idxs].to(device)
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        with autocast_ctx(device, args.precision):
            out = model(**enc, output_hidden_states=(aux_heads is not None))
            logits = out.logits.float()
            assert torch.isfinite(logits).all(), "Non-finite logits!"
            loss = F.cross_entropy(logits, targets, label_smoothing=0.05)
            if pairs:
                loss = loss + 0.15 * compute_consistency_loss(logits, pairs, sw, rev_perm, "js")
            if aux_heads is not None:
                pooled = pooled_hidden(out.hidden_states[-1].float(), enc["attention_mask"], is_causal)
                rl, el = aux_heads(pooled)
                is_rev = (targets != L2I["NEGATIVE_OTHER"]).float()
                loss = loss + 0.15 * F.binary_cross_entropy_with_logits(rl, is_rev)
        assert torch.isfinite(loss), f"Non-finite loss: {loss.item()}"
        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = float(torch.nn.utils.clip_grad_norm_([p for _, p in named], 1.0).item())
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_([p for _, p in named], 1.0).item())
            opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        step_times.append(time.time() - t0)
        losses.append(float(loss.item()))
        grad_norms.append(gn)
        assert np.isfinite(gn) and gn > 0.0, f"Invalid grad norm: {gn}"

    # Verify inference (forward + swap)
    lp = predict_logp_v2(model, tok, rows[:8], args.max_len, device, is_causal, False, args.precision, bs=8)
    slp = predict_logp_v2(model, tok, swap_rows(rows[:8]), args.max_len, device, is_causal, False, args.precision, bs=8)
    assert np.isfinite(lp).all() and np.isfinite(slp).all(), "Non-finite inference logp!"

    peak_gb = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
    n_trainable = sum(p.numel() for _, p in named)
    res = {
        "ok": True,
        "model": args.model,
        "precision": args.precision,
        "micro_bs": args.micro_bs,
        "grad_ckpt": args.grad_ckpt,
        "max_len": args.max_len,
        "lora": args.lora,
        "load_in_4bit": args.load_in_4bit,
        "aux": args.aux,
        "is_causal": is_causal,
        "trainable_params": n_trainable,
        "peak_vram_gb": round(peak_gb, 2),
        "load_s": load_s,
        "sec_per_step": round(float(np.mean(step_times)), 3),
        "losses": [round(x, 4) for x in losses],
        "grad_norms": [round(x, 4) for x in grad_norms],
    }
    print("SMOKE_JSON:" + json.dumps(res), flush=True)


def run_candidate(key: str, model: str, candidates: list[dict]) -> dict:
    for c in candidates:
        cmd = [
            sys.executable,
            __file__,
            "--worker",
            "--model",
            model,
            "--precision",
            c["precision"],
            "--micro_bs",
            str(c["micro_bs"]),
            "--max_len",
            str(c["max_len"]),
        ]
        if c.get("grad_ckpt"):
            cmd.append("--grad_ckpt")
        if c.get("lora"):
            cmd.append("--lora")
        if c.get("load_in_4bit"):
            cmd.append("--load_in_4bit")
        if c.get("aux"):
            cmd.append("--aux")
        print(f"\n[smoke] {key} ({model}) trying {c} ...", flush=True)
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        except subprocess.TimeoutExpired:
            print(f"[smoke] TIMEOUT {key} attempt {c} after 900s", flush=True)
            continue
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                if line.startswith("SMOKE_JSON:"):
                    res = json.loads(line[len("SMOKE_JSON:") :])
                    if res["peak_vram_gb"] <= 7.2:
                        print(f"[smoke] PASS {key}: {res['peak_vram_gb']} GB, {res['sec_per_step']} s/step, prec={res['precision']}", flush=True)
                        return res
                    else:
                        print(f"[smoke] VRAM too high ({res['peak_vram_gb']} GB > 7.2 GB), trying next fallback...", flush=True)
        else:
            tail = "\n".join((proc.stdout + "\n" + proc.stderr).splitlines()[-15:])
            print(f"[smoke] FAIL {key} attempt {c}:\n{tail}", flush=True)
    return {"ok": False, "model": model}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    p.add_argument("--model", default="")
    p.add_argument("--precision", default="bf16")
    p.add_argument("--micro_bs", type=int, default=8)
    p.add_argument("--max_len", type=int, default=64)
    p.add_argument("--grad_ckpt", action="store_true")
    p.add_argument("--lora", action="store_true")
    p.add_argument("--load_in_4bit", action="store_true")
    p.add_argument("--aux", action="store_true")
    p.add_argument("--has_bnb_4bit", action="store_true")
    args = p.parse_args()

    if args.worker:
        check_one_worker(args)
        return

    has_bnb = args.has_bnb_4bit
    if not has_bnb:
        try:
            import bitsandbytes as bnb  # noqa: F401

            t = torch.nn.Linear(16, 16).cuda()
            _ = t(torch.randn(2, 16, device="cuda"))
            has_bnb = True
        except Exception:
            has_bnb = False

    specs = [
        (
            "mdeberta-xnli",
            "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
            [
                {"precision": "bf16", "micro_bs": 16, "grad_ckpt": False, "max_len": 64, "aux": True},
                {"precision": "fp16", "micro_bs": 16, "grad_ckpt": False, "max_len": 64, "aux": True},
                {"precision": "fp32", "micro_bs": 16, "grad_ckpt": False, "max_len": 64, "aux": True},
            ],
        ),
        (
            "mdeberta",
            "microsoft/mdeberta-v3-base",
            [
                {"precision": "bf16", "micro_bs": 16, "grad_ckpt": False, "max_len": 64, "aux": True},
                {"precision": "fp16", "micro_bs": 16, "grad_ckpt": False, "max_len": 64, "aux": True},
                {"precision": "fp32", "micro_bs": 16, "grad_ckpt": False, "max_len": 64, "aux": True},
            ],
        ),
        (
            "deberta-large-nli",
            "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
            [
                {"precision": "bf16", "micro_bs": 8, "grad_ckpt": True, "max_len": 64, "aux": True},
                {"precision": "bf16", "micro_bs": 4, "grad_ckpt": True, "max_len": 64, "aux": True},
                {"precision": "fp16", "micro_bs": 8, "grad_ckpt": True, "max_len": 64, "aux": True},
                {"precision": "fp16", "micro_bs": 4, "grad_ckpt": True, "max_len": 64, "aux": True},
            ],
        ),
        (
            "bge-m3",
            "BAAI/bge-reranker-v2-m3",
            [
                {"precision": "bf16", "micro_bs": 8, "grad_ckpt": True, "max_len": 64, "aux": True},
                {"precision": "bf16", "micro_bs": 4, "grad_ckpt": True, "max_len": 64, "aux": True},
                {"precision": "fp16", "micro_bs": 8, "grad_ckpt": True, "max_len": 64, "aux": True},
            ],
        ),
        (
            "xlmr-large-xnli",
            "joeddav/xlm-roberta-large-xnli",
            [
                {"precision": "bf16", "micro_bs": 8, "grad_ckpt": True, "max_len": 64, "aux": True},
                {"precision": "bf16", "micro_bs": 4, "grad_ckpt": True, "max_len": 64, "aux": True},
                {"precision": "fp16", "micro_bs": 8, "grad_ckpt": True, "max_len": 64, "aux": True},
            ],
        ),
        (
            "beto-es-xnli",
            "Recognai/bert-base-spanish-wwm-cased-xnli",
            [
                {"precision": "bf16", "micro_bs": 16, "grad_ckpt": False, "max_len": 64, "aux": True},
                {"precision": "fp16", "micro_bs": 16, "grad_ckpt": False, "max_len": 64, "aux": True},
                {"precision": "fp32", "micro_bs": 16, "grad_ckpt": False, "max_len": 64, "aux": True},
            ],
        ),
        (
            "roberta-eus-large",
            "ixa-ehu/roberta-eus-euscrawl-large-cased",
            [
                {"precision": "bf16", "micro_bs": 8, "grad_ckpt": True, "max_len": 64, "aux": True},
                {"precision": "bf16", "micro_bs": 4, "grad_ckpt": True, "max_len": 64, "aux": True},
                {"precision": "fp16", "micro_bs": 8, "grad_ckpt": True, "max_len": 64, "aux": True},
            ],
        ),
    ]

    if has_bnb:
        specs.append(
            (
                "qwen-llm",
                "Qwen/Qwen2.5-3B-Instruct",
                [
                    {"precision": "bf16", "micro_bs": 4, "grad_ckpt": True, "max_len": 96, "lora": True, "load_in_4bit": True, "aux": False},
                    {"precision": "bf16", "micro_bs": 2, "grad_ckpt": True, "max_len": 96, "lora": True, "load_in_4bit": True, "aux": False},
                ],
            )
        )
    else:
        specs.append(
            (
                "qwen-llm",
                "Qwen/Qwen2.5-1.5B-Instruct",
                [
                    {"precision": "bf16", "micro_bs": 4, "grad_ckpt": True, "max_len": 96, "lora": True, "load_in_4bit": False, "aux": False},
                    {"precision": "bf16", "micro_bs": 2, "grad_ckpt": True, "max_len": 96, "lora": True, "load_in_4bit": False, "aux": False},
                ],
            )
        )

    out_path = RESULTS / "smoke_test.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out: dict = {"has_bnb_4bit": has_bnb, "models": {}}
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            out["models"].update(prev.get("models", {}))
        except Exception:
            pass
    for key, model, cands in specs:
        if out["models"].get(key, {}).get("ok") and out["models"][key].get("model") == model:
            print(f"[smoke] CACHED PASS {key}: {out['models'][key]['peak_vram_gb']} GB", flush=True)
            continue
        out["models"][key] = run_candidate(key, model, cands)
        out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    # Also test Qwen2.5-1.5B fallback if Qwen2.5-3B 4-bit failed
    if not out["models"]["qwen-llm"].get("ok") and out["models"]["qwen-llm"]["model"] != "Qwen/Qwen2.5-1.5B-Instruct":
        out["models"]["qwen-llm"] = run_candidate(
            "qwen-llm",
            "Qwen/Qwen2.5-1.5B-Instruct",
            [
                {"precision": "bf16", "micro_bs": 4, "grad_ckpt": True, "max_len": 96, "lora": True, "load_in_4bit": False, "aux": False},
                {"precision": "bf16", "micro_bs": 2, "grad_ckpt": True, "max_len": 96, "lora": True, "load_in_4bit": False, "aux": False},
            ],
        )

    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\n[smoke] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
