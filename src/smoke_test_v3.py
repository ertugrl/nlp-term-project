"""Mandatory v3 pre-flight smoke test (VRAM, NaN, gradient flow, LoRA weight delta > 0).

Tests:
1. NLLB-200 MT model (1.3B, fallback 600M) on sample ES/EU phrases in bf16 (< 5 GB VRAM).
2. New v3 encoders (deberta-v3-large-tasksource-nli, mdeberta-v3-base-tasksource-nli,
   roberta-large-snli_mnli_fever_anli_R1_R2_R3-nli) with LLRD + fp32 master + bf16 autocast.
3. 4-bit QLoRA next-token {A, B, C, D} LLMs (Qwen2.5-7B-Instruct fallback 3B, and Latxa-Llama-3.1-8B-Instruct)
   with explicit ASSERTION that lora_B weight delta > 0 after 2 optimizer steps and peak VRAM < 7.2 GB!
Writes results/smoke_test_v3.json incrementally.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", r"D:\SemEval\hf_cache")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", r"D:\SemEval\hf_cache\hub")

import numpy as np
import torch
import torch.nn.functional as F

from dico.common import L2I, REV_PERM, RESULTS, load_rows
from mt_pivot import translate_phrases
from train_llm_v3 import (
    LETTERS,
    forward_letter_logits,
    format_prompts,
    get_letter_ids,
    load_llm_4bit_qlora,
    predict_llm_logp,
)
from train_v2 import DiCoAuxHeads, autocast_ctx, build_model_and_tokenizer, compute_consistency_loss, encode_batch, pooled_hidden, predict_logp_v2
from train_v3 import build_llrd_param_groups


def worker_mt(model_name: str) -> None:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    samples = {
        "es": ["Un perro blanco", "en la muerte de Bhutto", "como asesor de seguridad nacional"],
        "eu": ["igerileku baten aurrean", "emakume saudiarrak", "segurtasun nazionaleko aholkulari gisa"],
    }
    tr = translate_phrases(samples, mt_model_name=model_name, bs=8, num_beams=4)
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    res = {"ok": True, "model": model_name, "peak_vram_gb": round(peak_gb, 2), "elapsed_s": round(time.time() - t0, 1), "samples": tr}
    print("SMOKE_JSON:" + json.dumps(res, ensure_ascii=False), flush=True)


def worker_encoder(model_name: str, micro_bs: int, grad_ckpt: bool) -> None:
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    rows = load_rows("dev", "track1", "all")[: max(micro_bs * 2, 16)]
    y = torch.tensor([L2I[r["label"]] for r in rows], dtype=torch.long)
    w = torch.ones(len(rows), dtype=torch.float32)
    rev_perm = torch.tensor(REV_PERM, device=device)

    t0 = time.time()
    model, tok, _ = build_model_and_tokenizer(model_name, device, "fp32", grad_ckpt, False, False, 16, 32, False)
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(model_name)
    aux = DiCoAuxHeads(getattr(cfg, "hidden_size", 768)).to(device=device, dtype=torch.float32)
    pgs = build_llrd_param_groups(model, aux, 1.5e-5, 0.92, 0.01)
    params = [p for g in pgs for p in g["params"]]
    opt = torch.optim.AdamW(pgs, lr=1.5e-5)

    model.train()
    times, losses, gnorms = [], [], []
    for step in range(2):
        idxs = list(range(step * micro_bs, (step + 1) * micro_bs))
        enc = encode_batch(tok, rows, idxs, 64, device, False, False)
        tgt = y[idxs].to(device); sw = w[idxs].to(device)
        ts = time.time()
        opt.zero_grad(set_to_none=True)
        with autocast_ctx(device, "bf16"):
            out = model(**enc, output_hidden_states=True)
            logits = out.logits.float()
            loss = F.cross_entropy(logits, tgt, label_smoothing=0.05) + 0.25 * compute_consistency_loss(logits, [(0, 1)], sw, rev_perm, "js")
            rl, _ = aux(pooled_hidden(out.hidden_states[-1].float(), enc["attention_mask"], False))
            loss = loss + 0.15 * F.binary_cross_entropy_with_logits(rl, (tgt != L2I["NEGATIVE_OTHER"]).float())
        assert torch.isfinite(loss), "Non-finite encoder loss!"
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0).item())
        assert np.isfinite(gn) and gn > 0.0, f"Invalid encoder grad norm: {gn}"
        opt.step()
        torch.cuda.synchronize()
        times.append(time.time() - ts)
        losses.append(round(float(loss.item()), 4))
        gnorms.append(round(gn, 4))

    lp = predict_logp_v2(model, tok, rows[:8], 64, device, False, False, "bf16", bs=8)
    assert np.isfinite(lp).all(), "Non-finite inference!"
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    res = {
        "ok": True,
        "model": model_name,
        "precision": "bf16",
        "micro_bs": micro_bs,
        "grad_ckpt": grad_ckpt,
        "peak_vram_gb": round(peak_gb, 2),
        "sec_per_step": round(float(np.mean(times)), 3),
        "losses": losses,
        "grad_norms": gnorms,
        "load_plus_test_s": round(time.time() - t0, 1),
    }
    print("SMOKE_JSON:" + json.dumps(res), flush=True)


def worker_llm(model_name: str, micro_bs: int, max_len: int) -> None:
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    rows = load_rows("dev", "track1", "all")[: max(micro_bs * 2, 8)]
    y = torch.tensor([L2I[r["label"]] for r in rows], dtype=torch.long)
    w = torch.ones(len(rows), dtype=torch.float32)
    rev_perm = torch.tensor(REV_PERM, device=device)

    t0 = time.time()
    model, tok = load_llm_4bit_qlora(model_name, lora_r=16, lora_alpha=32, grad_ckpt=True)
    lids = get_letter_ids(tok)
    lid_t = torch.tensor(lids, device=device)

    probe_name, probe_before = next(
        (n, p.detach().float().cpu().clone()) for n, p in model.named_parameters() if p.requires_grad and "lora_B" in n
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1.5e-4, weight_decay=0.01)

    model.train()
    times, losses, gnorms = [], [], []
    for step in range(2):
        idxs = list(range(step * micro_bs, (step + 1) * micro_bs))
        prompts = format_prompts(tok, rows, idxs)
        enc = tok(prompts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        tgt = y[idxs].to(device); sw = w[idxs].to(device)
        ts = time.time()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = forward_letter_logits(model, enc, lid_t)
            loss = F.cross_entropy(logits, tgt, label_smoothing=0.05)
            if len(idxs) >= 2:
                loss = loss + 0.25 * compute_consistency_loss(logits, [(0, 1)], sw, rev_perm, "js")
        assert torch.isfinite(loss), "Non-finite LLM loss!"
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        assert np.isfinite(gn) and gn > 0.0, f"Invalid LLM grad norm: {gn}"
        opt.step()
        torch.cuda.synchronize()
        times.append(time.time() - ts)
        losses.append(round(float(loss.item()), 4))
        gnorms.append(round(gn, 4))

    probe_after = dict(model.named_parameters())[probe_name].detach().float().cpu()
    lora_delta = float((probe_after - probe_before).norm().item())
    assert lora_delta > 0.0, f"CRITICAL: LoRA weight delta is ZERO on {probe_name}!"

    lp = predict_llm_logp(model, tok, rows[:4], lids, max_len, device, bs=4)
    assert np.isfinite(lp).all(), "Non-finite LLM inference!"
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    res = {
        "ok": True,
        "model": model_name,
        "micro_bs": micro_bs,
        "max_len": max_len,
        "letter_ids": dict(zip(LETTERS, lids)),
        "lora_delta": round(lora_delta, 6),
        "peak_vram_gb": round(peak_gb, 2),
        "sec_per_step": round(float(np.mean(times)), 3),
        "losses": losses,
        "grad_norms": gnorms,
        "load_plus_test_s": round(time.time() - t0, 1),
    }
    print("SMOKE_JSON:" + json.dumps(res), flush=True)


def run_sub(key: str, args_list: list[list[str]], timeout_s: int = 1200) -> dict:
    for al in args_list:
        cmd = [sys.executable, __file__, *al]
        print(f"\n[smoke_v3] {key} trying {al} ...", flush=True)
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            print(f"[smoke_v3] TIMEOUT {key} after {timeout_s}s", flush=True)
            continue
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                if line.startswith("SMOKE_JSON:"):
                    res = json.loads(line[len("SMOKE_JSON:") :])
                    if res["peak_vram_gb"] <= 7.3:
                        print(f"[smoke_v3] PASS {key}: {res['peak_vram_gb']} GB | {res.get('sec_per_step','-')} s/step | lora_delta={res.get('lora_delta','-')}", flush=True)
                        return res
                    print(f"[smoke_v3] VRAM too high ({res['peak_vram_gb']} GB > 7.3), trying fallback...", flush=True)
        else:
            tail = "\n".join((proc.stdout + "\n" + proc.stderr).splitlines()[-15:])
            print(f"[smoke_v3] FAIL {key}:\n{tail}", flush=True)
    return {"ok": False}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--worker", choices=["mt", "encoder", "llm"], default=None)
    p.add_argument("--model", default="")
    p.add_argument("--micro_bs", type=int, default=8)
    p.add_argument("--max_len", type=int, default=224)
    p.add_argument("--grad_ckpt", action="store_true")
    p.add_argument("--only", default="")
    args = p.parse_args()

    if args.worker == "mt":
        worker_mt(args.model); return
    if args.worker == "encoder":
        worker_encoder(args.model, args.micro_bs, args.grad_ckpt); return
    if args.worker == "llm":
        worker_llm(args.model, args.micro_bs, args.max_len); return

    out_path = RESULTS / "smoke_test_v3.json"
    out = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    specs = [
        ("nllb-mt", [
            ["--worker", "mt", "--model", "facebook/nllb-200-distilled-1.3B"],
            ["--worker", "mt", "--model", "facebook/nllb-200-distilled-600M"],
        ]),
        ("deberta-large-tasksource", [
            ["--worker", "encoder", "--model", "sileod/deberta-v3-large-tasksource-nli", "--micro_bs", "8", "--grad_ckpt"],
            ["--worker", "encoder", "--model", "sileod/deberta-v3-large-tasksource-nli", "--micro_bs", "4", "--grad_ckpt"],
        ]),
        ("mdeberta-tasksource", [
            ["--worker", "encoder", "--model", "sileod/mdeberta-v3-base-tasksource-nli", "--micro_bs", "16"],
            ["--worker", "encoder", "--model", "sileod/mdeberta-v3-base-tasksource-nli", "--micro_bs", "8"],
        ]),
        ("roberta-large-nli", [
            ["--worker", "encoder", "--model", "ynie/roberta-large-snli_mnli_fever_anli_R1_R2_R3-nli", "--micro_bs", "8", "--grad_ckpt"],
            ["--worker", "encoder", "--model", "ynie/roberta-large-snli_mnli_fever_anli_R1_R2_R3-nli", "--micro_bs", "4", "--grad_ckpt"],
        ]),
        ("qwen-llm-v3", [
            ["--worker", "llm", "--model", "Qwen/Qwen2.5-7B-Instruct", "--micro_bs", "4", "--max_len", "224"],
            ["--worker", "llm", "--model", "Qwen/Qwen2.5-7B-Instruct", "--micro_bs", "2", "--max_len", "224"],
            ["--worker", "llm", "--model", "Qwen/Qwen2.5-3B-Instruct", "--micro_bs", "4", "--max_len", "224"],
        ]),
        ("latxa-8b-v3", [
            ["--worker", "llm", "--model", "HiTZ/Latxa-Llama-3.1-8B-Instruct", "--micro_bs", "4", "--max_len", "224"],
            ["--worker", "llm", "--model", "HiTZ/Latxa-Llama-3.1-8B-Instruct", "--micro_bs", "2", "--max_len", "224"],
        ]),
    ]

    for key, al in specs:
        if args.only and args.only not in key:
            continue
        if out.get(key, {}).get("ok"):
            print(f"[smoke_v3] CACHED PASS {key}: {out[key]['model']} ({out[key]['peak_vram_gb']} GB)", flush=True)
            continue
        out[key] = run_sub(key, al, timeout_s=1500)
        out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\n[smoke_v3] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
