"""Upgraded 5-fold encoder trainer (v3) with LLRD, Cosine LR, and optional EN-Pivot MT.

Preserves exact fp32 master weights + bf16 autocast stability proven in v2.
Supports:
- Stratified pair-level 5-fold CV (--fold 0..4 --n_folds 5) shared across all 4 tracks.
- Layer-wise learning rate decay (--llrd 0.92) + Cosine LR schedule.
- Per-instance NLLB English translation pivot (--en_pivot --mt_cache ... --mt_track_weight ...).
- Balanced reversed-NEG augmentation, JS consistency warm-up, multi-task aux heads, label smoothing.
- Writes logp_{val,dev}_<track>.csv, swaplogp_{val,dev}_<track>.csv, scores_v2.json, and atomic train_log.json.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", r"D:\SemEval\hf_cache")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", r"D:\SemEval\hf_cache\hub")

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoConfig, get_cosine_schedule_with_warmup

from dico.common import (
    L2I,
    NEG,
    REV_PERM,
    RESULTS,
    ROOT,
    TRACKS,
    decode,
    decode_selfswap,
    load_rows_fold,
    score,
    swap_rows,
    write_logp,
)
from mt_pivot import DEFAULT_CACHE_PATH, DEFAULT_MT_MODEL, apply_mt_pivot, load_mt_cache
from train_v2 import (
    DiCoAuxHeads,
    EQ,
    add_reversed_neg_rows,
    autocast_ctx,
    build_model_and_tokenizer,
    compute_consistency_loss,
    encode_batch,
    make_macro_batches,
    pooled_hidden,
    predict_logp_v2,
    set_seed,
)

LAYER_RE = re.compile(r"\.(?:layer|layers)\.(\d+)\.")


def build_llrd_param_groups(model, aux_heads, base_lr: float, llrd: float, wd: float) -> list[dict]:
    no_decay = ("bias", "LayerNorm.weight", "layernorm", "layer_norm")
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if aux_heads is not None:
        named += [(f"aux.{n}", p) for n, p in aux_heads.named_parameters() if p.requires_grad]

    if llrd >= 0.9999:
        return [
            {"params": [p for n, p in named if not any(k in n for k in no_decay)], "lr": base_lr, "weight_decay": wd},
            {"params": [p for n, p in named if any(k in n for k in no_decay)], "lr": base_lr, "weight_decay": 0.0},
        ]

    # Detect maximum layer index
    layer_idxs = [int(m.group(1)) for n, _ in named if (m := LAYER_RE.search(n))]
    max_layer = max(layer_idxs) if layer_idxs else 0

    buckets: dict[tuple[float, float], list] = {}
    for n, p in named:
        m = LAYER_RE.search(n)
        if any(k in n for k in ("classifier", "pooler", "aux.", "score")):
            scale = 1.0
        elif m is not None:
            depth = max_layer - int(m.group(1)) + 1
            scale = llrd**depth
        elif "embeddings" in n:
            scale = llrd ** (max_layer + 2)
        else:
            scale = 1.0
        param_wd = 0.0 if any(k in n for k in no_decay) else wd
        key = (round(base_lr * scale, 12), param_wd)
        buckets.setdefault(key, []).append(p)

    return [{"params": ps, "lr": lr_v, "weight_decay": wd_v} for (lr_v, wd_v), ps in sorted(buckets.items())]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--train_tracks", nargs="+", required=True, choices=TRACKS)
    p.add_argument("--eval_tracks", nargs="+", default=None, choices=TRACKS)
    p.add_argument("--run_name", required=True)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--n_folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=1.5e-5)
    p.add_argument("--llrd", type=float, default=0.92)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--micro_bs", type=int, default=8)
    p.add_argument("--max_len", type=int, default=64)
    p.add_argument("--warmup", type=float, default=0.1)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--grad_ckpt", action="store_true")
    p.add_argument("--aug_neg_weight", type=float, default=0.35)
    p.add_argument("--cons_lambda", type=float, default=0.25)
    p.add_argument("--cons_type", choices=["js", "kl"], default="js")
    p.add_argument("--cons_warmup_epochs", type=int, default=1)
    p.add_argument("--aux_weight", type=float, default=0.15)
    p.add_argument("--label_smoothing", type=float, default=0.05)
    p.add_argument("--lang_prefix", action="store_true")
    p.add_argument("--en_pivot", action="store_true")
    p.add_argument("--mt_cache", default=str(DEFAULT_CACHE_PATH))
    p.add_argument("--mt_model", default=DEFAULT_MT_MODEL)
    p.add_argument("--mt_track_weight", type=float, default=0.5)
    p.add_argument("--select_metric", choices=["f1_hard", "f1"], default="f1_hard")
    p.add_argument("--eval_bs", type=int, default=128)
    p.add_argument("--save_model", action="store_true")
    p.add_argument("--save_dtype", choices=["bf16", "fp32"], default="bf16")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    eval_tracks = sorted(set(args.eval_tracks or args.train_tracks) | set(args.train_tracks))
    set_seed(args.seed + args.fold)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    out_dir = RESULTS / "runs" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2) + "\n", encoding="utf-8")

    mt_cache = load_mt_cache(Path(args.mt_cache)) if args.en_pivot else {}
    if args.en_pivot and not mt_cache:
        raise FileNotFoundError(f"EN-pivot requested but MT cache is empty/missing: {args.mt_cache}")

    # Build fit rows with optional track weighting for EN-pivot
    raw_fit: list[dict] = []
    raw_tweights: list[float] = []
    for t in args.train_tracks:
        trows = load_rows_fold("train", t, "fit", fold=args.fold, n_folds=args.n_folds, seed=args.seed)
        if args.en_pivot:
            trows = apply_mt_pivot(trows, mt_cache)
            if t == "track1":
                tw = 1.0
            elif t in ("track2", "track3"):
                tw = float(args.mt_track_weight)
            else:
                tw = 0.5 * float(args.mt_track_weight)
        else:
            tw = 1.0
        raw_fit.extend(trows)
        raw_tweights.extend([tw] * len(trows))

    # Add reversed NEG augmentation preserving parent track weight
    fit = list(raw_fit)
    fit_weights = list(raw_tweights)
    if args.aug_neg_weight > 0.0:
        for r, tw in zip(raw_fit, raw_tweights):
            if r["label"] == "NEGATIVE_OTHER":
                aug = dict(r)
                aug["text1"], aug["text2"] = r["text2"], r["text1"]
                aug["text1_lang"], aug["text2_lang"] = r["text2_lang"], r["text1_lang"]
                aug["instance_id"] = f"{r['instance_id']}__augrev"
                fit.append(aug)
                fit_weights.append(float(args.aug_neg_weight) * tw)

    val: dict[str, list[dict]] = {}
    for t in args.train_tracks:
        vrows = load_rows_fold("train", t, "val", fold=args.fold, n_folds=args.n_folds, seed=args.seed)
        if args.en_pivot:
            vrows = apply_mt_pivot(vrows, mt_cache)
        val[t] = vrows

    y_fit = torch.tensor([L2I[r["label"]] for r in fit], dtype=torch.long)
    w_fit = torch.tensor(fit_weights, dtype=torch.float32)
    rev_perm = torch.tensor(REV_PERM, device=device)

    model, tok, is_causal = build_model_and_tokenizer(
        args.model,
        device=device,
        precision="fp32",
        grad_ckpt=args.grad_ckpt,
        train_embeddings=False,
        use_lora=False,
        lora_r=16,
        lora_alpha=32,
        load_in_4bit=False,
    )

    aux_heads = None
    if args.aux_weight > 0.0:
        cfg = AutoConfig.from_pretrained(args.model)
        hs = getattr(cfg, "hidden_size", getattr(cfg, "d_model", 768))
        aux_heads = DiCoAuxHeads(hs).to(device=device, dtype=torch.float32)

    rng = random.Random(args.seed + args.fold * 100)
    all_epoch_batches = [make_macro_batches(fit, args.bs, args.micro_bs, rng) for _ in range(args.epochs)]
    total_steps = sum(len(ep_b) for ep_b in all_epoch_batches)

    param_groups = build_llrd_param_groups(model, aux_heads, args.lr, args.llrd, args.wd)
    named_params = [p for g in param_groups for p in g["params"]]
    opt = torch.optim.AdamW(param_groups, lr=args.lr)
    sched = get_cosine_schedule_with_warmup(opt, int(args.warmup * total_steps), total_steps)

    best_score = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    log: list[dict] = []
    t0 = time.time()

    print(
        f"[train_v3] run={args.run_name} fold={args.fold}/{args.n_folds} model={args.model} "
        f"en_pivot={args.en_pivot} llrd={args.llrd} fit={len(fit)} steps={total_steps} "
        f"cons={args.cons_type}:{args.cons_lambda}(w{args.cons_warmup_epochs}) aux={args.aux_weight} aug_neg={args.aug_neg_weight}",
        flush=True,
    )

    model.train()
    if aux_heads is not None:
        aux_heads.train()

    for epoch_idx, macro_batches in enumerate(all_epoch_batches, start=1):
        ce_sum = cons_sum = aux_sum = 0.0
        n_micro = 0
        active_cons = args.cons_lambda if epoch_idx > args.cons_warmup_epochs else 0.0
        opt.zero_grad(set_to_none=True)

        for macro in macro_batches:
            macro_w_sum = max(sum(float(w_fit[idxs].sum().item()) for idxs, _ in macro), 1e-8)
            macro_n = max(sum(len(idxs) for idxs, _ in macro), 1)
            for idxs, pairs in macro:
                enc = encode_batch(tok, fit, idxs, args.max_len, device, is_causal, args.lang_prefix)
                targets = y_fit[idxs].to(device)
                sw = w_fit[idxs].to(device)
                mb_w_frac = float(sw.sum().item()) / macro_w_sum
                mb_n_frac = float(len(idxs)) / macro_n

                with autocast_ctx(device, args.precision):
                    out = model(**enc, output_hidden_states=(aux_heads is not None))
                    logits = out.logits.float()
                    ce_vec = F.cross_entropy(logits, targets, reduction="none", label_smoothing=args.label_smoothing)
                    ce_loss = (ce_vec * sw).sum() / sw.sum().clamp(min=1e-8)
                    loss = ce_loss * mb_w_frac

                    cons_val = 0.0
                    if active_cons > 0.0 and pairs:
                        cons_loss = compute_consistency_loss(logits, pairs, sw, rev_perm, args.cons_type)
                        loss = loss + active_cons * cons_loss * mb_n_frac
                        cons_val = float(cons_loss.item())

                    aux_val = 0.0
                    if aux_heads is not None:
                        pooled = pooled_hidden(out.hidden_states[-1].float(), enc["attention_mask"], is_causal)
                        rev_logit, eq_logit = aux_heads(pooled)
                        is_rev = (targets != NEG).float()
                        rev_bce = (F.binary_cross_entropy_with_logits(rev_logit, is_rev, reduction="none") * sw).sum() / sw.sum().clamp(min=1e-8)
                        eq_mask = targets != NEG
                        if eq_mask.any():
                            is_eq = (targets[eq_mask] == EQ).float()
                            eq_bce = F.binary_cross_entropy_with_logits(eq_logit[eq_mask], is_eq)
                            aux_loss = 0.5 * (rev_bce + eq_bce)
                        else:
                            aux_loss = rev_bce
                        loss = loss + args.aux_weight * aux_loss * mb_w_frac
                        aux_val = float(aux_loss.item())

                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at epoch {epoch_idx} in {args.run_name}: {loss.item()}")
                loss.backward()
                ce_sum += float(ce_loss.item())
                cons_sum += cons_val
                aux_sum += aux_val
                n_micro += 1

            torch.nn.utils.clip_grad_norm_(named_params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)

        val_scores = {}
        for t, rows in val.items():
            lp = predict_logp_v2(model, tok, rows, args.max_len, device, is_causal, args.lang_prefix, args.precision, args.eval_bs)
            preds = decode(rows, lp, "indep")
            val_scores[t] = {k: v for k, v in score("train", t, preds).items() if k != "confusion"}
        mean_f1 = float(np.mean([s["weighted_f1"] for s in val_scores.values()]))
        mean_hc = float(np.mean([s["hard_cons"] for s in val_scores.values()]))
        sel_val = mean_f1 if args.select_metric == "f1" else 0.5 * (mean_f1 + mean_hc)
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
        entry = {
            "epoch": epoch_idx,
            "ce": ce_sum / max(n_micro, 1),
            "cons": cons_sum / max(n_micro, 1),
            "aux": aux_sum / max(n_micro, 1),
            "val_mean_weighted_f1": mean_f1,
            "val_mean_hard_cons": mean_hc,
            "val_select_score": sel_val,
            "peak_vram_gb": round(peak_gb, 2),
            "val": val_scores,
            "elapsed_s": round(time.time() - t0, 1),
        }
        log.append(entry)
        print(json.dumps({k: v for k, v in entry.items() if k != "val"}), flush=True)
        if sel_val > best_score:
            best_score = sel_val
            best_epoch = epoch_idx
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    del best_state

    if args.save_model:
        model_dir = ROOT / "models" / args.run_name
        if model_dir.exists():
            shutil.rmtree(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        save_m = model.to(torch.bfloat16) if (args.save_dtype == "bf16" and device.type == "cuda") else model
        save_m.save_pretrained(str(model_dir), safe_serialization=True)
        tok.save_pretrained(str(model_dir))
        meta = {
            "mode": "encoder",
            "base_model": args.model,
            "is_causal": False,
            "is_peft": False,
            "load_in_4bit": False,
            "lang_prefix": args.lang_prefix,
            "en_pivot": args.en_pivot,
            "mt_model": args.mt_model if args.en_pivot else None,
            "max_len": args.max_len,
            "precision": args.save_dtype,
            "fold": args.fold,
            "n_folds": args.n_folds,
        }
        (model_dir / "dico_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    # Dump OOF val + dev logp and swaplogp for all evaluated tracks
    scores_v2: dict = {"val": {}, "dev": {}}
    for t in eval_tracks:
        for split_label, split_name, part in [("val", "train", "val"), ("dev", "dev", "all")]:
            orig_rows = load_rows_fold(split_name, t, part, fold=args.fold, n_folds=args.n_folds, seed=args.seed)
            rows = apply_mt_pivot(orig_rows, mt_cache) if args.en_pivot else orig_rows
            srows = swap_rows(rows)
            lp = predict_logp_v2(model, tok, rows, args.max_len, device, False, args.lang_prefix, args.precision, args.eval_bs)
            slp = predict_logp_v2(model, tok, srows, args.max_len, device, False, args.lang_prefix, args.precision, args.eval_bs)
            write_logp(out_dir / f"logp_{split_label}_{t}.csv", orig_rows, lp)
            write_logp(out_dir / f"swaplogp_{split_label}_{t}.csv", orig_rows, slp)
            scores_v2[split_label][t] = {
                "indep": {k: v for k, v in score(split_name, t, decode(orig_rows, lp, "indep")).items() if k != "confusion"},
                "selfswap": {k: v for k, v in score(split_name, t, decode_selfswap(orig_rows, lp, slp)).items() if k != "confusion"},
                "joint": {k: v for k, v in score(split_name, t, decode(orig_rows, lp, "joint")).items() if k != "confusion"},
            }

    (out_dir / "scores_v2.json").write_text(json.dumps(scores_v2, indent=2) + "\n", encoding="utf-8")
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
    elapsed = round(time.time() - t0, 1)
    (out_dir / "train_log.json").write_text(
        json.dumps(
            {
                "best_epoch": best_epoch,
                "best_select_score": best_score,
                "select_metric": args.select_metric,
                "peak_vram_gb": round(peak_gb, 2),
                "elapsed_s": elapsed,
                "fold": args.fold,
                "n_folds": args.n_folds,
                "epochs": log,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    df1 = np.mean([scores_v2["dev"][t]["indep"]["weighted_f1"] for t in eval_tracks]) * 100
    dhc = np.mean([scores_v2["dev"][t]["indep"]["hard_cons"] for t in eval_tracks]) * 100
    sf1 = np.mean([scores_v2["dev"][t]["selfswap"]["weighted_f1"] for t in eval_tracks]) * 100
    shc = np.mean([scores_v2["dev"][t]["selfswap"]["hard_cons"] for t in eval_tracks]) * 100
    print(f"done: {args.run_name} ep={best_epoch} dev_ind={df1:.1f}/{dhc:.1f} dev_ss={sf1:.1f}/{shc:.1f} peak={peak_gb:.2f}GB {elapsed}s", flush=True)


if __name__ == "__main__":
    main()
