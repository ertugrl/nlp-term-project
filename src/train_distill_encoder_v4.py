"""5-Fold clean-MT and self-swap->indep Self-Distilled encoder trainer for DiCo-NLI (v4).

Supports both:
- Clean-MT v2 encoder refresh (e.g., DeBERTa-v3-large-NLI on nllb33b_clean_to_en.json, distill_alpha=0.0)
- Self-distillation student training (--teacher_oof_dir, --distill_alpha=0.5, --distill_temp=1.5),
  transferring the strictly train-OOF teacher ensemble self-swap probabilities into single-pass
  indep inference with zero dev leakage and full Rule-1 compliance.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import time
from pathlib import Path

if os.name == "nt":
    os.environ.setdefault("HF_HOME", r"D:\SemEval\hf_cache")
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", r"D:\SemEval\hf_cache\hub")

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from dico.common import (
    L2I,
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
from mt_pivot import apply_mt_pivot, load_mt_cache
from mt_pivot_v4 import DEFAULT_MT_V4_CACHE, DEFAULT_MT_V4_MODEL
from train_llm_v4 import load_teacher_oof_map
from train_v2 import (
    autocast_ctx,
    compute_consistency_loss,
    encode_batch,
    make_macro_batches,
    predict_logp_v2,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--train_tracks", nargs="+", required=True, choices=TRACKS)
    p.add_argument("--eval_tracks", nargs="+", default=None, choices=TRACKS)
    p.add_argument("--run_name", required=True)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--n_folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=1.5e-5)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--micro_bs", type=int, default=16)
    p.add_argument("--max_len", type=int, default=96)
    p.add_argument("--warmup", type=float, default=0.1)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--grad_ckpt", action="store_true")
    p.add_argument("--freeze_embeddings", action="store_true")
    p.add_argument("--aug_neg_weight", type=float, default=0.35)
    p.add_argument("--cons_lambda", type=float, default=0.25)
    p.add_argument("--cons_warmup_epochs", type=int, default=1)
    p.add_argument("--label_smoothing", type=float, default=0.05)
    p.add_argument("--lang_prefix", action="store_true")
    p.add_argument("--en_pivot", action="store_true")
    p.add_argument("--mt_cache", default=str(DEFAULT_MT_V4_CACHE))
    p.add_argument("--mt_model", default=DEFAULT_MT_V4_MODEL)
    p.add_argument("--mt_track_weight", type=float, default=0.5)
    p.add_argument("--teacher_oof_dir", default=None)
    p.add_argument("--distill_alpha", type=float, default=0.0)
    p.add_argument("--distill_temp", type=float, default=1.5)
    p.add_argument("--eval_bs", type=int, default=128)
    p.add_argument("--runs_root", default=str(RESULTS / "runs"))
    p.add_argument("--models_root", default=str(ROOT / "models"))
    p.add_argument("--save_model", action="store_true")
    p.add_argument("--skip_existing", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.runs_root) / args.run_name
    if args.skip_existing and (out_dir / "train_log.json").exists():
        print(f"[train_enc_v4] SKIP existing completed run: {out_dir}", flush=True)
        return

    eval_tracks = sorted(set(args.eval_tracks or args.train_tracks) | set(args.train_tracks))
    set_seed(args.seed + args.fold)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2) + "\n", encoding="utf-8")

    mt_cache_path = Path(args.mt_cache)
    mt_cache = load_mt_cache(mt_cache_path) if args.en_pivot else {}
    if args.en_pivot and not mt_cache:
        raise FileNotFoundError(f"EN-pivot requested but MT cache is empty/missing: {mt_cache_path}")

    use_distill = bool(args.teacher_oof_dir) and args.distill_alpha > 0.0
    teacher_map = load_teacher_oof_map(Path(args.teacher_oof_dir), args.train_tracks) if use_distill else {}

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
    teacher_lp_fit = torch.zeros((len(fit), 4), dtype=torch.float32)
    has_teacher_fit = torch.zeros(len(fit), dtype=torch.bool)
    if use_distill:
        n_matched = 0
        for i, r in enumerate(fit):
            iid = r["instance_id"]
            if iid in teacher_map:
                teacher_lp_fit[i] = torch.from_numpy(teacher_map[iid])
                has_teacher_fit[i] = True
                n_matched += 1
            elif iid.endswith("__augrev"):
                orig_id = iid[: -len("__augrev")]
                if orig_id in teacher_map:
                    teacher_lp_fit[i] = torch.from_numpy(teacher_map[orig_id][REV_PERM])
                    has_teacher_fit[i] = True
                    n_matched += 1
        print(
            f"[train_enc_v4] self-distill teacher matched {n_matched}/{len(fit)} rows "
            f"(alpha={args.distill_alpha}, T={args.distill_temp})",
            flush=True,
        )
        if n_matched == 0:
            raise RuntimeError(f"Teacher OOF dir {args.teacher_oof_dir} matched 0 rows!")

    rev_perm = torch.tensor(REV_PERM, device=device)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=4,
        ignore_mismatched_sizes=True,
        torch_dtype=torch.float32,
    ).to(device)
    model.config.use_cache = False
    if args.freeze_embeddings:
        emb = model.get_input_embeddings()
        if emb is not None:
            emb.weight.requires_grad_(False)
    if args.grad_ckpt and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    rng = random.Random(args.seed + args.fold * 100)
    all_epoch_batches = [make_macro_batches(fit, args.bs, args.micro_bs, rng) for _ in range(args.epochs)]
    total_steps = sum(len(ep_b) for ep_b in all_epoch_batches)

    no_decay = ("bias", "LayerNorm.weight", "layernorm", "layer_norm")
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [
        {"params": [p for n, p in named if not any(k in n for k in no_decay)], "weight_decay": args.wd},
        {"params": [p for n, p in named if any(k in n for k in no_decay)], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(params, lr=args.lr)
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * total_steps), total_steps)

    print(
        f"[train_enc_v4] run={args.run_name} fold={args.fold}/{args.n_folds} model={args.model} "
        f"fit={len(fit)} steps={total_steps} micro_bs={args.micro_bs} bs={args.bs} "
        f"en_pivot={args.en_pivot} distill={use_distill}",
        flush=True,
    )

    best_score = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    log: list[dict] = []
    t0 = time.time()
    temp = float(args.distill_temp)
    alpha = float(args.distill_alpha)

    model.train()
    for epoch_idx, macro_batches in enumerate(all_epoch_batches, start=1):
        ce_sum = kl_sum = cons_sum = 0.0
        n_micro = 0
        active_cons = args.cons_lambda if epoch_idx > args.cons_warmup_epochs else 0.0
        opt.zero_grad(set_to_none=True)

        for macro in macro_batches:
            macro_w_sum = max(sum(float(w_fit[idxs].sum().item()) for idxs, _ in macro), 1e-8)
            macro_n = max(sum(len(idxs) for idxs, _ in macro), 1)
            for idxs, pairs in macro:
                enc = encode_batch(tok, fit, idxs, args.max_len, device, False, args.lang_prefix)
                targets = y_fit[idxs].to(device)
                sw = w_fit[idxs].to(device)
                mb_w_frac = float(sw.sum().item()) / macro_w_sum
                mb_n_frac = float(len(idxs)) / macro_n

                with autocast_ctx(device, args.precision):
                    logits = model(**enc).logits.float()
                    ce_vec = F.cross_entropy(logits, targets, reduction="none", label_smoothing=args.label_smoothing)
                    kl_val = 0.0
                    if use_distill:
                        t_lp = teacher_lp_fit[idxs].to(device)
                        t_mask = has_teacher_fit[idxs].to(device)
                        s_logp_t = F.log_softmax(logits / temp, dim=-1)
                        t_logp_t = F.log_softmax(t_lp / temp, dim=-1)
                        t_p_t = t_logp_t.exp()
                        kl_vec = (t_p_t * (t_logp_t - s_logp_t)).sum(dim=-1) * (temp * temp)
                        row_loss = torch.where(t_mask, (1.0 - alpha) * ce_vec + alpha * kl_vec, ce_vec)
                        sup_loss = (row_loss * sw).sum() / sw.sum().clamp(min=1e-8)
                        if t_mask.any():
                            kl_val = float((kl_vec[t_mask]).mean().item())
                    else:
                        sup_loss = (ce_vec * sw).sum() / sw.sum().clamp(min=1e-8)

                    loss = sup_loss * mb_w_frac
                    cons_val = 0.0
                    if active_cons > 0.0 and pairs:
                        cons_loss = compute_consistency_loss(logits, pairs, sw, rev_perm, "js")
                        loss = loss + active_cons * cons_loss * mb_n_frac
                        cons_val = float(cons_loss.item())

                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at epoch {epoch_idx} in {args.run_name}: {loss.item()}")
                loss.backward()
                ce_sum += float(((ce_vec * sw).sum() / sw.sum().clamp(min=1e-8)).item())
                kl_sum += kl_val
                cons_sum += cons_val
                n_micro += 1

            torch.nn.utils.clip_grad_norm_([p for _, p in named], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)

        val_scores = {}
        for t, rows in val.items():
            lp = predict_logp_v2(model, tok, rows, args.max_len, device, False, args.lang_prefix, args.precision, args.eval_bs)
            preds = decode(rows, lp, "indep")
            val_scores[t] = {k: v for k, v in score("train", t, preds).items() if k != "confusion"}
        mean_f1 = float(np.mean([s["weighted_f1"] for s in val_scores.values()]))
        mean_hc = float(np.mean([s["hard_cons"] for s in val_scores.values()]))
        sel_val = 0.5 * (mean_f1 + mean_hc)
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
        entry = {
            "epoch": epoch_idx,
            "ce": ce_sum / max(n_micro, 1),
            "kl": kl_sum / max(n_micro, 1),
            "cons": cons_sum / max(n_micro, 1),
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
        model_dir = Path(args.models_root) / args.run_name
        if model_dir.exists():
            shutil.rmtree(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        save_model = model.to(torch.bfloat16) if (device.type == "cuda" and args.precision == "bf16") else model
        save_model.save_pretrained(str(model_dir), safe_serialization=True)
        tok.save_pretrained(str(model_dir))
        meta = {
            "base_model": args.model,
            "is_causal": False,
            "is_peft": False,
            "load_in_4bit": False,
            "lang_prefix": bool(args.lang_prefix),
            "en_pivot": bool(args.en_pivot),
            "mt_model": args.mt_model if args.en_pivot else None,
            "mt_cache_name": mt_cache_path.name if args.en_pivot else None,
            "distilled": use_distill,
            "max_len": args.max_len,
            "precision": args.precision,
            "fold": args.fold,
            "n_folds": args.n_folds,
        }
        (model_dir / "dico_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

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
                "distilled": use_distill,
                "peak_vram_gb": round(peak_gb, 2),
                "elapsed_s": elapsed,
                "fold": args.fold,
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
    print(
        f"done: {args.run_name} ep={best_epoch} dev_ind={df1:.1f}/{dhc:.1f} "
        f"dev_ss={sf1:.1f}/{shc:.1f} peak={peak_gb:.2f}GB {elapsed}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
