"""Memory-safe, multi-architecture trainer for DiCo-NLI (encoders & LoRA/QLoRA causal LMs).

Features:
- Exact LR scheduling (pre-builds batches so total optimizer steps match actual steps).
- Macro/micro-batching keeping both directions of every pair in the same micro-batch.
- bf16 / fp16 (with GradScaler) / fp32 + optional gradient checkpointing (use_reentrant=False).
- Stratified pair-level 10% validation split (--split_mode stratified) or legacy md5 split.
- Reversed NEGATIVE_OTHER augmentation with per-sample loss weight (--aug_neg_weight).
- JS or symmetric-KL consistency loss with warmup epochs (--cons_lambda, --cons_type, --cons_warmup_epochs).
- Optional multi-task auxiliary heads: is_reversible & is_eq BCE (--aux_weight).
- Optional label smoothing (--label_smoothing) and language tags (--lang_prefix).
- Computes and saves BOTH logp_*.csv and swaplogp_*.csv (safe name; avoids evaluate.py glob!).
- Atomic completion marker: writes train_log.json last.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from dico.common import (
    L2I,
    LABELS,
    NEG,
    REV_PERM,
    RESULTS,
    ROOT,
    TRACKS,
    decode,
    decode_selfswap,
    groups_of,
    load_rows_split,
    score,
    swap_rows,
    write_logp,
)

EQ = L2I["EQUIVALENCE"]


def is_causal_model_name(model_name: str) -> bool:
    low = model_name.lower()
    return any(k in low for k in ("qwen", "llama", "mistral", "gemma", "phi-", "opt-", "latxa"))


def format_inputs(rows: list[dict], idxs: list[int], is_causal: bool, lang_prefix: bool) -> tuple[list[str], list[str] | None]:
    if is_causal:
        texts = [
            f"Phrase A ({rows[i]['text1_lang']}): {rows[i]['text1']}\nPhrase B ({rows[i]['text2_lang']}): {rows[i]['text2']}"
            for i in idxs
        ]
        return texts, None
    if lang_prefix:
        a = [f"[{rows[i]['text1_lang']}] {rows[i]['text1']}" for i in idxs]
        b = [f"[{rows[i]['text2_lang']}] {rows[i]['text2']}" for i in idxs]
        return a, b
    return [rows[i]["text1"] for i in idxs], [rows[i]["text2"] for i in idxs]


def encode_batch(tok, rows: list[dict], idxs: list[int], max_len: int, device: torch.device, is_causal: bool, lang_prefix: bool) -> dict:
    a, b = format_inputs(rows, idxs, is_causal, lang_prefix)
    kwargs = dict(
        padding=True,
        truncation=True,
        max_length=max_len,
        pad_to_multiple_of=8,
        return_tensors="pt",
    )
    enc = tok(a, **kwargs) if b is None else tok(a, b, **kwargs)
    return {k: v.to(device) for k, v in enc.items()}


def add_reversed_neg_rows(rows: list[dict], aug_neg_weight: float) -> tuple[list[dict], list[float]]:
    """Return rows (+ optional reversed NEGATIVE_OTHER copies) and per-row loss weights."""
    out_rows = list(rows)
    weights = [1.0] * len(rows)
    if aug_neg_weight <= 0.0:
        return out_rows, weights
    for r in rows:
        if r["label"] == "NEGATIVE_OTHER":
            aug = dict(r)
            aug["text1"] = r["text2"]
            aug["text2"] = r["text1"]
            aug["text1_lang"] = r["text2_lang"]
            aug["text2_lang"] = r["text1_lang"]
            aug["instance_id"] = f"{r['instance_id']}__augrev"
            aug["_is_aug_neg"] = True
            out_rows.append(aug)
            weights.append(float(aug_neg_weight))
    return out_rows, weights


def make_macro_batches(
    rows: list[dict],
    macro_bs: int,
    micro_bs: int,
    rng: random.Random,
) -> list[list[tuple[list[int], list[tuple[int, int]]]]]:
    """Shuffle reversal groups, pack into micro-batches (<= micro_bs, pairs kept together),
    then group micro-batches into macro-batches of ~macro_bs examples.
    """
    groups = groups_of(rows)
    rng.shuffle(groups)
    micro_batches: list[tuple[list[int], list[tuple[int, int]]]] = []
    cur: list[int] = []
    pairs: list[tuple[int, int]] = []
    for g in groups:
        if len(cur) + len(g) > micro_bs and cur:
            micro_batches.append((cur, pairs))
            cur, pairs = [], []
        if len(g) == 2:
            pairs.append((len(cur), len(cur) + 1))
        cur.extend(g)
    if cur:
        micro_batches.append((cur, pairs))

    macro_batches: list[list[tuple[list[int], list[tuple[int, int]]]]] = []
    cur_macro: list[tuple[list[int], list[tuple[int, int]]]] = []
    cur_count = 0
    for mb in micro_batches:
        mb_len = len(mb[0])
        if cur_count + mb_len > macro_bs and cur_macro:
            macro_batches.append(cur_macro)
            cur_macro = []
            cur_count = 0
        cur_macro.append(mb)
        cur_count += mb_len
    if cur_macro:
        macro_batches.append(cur_macro)
    return macro_batches


def pooled_hidden(last_hidden: torch.Tensor, attention_mask: torch.Tensor, is_causal: bool) -> torch.Tensor:
    if is_causal:
        seq_lens = attention_mask.sum(dim=1).clamp(min=1) - 1
        batch_idx = torch.arange(last_hidden.size(0), device=last_hidden.device)
        return last_hidden[batch_idx, seq_lens]
    return last_hidden[:, 0]


class DiCoAuxHeads(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.rev_head = nn.Linear(hidden_size, 1)
        self.eq_head = nn.Linear(hidden_size, 1)

    def forward(self, pooled: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.rev_head(pooled).squeeze(-1), self.eq_head(pooled).squeeze(-1)


def compute_consistency_loss(
    logits: torch.Tensor,
    pairs: list[tuple[int, int]],
    weights: torch.Tensor,
    rev_perm: torch.Tensor,
    cons_type: str,
) -> torch.Tensor:
    a = torch.tensor([i for i, _ in pairs], device=logits.device)
    b = torch.tensor([j for _, j in pairs], device=logits.device)
    pair_w = torch.minimum(weights[a], weights[b])
    lp_a = F.log_softmax(logits[a], dim=-1)
    lp_b_rev = F.log_softmax(logits[b], dim=-1)[:, rev_perm]
    if cons_type == "js":
        p_a = lp_a.exp()
        p_b_rev = lp_b_rev.exp()
        m = (0.5 * (p_a + p_b_rev)).clamp(min=1e-8)
        log_m = m.log()
        kl1 = (p_a * (lp_a - log_m)).sum(dim=-1)
        kl2 = (p_b_rev * (lp_b_rev - log_m)).sum(dim=-1)
        per_pair = 0.5 * (kl1 + kl2)
    else:
        kl1 = (lp_a.exp() * (lp_a - lp_b_rev)).sum(dim=-1)
        kl2 = (lp_b_rev.exp() * (lp_b_rev - lp_a)).sum(dim=-1)
        per_pair = 0.5 * (kl1 + kl2)
    return (per_pair * pair_w).sum() / pair_w.sum().clamp(min=1e-8)


def autocast_ctx(device: torch.device, precision: str):
    if device.type == "cuda" and precision == "bf16":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    if device.type == "cuda" and precision == "fp16":
        return torch.amp.autocast("cuda", dtype=torch.float16)
    return torch.amp.autocast(device.type, enabled=False)


def build_model_and_tokenizer(
    model_name: str,
    device: torch.device,
    precision: str,
    grad_ckpt: bool,
    train_embeddings: bool,
    use_lora: bool,
    lora_r: int,
    lora_alpha: int,
    load_in_4bit: bool,
):
    is_causal = is_causal_model_name(model_name)
    tok = AutoTokenizer.from_pretrained(model_name)
    if is_causal:
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "right"

    load_kwargs: dict = {
        "num_labels": 4,
        "ignore_mismatched_sizes": True,
    }
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        compute_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        load_kwargs["device_map"] = {"": 0}
    elif precision == "bf16":
        load_kwargs["torch_dtype"] = torch.bfloat16
    elif precision == "fp16":
        load_kwargs["torch_dtype"] = torch.float16
    else:
        load_kwargs["torch_dtype"] = torch.float32

    model = AutoModelForSequenceClassification.from_pretrained(model_name, **load_kwargs)
    if is_causal:
        model.config.pad_token_id = tok.pad_token_id
    model.config.use_cache = False

    if not load_in_4bit:
        model = model.to(device)

    if use_lora:
        from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

        if load_in_4bit:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=grad_ckpt)
        if is_causal:
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
            modules_to_save = ["score"]
        else:
            # Generic fallback for encoder LoRA if ever requested
            target_modules = ["query", "key", "value", "query_proj", "key_proj", "value_proj"]
            modules_to_save = ["classifier"]
        lora_cfg = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            target_modules=target_modules,
            modules_to_save=modules_to_save,
        )
        model = get_peft_model(model, lora_cfg)
    else:
        if not train_embeddings:
            emb = model.get_input_embeddings()
            if emb is not None:
                emb.weight.requires_grad_(False)

    if grad_ckpt and not (use_lora and load_in_4bit):
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # For fp16 GradScaler safety with non-quantized models, ensure trainable weights are fp32?
    # Note: torch GradScaler fails when unscaling fp16 gradients directly.
    # For fp16 training, keep master weights in fp32 (load_kwargs override handled by caller if needed).
    return model, tok, is_causal


def load_saved_model(model_dir: Path, device: torch.device):
    meta = json.loads((model_dir / "dico_meta.json").read_text(encoding="utf-8"))
    is_causal = bool(meta["is_causal"])
    precision = meta.get("precision", "bf16")
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    if is_causal and tok.pad_token is None:
        tok.pad_token = tok.eos_token
        tok.padding_side = "right"

    dtype = torch.bfloat16 if precision == "bf16" else (torch.float16 if precision == "fp16" else torch.float32)
    if meta.get("is_peft", False):
        from peft import PeftModel
        from transformers import BitsAndBytesConfig

        base_kwargs: dict = {"num_labels": 4, "ignore_mismatched_sizes": True}
        if meta.get("load_in_4bit", False):
            base_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
            base_kwargs["device_map"] = {"": 0}
        else:
            base_kwargs["torch_dtype"] = dtype
        base = AutoModelForSequenceClassification.from_pretrained(meta["base_model"], **base_kwargs)
        if is_causal:
            base.config.pad_token_id = tok.pad_token_id
        base.config.use_cache = False
        if not meta.get("load_in_4bit", False):
            base = base.to(device)
        model = PeftModel.from_pretrained(base, str(model_dir))
    else:
        model = AutoModelForSequenceClassification.from_pretrained(str(model_dir), torch_dtype=dtype).to(device)
    model.eval()
    return model, tok, meta


@torch.no_grad()
def predict_logp_v2(
    model,
    tok,
    rows: list[dict],
    max_len: int,
    device: torch.device,
    is_causal: bool,
    lang_prefix: bool,
    precision: str,
    bs: int = 128,
) -> np.ndarray:
    was_training = model.training
    model.eval()
    out = []
    for s in range(0, len(rows), bs):
        idxs = list(range(s, min(s + bs, len(rows))))
        enc = encode_batch(tok, rows, idxs, max_len, device, is_causal, lang_prefix)
        with autocast_ctx(device, precision):
            logits = model(**enc).logits.float()
        out.append(F.log_softmax(logits, dim=-1).cpu().numpy())
    if was_training:
        model.train()
    return np.concatenate(out, axis=0)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--train_tracks", nargs="+", required=True, choices=TRACKS)
    p.add_argument("--eval_tracks", nargs="+", default=None, choices=TRACKS)
    p.add_argument("--run_name", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--micro_bs", type=int, default=8)
    p.add_argument("--max_len", type=int, default=64)
    p.add_argument("--warmup", type=float, default=0.1)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--split_mode", choices=["stratified", "md5"], default="stratified")
    p.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--grad_ckpt", action="store_true")
    p.add_argument("--train_embeddings", action="store_true")
    p.add_argument("--lora", action="store_true")
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--load_in_4bit", action="store_true")
    p.add_argument("--aug_neg_weight", type=float, default=0.0)
    p.add_argument("--cons_lambda", type=float, default=0.0)
    p.add_argument("--cons_type", choices=["js", "kl"], default="js")
    p.add_argument("--cons_warmup_epochs", type=int, default=1)
    p.add_argument("--aux_weight", type=float, default=0.0)
    p.add_argument("--label_smoothing", type=float, default=0.0)
    p.add_argument("--lang_prefix", action="store_true")
    p.add_argument("--select_metric", choices=["f1_hard", "f1"], default="f1_hard")
    p.add_argument("--eval_bs", type=int, default=128)
    p.add_argument("--save_model", action="store_true")
    p.add_argument("--save_dtype", choices=["bf16", "fp32"], default="bf16")
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = parse_args()
    eval_tracks = sorted(set(args.eval_tracks or args.train_tracks) | set(args.train_tracks))
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    out_dir = RESULTS / "runs" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2) + "\n", encoding="utf-8")

    raw_fit = [r for t in args.train_tracks for r in load_rows_split("train", t, "fit", args.split_mode)]
    fit, fit_weights = add_reversed_neg_rows(raw_fit, args.aug_neg_weight)
    val = {t: load_rows_split("train", t, "val", args.split_mode) for t in args.train_tracks}
    y_fit = torch.tensor([L2I[r["label"]] for r in fit], dtype=torch.long)
    w_fit = torch.tensor(fit_weights, dtype=torch.float32)
    rev_perm = torch.tensor(REV_PERM, device=device)

    # Always keep fp32 master weights for non-quantized models so small AdamW updates (1e-5..5e-5)
    # do not underflow in bf16/fp16; autocast runs forward/backward matmuls in bf16/fp16!
    load_precision = "fp32" if not args.load_in_4bit else args.precision
    model, tok, is_causal = build_model_and_tokenizer(
        args.model,
        device=device,
        precision=load_precision,
        grad_ckpt=args.grad_ckpt,
        train_embeddings=args.train_embeddings,
        use_lora=args.lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        load_in_4bit=args.load_in_4bit,
    )

    aux_heads: DiCoAuxHeads | None = None
    if args.aux_weight > 0.0:
        cfg = AutoConfig.from_pretrained(args.model)
        hidden_size = getattr(cfg, "hidden_size", getattr(cfg, "d_model", 768))
        aux_heads = DiCoAuxHeads(hidden_size).to(device=device, dtype=torch.float32)

    # Pre-build all epoch batches so LR scheduler total_steps is exact!
    rng = random.Random(args.seed)
    all_epoch_batches = [make_macro_batches(fit, args.bs, args.micro_bs, rng) for _ in range(args.epochs)]
    total_steps = sum(len(ep_b) for ep_b in all_epoch_batches)

    no_decay = ("bias", "LayerNorm.weight", "layernorm", "layer_norm")
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if aux_heads is not None:
        named += [(f"aux.{n}", p) for n, p in aux_heads.named_parameters() if p.requires_grad]
    params = [
        {"params": [p for n, p in named if not any(k in n for k in no_decay)], "weight_decay": args.wd},
        {"params": [p for n, p in named if any(k in n for k in no_decay)], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(params, lr=args.lr)
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * total_steps), total_steps)
    use_scaler = device.type == "cuda" and args.precision == "fp16" and not args.load_in_4bit
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_score = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_trainable_only = args.lora or args.load_in_4bit
    log: list[dict] = []
    t0 = time.time()

    print(
        f"[train_v2] run={args.run_name} model={args.model} device={device} prec={args.precision} "
        f"fit={len(fit)} (raw={len(raw_fit)}) total_steps={total_steps} micro_bs={args.micro_bs} bs={args.bs} "
        f"split={args.split_mode} aug_neg={args.aug_neg_weight} cons={args.cons_type}:{args.cons_lambda}(w{args.cons_warmup_epochs}) "
        f"aux={args.aux_weight} ls={args.label_smoothing}",
        flush=True,
    )

    model.train()
    if aux_heads is not None:
        aux_heads.train()

    for epoch_idx, macro_batches in enumerate(all_epoch_batches, start=1):
        ce_sum = cons_sum = aux_sum = 0.0
        n_micro_total = 0
        active_cons = args.cons_lambda if epoch_idx > args.cons_warmup_epochs else 0.0
        opt.zero_grad(set_to_none=True)

        for macro in macro_batches:
            macro_weight_sum = sum(float(w_fit[idxs].sum().item()) for idxs, _ in macro)
            macro_weight_sum = max(macro_weight_sum, 1e-8)
            macro_n = sum(len(idxs) for idxs, _ in macro)

            for idxs, pairs in macro:
                enc = encode_batch(tok, fit, idxs, args.max_len, device, is_causal, args.lang_prefix)
                targets = y_fit[idxs].to(device)
                sw = w_fit[idxs].to(device)
                mb_w_frac = float(sw.sum().item()) / macro_weight_sum
                mb_n_frac = float(len(idxs)) / max(macro_n, 1)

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
                    raise RuntimeError(f"Non-finite loss detected at epoch {epoch_idx} in {args.run_name}: {loss.item()}")

                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                ce_sum += float(ce_loss.item())
                cons_sum += cons_val
                aux_sum += aux_val
                n_micro_total += 1

            if use_scaler:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(
                    [p for _, p in named],
                    1.0,
                )
                scaler.step(opt)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(
                    [p for _, p in named],
                    1.0,
                )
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
            "ce": ce_sum / max(n_micro_total, 1),
            "cons": cons_sum / max(n_micro_total, 1),
            "aux": aux_sum / max(n_micro_total, 1),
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
            if best_trainable_only:
                best_state = {n: p.detach().to("cpu", copy=True) for n, p in model.named_parameters() if p.requires_grad}
            else:
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}

    # Restore best epoch weights
    assert best_state is not None
    if best_trainable_only:
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in best_state:
                    p.copy_(best_state[n].to(p.device, dtype=p.dtype))
    else:
        model.load_state_dict(best_state)
    del best_state

    if args.save_model:
        model_dir = ROOT / "models" / args.run_name
        if model_dir.exists():
            shutil.rmtree(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        if args.lora:
            model.save_pretrained(str(model_dir))
        else:
            save_model = model
            if args.save_dtype == "bf16" and device.type == "cuda":
                save_model = model.to(torch.bfloat16)
            save_model.save_pretrained(str(model_dir), safe_serialization=True)
        tok.save_pretrained(str(model_dir))
        meta = {
            "base_model": args.model,
            "is_causal": is_causal,
            "is_peft": args.lora,
            "load_in_4bit": args.load_in_4bit,
            "lang_prefix": args.lang_prefix,
            "max_len": args.max_len,
            "precision": args.save_dtype if not args.load_in_4bit else args.precision,
            "split_mode": args.split_mode,
        }
        (model_dir / "dico_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    # Dump logp + swaplogp for BOTH val and dev on all evaluated tracks
    scores_v2: dict = {"val": {}, "dev": {}}
    for t in eval_tracks:
        for split_label, split_name, part in [("val", "train", "val"), ("dev", "dev", "all")]:
            rows = load_rows_split(split_name, t, part, args.split_mode)
            srows = swap_rows(rows)
            lp = predict_logp_v2(model, tok, rows, args.max_len, device, is_causal, args.lang_prefix, args.precision, args.eval_bs)
            slp = predict_logp_v2(model, tok, srows, args.max_len, device, is_causal, args.lang_prefix, args.precision, args.eval_bs)
            write_logp(out_dir / f"logp_{split_label}_{t}.csv", rows, lp)
            # Safe filename! Never match logp_*_track*.csv
            write_logp(out_dir / f"swaplogp_{split_label}_{t}.csv", rows, slp)

            scores_v2[split_label][t] = {
                "indep": {k: v for k, v in score(split_name, t, decode(rows, lp, "indep")).items() if k != "confusion"},
                "selfswap": {k: v for k, v in score(split_name, t, decode_selfswap(rows, lp, slp)).items() if k != "confusion"},
                "joint": {k: v for k, v in score(split_name, t, decode(rows, lp, "joint")).items() if k != "confusion"},
            }

    (out_dir / "scores_v2.json").write_text(json.dumps(scores_v2, indent=2) + "\n", encoding="utf-8")
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
    elapsed = round(time.time() - t0, 1)
    # Atomic completion marker written LAST
    (out_dir / "train_log.json").write_text(
        json.dumps(
            {
                "best_epoch": best_epoch,
                "best_select_score": best_score,
                "select_metric": args.select_metric,
                "peak_vram_gb": round(peak_gb, 2),
                "elapsed_s": elapsed,
                "epochs": log,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    dev_f1_ind = np.mean([scores_v2["dev"][t]["indep"]["weighted_f1"] for t in eval_tracks]) * 100
    dev_hc_ind = np.mean([scores_v2["dev"][t]["indep"]["hard_cons"] for t in eval_tracks]) * 100
    dev_f1_ss = np.mean([scores_v2["dev"][t]["selfswap"]["weighted_f1"] for t in eval_tracks]) * 100
    dev_hc_ss = np.mean([scores_v2["dev"][t]["selfswap"]["hard_cons"] for t in eval_tracks]) * 100
    print(
        f"done: {args.run_name} best_ep={best_epoch} dev_indep={dev_f1_ind:.1f}/{dev_hc_ind:.1f} "
        f"dev_selfswap={dev_f1_ss:.1f}/{dev_hc_ss:.1f} peak={peak_gb:.2f}GB {elapsed}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
