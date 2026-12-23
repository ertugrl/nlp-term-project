"""Multi-family A100/H100 LoRA/QLoRA next-token {A, B, C, D} LLM trainer for DiCo-NLI (v4).

Upgrades over v3 (train_llm_v3.py):
1. Multi-family chat-template safety, including Qwen3 enable_thinking=False so the next
   token is strictly one of {A, B, C, D} rather than <think>.
2. Flexible quantization (--quant auto|4bit|bf16): uses full bf16 LoRA on A100/H100 when
   headroom allows, else 4-bit NF4 QLoRA (compute dtype bf16).
3. Default LoRA r=32, alpha=64 on all 7 linear layers, enable_input_require_grads(),
   use_reentrant=False gradient checkpointing, and mandatory lora_delta > 0 assertion.
4. Optional self-swap -> indep Self-Distillation (--teacher_oof_dir, --distill_alpha,
   --distill_temp): blends gold CE with KL divergence against the strictly train-OOF
   teacher ensemble self-swap distribution (zero dev leakage!).
5. Resumable Google Drive persistence via --runs_root, --models_root, --skip_existing.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import shutil
import time
from pathlib import Path

if os.name == "nt":
    os.environ.setdefault("HF_HOME", r"D:\SemEval\hf_cache")
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", r"D:\SemEval\hf_cache\hub")

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)

from dico.common import (
    L2I,
    LABELS,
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
from train_v2 import compute_consistency_loss, make_macro_batches, set_seed

LETTERS = ["A", "B", "C", "D"]
PROMPT_TMPL = (
    "Classify the directional semantic relation between ordered phrases A and B.\n"
    "Reply with a single letter only:\n"
    "A: EQUIVALENCE (A and B mean the same thing)\n"
    "B: FORWARD_ENTAILMENT (A is more specific and entails B, not vice versa)\n"
    "C: BACKWARD_ENTAILMENT (B is more specific and entails A, not vice versa)\n"
    "D: NEGATIVE_OTHER (unrelated, contradictory, or weaker relation)\n\n"
    "Phrase A ({lang1}): {text1}\n"
    "Phrase B ({lang2}): {text2}"
)

_SIZE_B_RE = re.compile(r"(?:^|[-_/])(\d+(?:\.\d+)?)b(?:$|[-_/])")


def format_prompts(
    tok,
    rows: list[dict],
    idxs: list[int],
    disable_thinking: bool = True,
) -> list[str]:
    out = []
    for i in idxs:
        r = rows[i]
        msg = PROMPT_TMPL.format(
            lang1=r["text1_lang"],
            text1=r["text1"],
            lang2=r["text2_lang"],
            text2=r["text2"],
        )
        if hasattr(tok, "apply_chat_template") and tok.chat_template:
            messages = [{"role": "user", "content": msg}]
            if disable_thinking:
                try:
                    rendered = tok.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                except TypeError:
                    rendered = tok.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
            else:
                rendered = tok.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            out.append(rendered)
        else:
            out.append(msg + "\nAnswer:")
    return out


def get_letter_ids(tok) -> list[int]:
    ids = []
    for ch in LETTERS:
        toks = tok.encode(ch, add_special_tokens=False)
        tid = int(toks[-1])
        dec = tok.decode([tid])
        assert ch in dec, f"Unexpected token for {ch}: {tid} -> {dec!r}"
        ids.append(tid)
    assert len(set(ids)) == 4, f"Non-distinct letter ids: {ids}"
    return ids


def forward_letter_logits(model, enc: dict, letter_ids_t: torch.Tensor) -> torch.Tensor:
    try:
        logits = model(**enc, use_cache=False, num_logits_to_keep=1).logits
    except TypeError:
        logits = model(**enc, use_cache=False).logits
    return logits[:, -1, :][:, letter_ids_t].float()


def estimate_model_size_b(model_name: str) -> float:
    low = model_name.lower()
    matches = _SIZE_B_RE.findall(low)
    if matches:
        return max(float(m) for m in matches)
    return 14.0


def decide_load_in_4bit(model_name: str, quant: str) -> bool:
    if quant == "4bit":
        return True
    if quant == "bf16":
        return False
    # auto
    if not torch.cuda.is_available():
        return False
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    size_b = estimate_model_size_b(model_name)
    if vram_gb >= 36.0 and size_b <= 9.0:
        return False
    if vram_gb >= 72.0 and size_b <= 15.0:
        return False
    return True


def load_teacher_oof_map(teacher_dir: Path, tracks: list[str]) -> dict[str, np.ndarray]:
    """Load strictly train-OOF teacher self-swap log-probs into {instance_id: float32[4]}."""
    mapping: dict[str, np.ndarray] = {}
    for t in tracks:
        fp = teacher_dir / f"teacher_oof_ss_{t}.csv"
        if not fp.exists():
            raise FileNotFoundError(f"Missing teacher OOF file: {fp}")
        with open(fp, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                iid = r["instance_id"]
                vals = np.array([float(r[f"logp_{lbl}"]) for lbl in LABELS], dtype=np.float32)
                mapping[iid] = vals
    return mapping


def load_llm_v4(
    model_name: str,
    lora_r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.05,
    load_in_4bit: bool = True,
    grad_ckpt: bool = True,
):
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    if load_in_4bit:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_cfg,
            device_map={"": 0},
            torch_dtype=torch.bfloat16,
        )
        model.config.use_cache = False
        model.config.pad_token_id = tok.pad_token_id
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=grad_ckpt,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map={"": 0},
            torch_dtype=torch.bfloat16,
        )
        model.config.use_cache = False
        model.config.pad_token_id = tok.pad_token_id
        if grad_ckpt and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    else:
        model.get_input_embeddings().register_forward_hook(lambda m, i, o: o.requires_grad_(True))
    return model, tok


def load_saved_llm_v4(model_dir: Path, device: torch.device):
    meta = json.loads((model_dir / "dico_meta.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    use_4bit = bool(meta.get("load_in_4bit", True))
    if use_4bit:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        base = AutoModelForCausalLM.from_pretrained(
            meta["base_model"],
            quantization_config=bnb_cfg,
            device_map={"": 0} if device.type == "cuda" else None,
            torch_dtype=torch.bfloat16,
        )
    else:
        base = AutoModelForCausalLM.from_pretrained(
            meta["base_model"],
            device_map={"": 0} if device.type == "cuda" else None,
            torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        )
    base.config.use_cache = False
    base.config.pad_token_id = tok.pad_token_id
    model = PeftModel.from_pretrained(base, str(model_dir))
    model.eval()
    return model, tok, meta


@torch.no_grad()
def predict_llm_logp_v4(
    model,
    tok,
    rows: list[dict],
    letter_ids: list[int],
    max_len: int,
    device: torch.device,
    bs: int = 16,
    disable_thinking: bool = True,
) -> np.ndarray:
    was_train = model.training
    model.eval()
    lid_t = torch.tensor(letter_ids, device=device)
    out = []
    for s in range(0, len(rows), bs):
        idxs = list(range(s, min(s + bs, len(rows))))
        prompts = format_prompts(tok, rows, idxs, disable_thinking=disable_thinking)
        enc = tok(
            prompts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        ).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = forward_letter_logits(model, enc, lid_t)
        out.append(F.log_softmax(logits, dim=-1).cpu().numpy())
    if was_train:
        model.train()
    return np.concatenate(out, axis=0)


def keep_pair_fraction(pair_id: str, frac: float, fold: int) -> bool:
    if frac >= 0.9999:
        return True
    h = int(hashlib.md5(f"{pair_id}_{fold}".encode("utf-8")).hexdigest(), 16) % 1000
    return h < int(frac * 1000)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--train_tracks", nargs="+", required=True, choices=TRACKS)
    p.add_argument("--eval_tracks", nargs="+", default=None, choices=TRACKS)
    p.add_argument("--run_name", required=True)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--n_folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1.0e-4)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--micro_bs", type=int, default=8)
    p.add_argument("--max_len", type=int, default=256)
    p.add_argument("--warmup", type=float, default=0.08)
    p.add_argument("--lora_r", type=int, default=32)
    p.add_argument("--lora_alpha", type=int, default=64)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--quant", choices=["auto", "4bit", "bf16"], default="auto")
    p.add_argument("--disable_thinking", action="store_true", default=True)
    p.add_argument("--aug_neg_weight", type=float, default=0.35)
    p.add_argument("--cons_lambda", type=float, default=0.25)
    p.add_argument("--cons_warmup_epochs", type=int, default=0)
    p.add_argument("--label_smoothing", type=float, default=0.05)
    p.add_argument("--subsample_track4", type=float, default=1.0)
    p.add_argument("--en_pivot", action="store_true")
    p.add_argument("--mt_cache", default=str(DEFAULT_MT_V4_CACHE))
    p.add_argument("--mt_model", default=DEFAULT_MT_V4_MODEL)
    p.add_argument("--mt_track_weight", type=float, default=0.5)
    p.add_argument("--teacher_oof_dir", default=None)
    p.add_argument("--distill_alpha", type=float, default=0.5)
    p.add_argument("--distill_temp", type=float, default=1.5)
    p.add_argument("--eval_bs", type=int, default=32)
    p.add_argument("--runs_root", default=str(RESULTS / "runs"))
    p.add_argument("--models_root", default=str(ROOT / "models"))
    p.add_argument("--save_model", action="store_true")
    p.add_argument("--skip_existing", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.runs_root) / args.run_name
    if args.skip_existing and (out_dir / "train_log.json").exists():
        print(f"[train_llm_v4] SKIP existing completed run: {out_dir}", flush=True)
        return

    eval_tracks = sorted(set(args.eval_tracks or args.train_tracks) | set(args.train_tracks))
    set_seed(args.seed + args.fold)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2) + "\n", encoding="utf-8")

    load_in_4bit = decide_load_in_4bit(args.model, args.quant)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    mt_cache_path = Path(args.mt_cache)
    mt_cache = load_mt_cache(mt_cache_path) if args.en_pivot else {}
    if args.en_pivot and not mt_cache:
        raise FileNotFoundError(f"EN-pivot requested but MT cache is empty/missing: {mt_cache_path}")

    teacher_map: dict[str, np.ndarray] = {}
    use_distill = bool(args.teacher_oof_dir) and args.distill_alpha > 0.0
    if use_distill:
        teacher_map = load_teacher_oof_map(Path(args.teacher_oof_dir), args.train_tracks)

    raw_fit: list[dict] = []
    raw_tweights: list[float] = []
    for t in args.train_tracks:
        trows = load_rows_fold("train", t, "fit", fold=args.fold, n_folds=args.n_folds, seed=args.seed)
        if t == "track4" and args.subsample_track4 < 0.9999:
            trows = [r for r in trows if keep_pair_fraction(r["pair_id"], args.subsample_track4, args.fold)]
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
            f"[train_llm_v4] self-distill teacher matched {n_matched}/{len(fit)} rows "
            f"(alpha={args.distill_alpha}, T={args.distill_temp})",
            flush=True,
        )
        if n_matched == 0:
            raise RuntimeError(f"Teacher OOF dir {args.teacher_oof_dir} matched 0 rows!")

    rev_perm = torch.tensor(REV_PERM, device=device)
    model, tok = load_llm_v4(
        args.model,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        load_in_4bit=load_in_4bit,
        grad_ckpt=True,
    )
    letter_ids = get_letter_ids(tok)
    lid_t = torch.tensor(letter_ids, device=device)

    sample_prompt = format_prompts(tok, fit, [0], disable_thinking=args.disable_thinking)[0]
    print(f"[train_llm_v4] sample_prompt_tail={sample_prompt[-120:]!r}", flush=True)

    probe_name, probe_before = next(
        ((n, p.detach().float().cpu().clone()) for n, p in model.named_parameters() if p.requires_grad and "lora_B" in n),
        (None, None),
    )

    rng = random.Random(args.seed + args.fold * 100)
    all_epoch_batches = [make_macro_batches(fit, args.bs, args.micro_bs, rng) for _ in range(args.epochs)]
    total_steps = sum(len(ep_b) for ep_b in all_epoch_batches)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, int(args.warmup * total_steps), total_steps)

    print(
        f"[train_llm_v4] run={args.run_name} fold={args.fold}/{args.n_folds} model={args.model} "
        f"vram={vram_gb:.1f}GB quant={'4bit' if load_in_4bit else 'bf16'} r={args.lora_r}/{args.lora_alpha} "
        f"letter_ids={dict(zip(LETTERS, letter_ids))} fit={len(fit)} steps={total_steps} "
        f"micro_bs={args.micro_bs} bs={args.bs} en_pivot={args.en_pivot} distill={use_distill}",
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
                prompts = format_prompts(tok, fit, idxs, disable_thinking=args.disable_thinking)
                enc = tok(
                    prompts,
                    padding=True,
                    truncation=True,
                    max_length=args.max_len,
                    return_tensors="pt",
                ).to(device)
                targets = y_fit[idxs].to(device)
                sw = w_fit[idxs].to(device)
                mb_w_frac = float(sw.sum().item()) / macro_w_sum
                mb_n_frac = float(len(idxs)) / macro_n

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = forward_letter_logits(model, enc, lid_t)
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

            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)

        lora_delta = 0.0
        if probe_name is not None and probe_before is not None:
            for n, p in model.named_parameters():
                if n == probe_name:
                    lora_delta = float((p.detach().float().cpu() - probe_before).norm().item())
                    break
            assert lora_delta > 0.0, f"LoRA weights did NOT update ({probe_name} delta=0)!"

        val_scores = {}
        for t, rows in val.items():
            lp = predict_llm_logp_v4(
                model,
                tok,
                rows,
                letter_ids,
                args.max_len,
                device,
                bs=args.eval_bs,
                disable_thinking=args.disable_thinking,
            )
            preds = decode(rows, lp, "indep")
            val_scores[t] = {k: v for k, v in score("train", t, preds).items() if k != "confusion"}
        mean_f1 = float(np.mean([s["weighted_f1"] for s in val_scores.values()]))
        mean_hc = float(np.mean([s["hard_cons"] for s in val_scores.values()]))
        sel_val = 0.5 * (mean_f1 + mean_hc)
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        entry = {
            "epoch": epoch_idx,
            "ce": ce_sum / max(n_micro, 1),
            "kl": kl_sum / max(n_micro, 1),
            "cons": cons_sum / max(n_micro, 1),
            "lora_delta": round(lora_delta, 6),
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
            best_state = {n: p.detach().to("cpu", copy=True) for n, p in model.named_parameters() if p.requires_grad}

    assert best_state is not None
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in best_state:
                p.copy_(best_state[n].to(p.device, dtype=p.dtype))
    del best_state

    if args.save_model:
        model_dir = Path(args.models_root) / args.run_name
        if model_dir.exists():
            shutil.rmtree(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(model_dir))
        tok.save_pretrained(str(model_dir))
        meta = {
            "mode": "llm_next_token_v4",
            "base_model": args.model,
            "is_causal": True,
            "is_peft": True,
            "load_in_4bit": load_in_4bit,
            "disable_thinking": bool(args.disable_thinking),
            "letter_ids": letter_ids,
            "lang_prefix": False,
            "en_pivot": bool(args.en_pivot),
            "mt_model": args.mt_model if args.en_pivot else None,
            "mt_cache_name": mt_cache_path.name if args.en_pivot else None,
            "distilled": use_distill,
            "max_len": args.max_len,
            "precision": "bf16",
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
            lp = predict_llm_logp_v4(
                model,
                tok,
                rows,
                letter_ids,
                args.max_len,
                device,
                bs=args.eval_bs,
                disable_thinking=args.disable_thinking,
            )
            slp = predict_llm_logp_v4(
                model,
                tok,
                srows,
                letter_ids,
                args.max_len,
                device,
                bs=args.eval_bs,
                disable_thinking=args.disable_thinking,
            )
            write_logp(out_dir / f"logp_{split_label}_{t}.csv", orig_rows, lp)
            write_logp(out_dir / f"swaplogp_{split_label}_{t}.csv", orig_rows, slp)
            scores_v2[split_label][t] = {
                "indep": {k: v for k, v in score(split_name, t, decode(orig_rows, lp, "indep")).items() if k != "confusion"},
                "selfswap": {k: v for k, v in score(split_name, t, decode_selfswap(orig_rows, lp, slp)).items() if k != "confusion"},
                "joint": {k: v for k, v in score(split_name, t, decode(orig_rows, lp, "joint")).items() if k != "confusion"},
            }

    (out_dir / "scores_v2.json").write_text(json.dumps(scores_v2, indent=2) + "\n", encoding="utf-8")
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    elapsed = round(time.time() - t0, 1)
    (out_dir / "train_log.json").write_text(
        json.dumps(
            {
                "best_epoch": best_epoch,
                "best_select_score": best_score,
                "load_in_4bit": load_in_4bit,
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
