"""Zero-shot evaluation of an open instruction-tuned LLM on DiCo-NLI dev sets.

Computes exact next-token log-probabilities over {A, B, C, D} mapped to:
  A -> EQUIVALENCE, B -> FORWARD_ENTAILMENT, C -> BACKWARD_ENTAILMENT, D -> NEGATIVE_OTHER
for BOTH original (a, b) and swapped (b, a) inputs, enabling exact comparison of
indep vs selfswap vs joint decoding under the reversal curse (§7(iv)).
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from dico.common import LABELS, RESULTS, TRACKS, decode, decode_selfswap, load_rows, read_logp, score, swap_rows, write_logp

LETTERS = ["A", "B", "C", "D"]
PROMPT_TMPL = (
    "Classify the semantic relation between ordered phrases A and B.\n"
    "Reply with a single letter only:\n"
    "A: EQUIVALENCE (A and B mean the same thing)\n"
    "B: FORWARD_ENTAILMENT (A is more specific and entails B, but B does not entail A)\n"
    "C: BACKWARD_ENTAILMENT (B is more specific and entails A, but A does not entail B)\n"
    "D: NEGATIVE_OTHER (unrelated, contradictory, or weaker relation)\n\n"
    "Phrase A ({lang1}): {text1}\n"
    "Phrase B ({lang2}): {text2}"
)


@torch.no_grad()
def score_rows(model, tok, rows: list[dict], letter_ids: list[int], device: torch.device, bs: int = 32, tag: str = "") -> np.ndarray:
    prompts = []
    for r in rows:
        user_msg = PROMPT_TMPL.format(
            lang1=r["text1_lang"],
            text1=r["text1"],
            lang2=r["text2_lang"],
            text2=r["text2"],
        )
        if hasattr(tok, "apply_chat_template") and tok.chat_template:
            p_txt = tok.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            p_txt = user_msg + "\nAnswer:"
        prompts.append(p_txt)
    out = []
    t0 = time.time()
    for s in range(0, len(prompts), bs):
        batch = prompts[s : s + bs]
        enc = tok(batch, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            try:
                logits = model(**enc, use_cache=False, num_logits_to_keep=1).logits
            except TypeError:
                logits = model(**enc, use_cache=False).logits
        last_all = logits[:, -1, :]
        if s == 0 and tag:
            top_vals, top_idx = torch.topk(last_all[0].float(), 5)
            top_toks = [(tok.decode([int(i)]), round(float(v), 2)) for v, i in zip(top_vals, top_idx)]
            print(f"[zeroshot] {tag} sample0 top5={top_toks}", flush=True)
        last_logits = last_all[:, letter_ids].float()
        out.append(F.log_softmax(last_logits, dim=-1).cpu().numpy())
    if tag:
        print(f"[zeroshot] {tag} scored {len(rows)} rows in {time.time()-t0:.1f}s", flush=True)
    return np.concatenate(out, axis=0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--run_name", default="qwen25-3b-zeroshot_s1")
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--load_in_4bit", action="store_true")
    args = p.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = RESULTS / "runs" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    load_kwargs: dict = {}
    if args.load_in_4bit and device.type == "cuda":
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        load_kwargs["device_map"] = {"": 0}
        model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        ).to(device)
    model.config.use_cache = False
    model.eval()

    letter_ids = [tok.encode(ch, add_special_tokens=False)[0] for ch in LETTERS]
    print(f"[zeroshot] model={args.model} 4bit={args.load_in_4bit} letter_ids={dict(zip(LETTERS, letter_ids))}", flush=True)
    # Sanity check: ensure distinct single-token ids matching A/B/C/D
    for ch, tid in zip(LETTERS, letter_ids):
        assert ch in tok.decode([tid]), f"Unexpected token for {ch}: {tid} -> {tok.decode([tid])!r}"

    scores_v2: dict = {"dev": {}}
    for t in TRACKS:
        rows = load_rows("dev", t, "all")
        lp_path = out_dir / f"logp_dev_{t}.csv"
        slp_path = out_dir / f"swaplogp_dev_{t}.csv"
        if lp_path.exists() and slp_path.exists():
            lp = read_logp(lp_path, rows)
            slp = read_logp(slp_path, rows)
            print(f"[zeroshot] {t}: loaded cached logp & swaplogp from disk", flush=True)
        else:
            srows = swap_rows(rows)
            lp = score_rows(model, tok, rows, letter_ids, device, bs=args.bs, tag=f"{t}-orig")
            slp = score_rows(model, tok, srows, letter_ids, device, bs=args.bs, tag=f"{t}-swap")
            write_logp(lp_path, rows, lp)
            write_logp(slp_path, rows, slp)
        scores_v2["dev"][t] = {
            "indep": {k: v for k, v in score("dev", t, decode(rows, lp, "indep")).items() if k != "confusion"},
            "selfswap": {k: v for k, v in score("dev", t, decode_selfswap(rows, lp, slp)).items() if k != "confusion"},
            "joint": {k: v for k, v in score("dev", t, decode(rows, lp, "joint")).items() if k != "confusion"},
        }
        print(
            f"[zeroshot] {t}: indep={100*scores_v2['dev'][t]['indep']['weighted_f1']:.1f}/"
            f"{100*scores_v2['dev'][t]['indep']['soft_cons']:.1f}/"
            f"{100*scores_v2['dev'][t]['indep']['hard_cons']:.1f}  "
            f"selfswap={100*scores_v2['dev'][t]['selfswap']['weighted_f1']:.1f}/"
            f"{100*scores_v2['dev'][t]['selfswap']['soft_cons']:.1f}/"
            f"{100*scores_v2['dev'][t]['selfswap']['hard_cons']:.1f}",
            flush=True,
        )

    (out_dir / "config.json").write_text(json.dumps({"model": args.model, "mode": "zeroshot", "letters": LETTERS}, indent=2) + "\n", encoding="utf-8")
    (out_dir / "scores_v2.json").write_text(json.dumps(scores_v2, indent=2) + "\n", encoding="utf-8")
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
    (out_dir / "train_log.json").write_text(
        json.dumps({"mode": "zeroshot", "peak_vram_gb": round(peak_gb, 2), "elapsed_s": round(time.time() - t0, 1)}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"done: {args.run_name} peak={peak_gb:.2f}GB {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
