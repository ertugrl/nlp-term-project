"""Rule-1 compliant fragment-faithful LLM translation bridge (MT v3) for DiCo-NLI v4.

Replaces NLLB-200's sentence-completion hallucinations on short sub-sentential phrases
(e.g. '0,2 por ciento' -> '0,2% by weight', '% 0,39' -> '0.39 percent of the time')
using strictly per-instance greedy translation with open-weight instruction LLMs:
- Basque (eu -> en): HiTZ/Latxa-Llama-3.1-8B-Instruct (bf16 on A100-40GB)
- Spanish (es -> en): Qwen/Qwen2.5-14B-Instruct (4-bit on 40GB / bf16 on >=72GB)

Every unique (lang, text) phrase is translated completely in isolation (no pair_id,
row order, or cross-row lookup), guaranteeing 100% Rule-1 compliance.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import time
from pathlib import Path

if os.name == "nt":
    os.environ.setdefault("HF_HOME", r"D:\SemEval\hf_cache")
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", r"D:\SemEval\hf_cache\hub")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from dico.common import RESULTS, TRACKS, load_rows
from mt_pivot import DEFAULT_CACHE_PATH as LEGACY_MT_13B_CACHE
from mt_pivot import apply_mt_pivot, cache_key, load_mt_cache, save_mt_cache
from mt_pivot_v4 import DEFAULT_MT_V4_CACHE as NLLB33B_CACHE
from mt_pivot_v4 import clean_mt_phrase, trailing_period_stats
from train_llm_v4 import decide_load_in_4bit

DEFAULT_MT_V3_CACHE = RESULTS / "mt_cache" / "llm_clean_to_en.json"
DEFAULT_EU_MODEL = "HiTZ/Latxa-Llama-3.1-8B-Instruct"
DEFAULT_ES_MODEL = "Qwen/Qwen2.5-14B-Instruct"
LANG_NAMES = {"es": "Spanish", "eu": "Basque"}

_PREFIX_RE = re.compile(r"^(?:translation|english(?:\s+translation)?|output|answer)\s*:\s*", re.IGNORECASE)


def build_tr_prompt(tok, lang: str, text: str) -> str:
    lname = LANG_NAMES[lang]
    user_msg = (
        f"Translate this short {lname} phrase or fragment literally into English.\n"
        "Strict rules:\n"
        "- Output ONLY the English translation, nothing else.\n"
        "- Keep short phrases, numbers, percentages, and fragments as fragments; "
        "do NOT turn them into full sentences and do NOT invent extra words "
        "(like 'by weight', 'of the time', 'It is', or 'please').\n"
        "- Do NOT add explanations, notes, or quotation marks.\n"
        "- Do NOT add a trailing period unless the input ends with punctuation.\n\n"
        f"{lname}: {text}"
    )
    messages = [{"role": "user", "content": user_msg}]
    if hasattr(tok, "apply_chat_template") and tok.chat_template:
        try:
            return tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
    return user_msg + "\nEnglish:"


def postprocess_llm_tr(orig: str, raw_out: str) -> str:
    lines = [ln.strip() for ln in raw_out.splitlines() if ln.strip()]
    if not lines:
        return ""
    s = _PREFIX_RE.sub("", lines[0]).strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'", "`"):
        s = s[1:-1].strip()
    # Strip enclosing curly quotes if mirrored
    if len(s) >= 2 and s[0] == "\u201c" and s[-1] == "\u201d":
        s = s[1:-1].strip()
    return clean_mt_phrase(orig, s)


def load_gen_llm(model_name: str, quant: str = "auto"):
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    use_4bit = decide_load_in_4bit(model_name, quant)
    if use_4bit:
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
            dtype=torch.bfloat16,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map={"": 0},
            dtype=torch.bfloat16,
        )
    model.eval()
    model.config.pad_token_id = tok.pad_token_id
    return model, tok, use_4bit


@torch.no_grad()
def translate_lang_llm(
    lang: str,
    texts: list[str],
    model_name: str,
    fallback_cache: dict[str, str],
    bs: int = 48,
    quant: str = "auto",
    max_new_tokens: int = 48,
) -> tuple[dict[str, str], int]:
    if not texts:
        return {}, 0
    model, tok, use_4bit = load_gen_llm(model_name, quant=quant)
    print(
        f"[mt_pivot_llm] lang={lang} model={model_name} quant={'4bit' if use_4bit else 'bf16'} "
        f"n_unique={len(texts)} bs={bs}",
        flush=True,
    )
    t0 = time.time()
    ordered = sorted(set(texts), key=len)
    total_chunks = (len(ordered) + bs - 1) // bs
    out: dict[str, str] = {}
    n_fallback = 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for ci, s in enumerate(range(0, len(ordered), bs), start=1):
        chunk = ordered[s : s + bs]
        prompts = [build_tr_prompt(tok, lang, txt) for txt in chunk]
        enc = tok(
            prompts,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(device)
        in_len = enc["input_ids"].shape[1]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            gen = model.generate(
                **enc,
                do_sample=False,
                temperature=None,
                top_p=None,
                max_new_tokens=max_new_tokens,
                pad_token_id=tok.pad_token_id,
            )
        new_toks = gen[:, in_len:]
        decoded = tok.batch_decode(new_toks, skip_special_tokens=True)
        for orig, raw in zip(chunk, decoded):
            k = cache_key(lang, orig)
            tr = postprocess_llm_tr(orig, raw)
            max_ok_len = max(48, 4 * max(len(orig), 1))
            if not tr or len(tr) > max_ok_len:
                fb = fallback_cache.get(k)
                if fb:
                    tr = fb
                    n_fallback += 1
                elif not tr:
                    tr = orig.strip()
                    n_fallback += 1
            out[k] = tr
        if ci == 1 or ci % 15 == 0 or ci == total_chunks:
            print(
                f"[mt_pivot_llm] {lang}: {min(s + bs, len(ordered))}/{len(ordered)} "
                f"fb={n_fallback} ({time.time() - t0:.1f}s)",
                flush=True,
            )

    print(
        f"[mt_pivot_llm] DONE {lang}: {len(ordered)} phrases in {time.time() - t0:.1f}s (fallbacks={n_fallback})",
        flush=True,
    )
    del model, tok
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out, n_fallback


def translate_rows_to_en_llm(
    rows: list[dict],
    cache: dict[str, str] | None = None,
    eu_model: str = DEFAULT_EU_MODEL,
    es_model: str = DEFAULT_ES_MODEL,
    fallback_cache: dict[str, str] | None = None,
    bs_eu: int = 64,
    bs_es: int = 48,
) -> tuple[list[dict], dict[str, str]]:
    if cache is None:
        cache = {}
    if fallback_cache is None:
        fallback_cache = {}
    missing: dict[str, list[str]] = {"es": [], "eu": []}
    for r in rows:
        for l_col, t_col in (("text1_lang", "text1"), ("text2_lang", "text2")):
            lg = r[l_col]
            txt = r[t_col]
            if lg != "en" and cache_key(lg, txt) not in cache:
                missing.setdefault(lg, []).append(txt)
    for lg, mname, bs in (("eu", eu_model, bs_eu), ("es", es_model, bs_es)):
        vals = sorted(set(missing.get(lg, [])))
        if vals:
            delta, _ = translate_lang_llm(lg, vals, mname, fallback_cache, bs=bs)
            cache.update(delta)
    return apply_mt_pivot(rows, cache), cache


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cache_path", default=str(DEFAULT_MT_V3_CACHE))
    p.add_argument("--mirror_path", default=None)
    p.add_argument("--fallback_cache", default=str(NLLB33B_CACHE))
    p.add_argument("--eu_model", default=DEFAULT_EU_MODEL)
    p.add_argument("--es_model", default=DEFAULT_ES_MODEL)
    p.add_argument("--bs_eu", type=int, default=64)
    p.add_argument("--bs_es", type=int, default=48)
    p.add_argument("--quant", choices=["auto", "4bit", "bf16"], default="auto")
    p.add_argument("--skip_existing", action="store_true")
    args = p.parse_args()

    cpath = Path(args.cache_path)
    mpath = Path(args.mirror_path) if args.mirror_path else None
    fb_path = Path(args.fallback_cache) if args.fallback_cache else None

    if mpath and mpath.exists() and not cpath.exists():
        cpath.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(mpath, cpath)
        print(f"[mt_pivot_llm] restored cache from mirror {mpath} -> {cpath}", flush=True)

    cache = load_mt_cache(cpath)
    fb_cache = load_mt_cache(fb_path) if (fb_path and fb_path.exists()) else {}

    all_rows: list[dict] = []
    for split in ("train", "dev"):
        for t in TRACKS:
            all_rows.extend(load_rows(split, t, "all"))

    missing: dict[str, list[str]] = {"es": [], "eu": []}
    for r in all_rows:
        for l_col, t_col in (("text1_lang", "text1"), ("text2_lang", "text2")):
            lg = r[l_col]
            txt = r[t_col]
            if lg != "en" and cache_key(lg, txt) not in cache:
                missing.setdefault(lg, []).append(txt)
    missing = {k: sorted(set(v)) for k, v in missing.items() if v}

    print(
        f"[mt_pivot_llm] existing={len(cache)} | fallback={len(fb_cache)} | "
        f"missing={ {k: len(v) for k, v in missing.items()} }",
        flush=True,
    )

    if args.skip_existing and not missing and cache:
        print(f"[mt_pivot_llm] cache complete, skipping. stats={trailing_period_stats(cache)}", flush=True)
        if mpath and not mpath.exists():
            mpath.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cpath, mpath)
        return

    # Translate EU first (Latxa-8B), then ES (Qwen2.5-14B), saving checkpoint after each language
    total_fb = 0
    for lg, mname, bs in (("eu", args.eu_model, args.bs_eu), ("es", args.es_model, args.bs_es)):
        vals = missing.get(lg, [])
        if vals:
            delta, n_fb = translate_lang_llm(lg, vals, mname, fb_cache, bs=bs, quant=args.quant)
            total_fb += n_fb
            cache.update(delta)
            save_mt_cache(cache, cpath)
            if mpath:
                mpath.parent.mkdir(parents=True, exist_ok=True)
                save_mt_cache(cache, mpath)

    print(f"[mt_pivot_llm] saved {len(cache)} entries -> {cpath} (total_fallbacks={total_fb})", flush=True)
    print(f"[mt_pivot_llm] MT v3 trailing-period artifact: {trailing_period_stats(cache)}", flush=True)

    c13 = load_mt_cache(LEGACY_MT_13B_CACHE) if LEGACY_MT_13B_CACHE.exists() else {}
    c33 = fb_cache if fb_cache else (load_mt_cache(NLLB33B_CACHE) if NLLB33B_CACHE.exists() else {})
    for lg in ("es", "eu"):
        keys = [k for k in sorted(cache.keys()) if k.startswith(f"{lg}|||")][:10]
        print(f"\n=== Sample {lg.upper()} -> EN (1.3B vs 3.3B vs MT v3 LLM) ===")
        for k in keys:
            orig = k.split("|||", 1)[1]
            print(f"  {orig!r}  |  1.3B={c13.get(k)!r}  |  3.3B={c33.get(k)!r}  ==>  MTv3={cache[k]!r}")


if __name__ == "__main__":
    main()
