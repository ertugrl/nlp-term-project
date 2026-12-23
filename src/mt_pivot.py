"""Rule-1 compliant per-instance English translation pivot using NLLB-200.

Translates each unique (lang, text) phrase independently into English (spa_Latn/eus_Latn -> eng_Latn),
which is mathematically identical to translating each row's text1 and text2 in complete isolation.
No pair_id, row order, or cross-row matching is ever used.

Writes cache: results/mt_cache/nllb_to_en.json mapping "{lang}|||{text}" -> english_text.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

if os.name == "nt":
    os.environ.setdefault("HF_HOME", r"D:\SemEval\hf_cache")
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", r"D:\SemEval\hf_cache\hub")

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from dico.common import RESULTS, TRACKS, load_rows

DEFAULT_MT_MODEL = "facebook/nllb-200-distilled-1.3B"
DEFAULT_CACHE_PATH = RESULTS / "mt_cache" / "nllb_to_en.json"
LANG_TO_NLLB = {"es": "spa_Latn", "eu": "eus_Latn"}


def cache_key(lang: str, text: str) -> str:
    return f"{lang}|||{text}"


def load_mt_cache(path: Path = DEFAULT_CACHE_PATH) -> dict[str, str]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_mt_cache(cache: dict[str, str], path: Path = DEFAULT_CACHE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


@torch.no_grad()
def translate_phrases(
    phrases_by_lang: dict[str, list[str]],
    mt_model_name: str = DEFAULT_MT_MODEL,
    device: torch.device | None = None,
    bs: int = 64,
    num_beams: int = 4,
    max_new_tokens: int = 64,
) -> dict[str, str]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(mt_model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        mt_model_name,
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
    ).to(device)
    model.eval()
    eng_id = tok.convert_tokens_to_ids("eng_Latn")
    out: dict[str, str] = {}

    for lang, texts in sorted(phrases_by_lang.items()):
        if lang == "en" or not texts:
            continue
        src_code = LANG_TO_NLLB[lang]
        tok.src_lang = src_code
        t0 = time.time()
        # Sort by length for minimal padding and faster beam search
        ordered = sorted(set(texts), key=len)
        total_chunks = (len(ordered) + bs - 1) // bs
        for ci, s in enumerate(range(0, len(ordered), bs), start=1):
            chunk = ordered[s : s + bs]
            enc = tok(chunk, padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                gen = model.generate(
                    **enc,
                    forced_bos_token_id=eng_id,
                    num_beams=num_beams,
                    max_new_tokens=max_new_tokens,
                )
            decoded = tok.batch_decode(gen, skip_special_tokens=True)
            for orig, tr in zip(chunk, decoded):
                out[cache_key(lang, orig)] = tr.strip()
            if ci == 1 or ci % 25 == 0 or ci == total_chunks:
                print(f"[mt_pivot] {lang}: {min(s+bs, len(ordered))}/{len(ordered)} ({time.time()-t0:.1f}s)", flush=True)
        print(f"[mt_pivot] {mt_model_name}: translated {len(ordered)} unique '{lang}' phrases in {time.time()-t0:.1f}s", flush=True)

    del model, tok
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def apply_mt_pivot(rows: list[dict], cache: dict[str, str]) -> list[dict]:
    """Return a copy of rows with non-EN text1/text2 replaced by per-instance cached EN translations."""
    out = []
    for r in rows:
        nr = dict(r)
        if nr["text1_lang"] != "en":
            k1 = cache_key(nr["text1_lang"], nr["text1"])
            nr["text1"] = cache[k1]
            nr["text1_lang"] = "en"
        if nr["text2_lang"] != "en":
            k2 = cache_key(nr["text2_lang"], nr["text2"])
            nr["text2"] = cache[k2]
            nr["text2_lang"] = "en"
        out.append(nr)
    return out


def translate_rows_to_en(
    rows: list[dict],
    cache: dict[str, str] | None = None,
    mt_model_name: str = DEFAULT_MT_MODEL,
    device: torch.device | None = None,
    bs: int = 64,
    num_beams: int = 4,
) -> tuple[list[dict], dict[str, str]]:
    """Translate any missing non-EN phrases in rows strictly per-instance and return pivoted rows."""
    if cache is None:
        cache = {}
    missing: dict[str, list[str]] = {"es": [], "eu": []}
    for r in rows:
        for l_col, t_col in (("text1_lang", "text1"), ("text2_lang", "text2")):
            lg = r[l_col]
            txt = r[t_col]
            if lg != "en" and cache_key(lg, txt) not in cache:
                missing.setdefault(lg, []).append(txt)
    missing = {k: list(set(v)) for k, v in missing.items() if v}
    if missing:
        new_tr = translate_phrases(missing, mt_model_name=mt_model_name, device=device, bs=bs, num_beams=num_beams)
        cache.update(new_tr)
    return apply_mt_pivot(rows, cache), cache


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MT_MODEL)
    p.add_argument("--cache_path", default=str(DEFAULT_CACHE_PATH))
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--num_beams", type=int, default=4)
    args = p.parse_args()

    cpath = Path(args.cache_path)
    cache = load_mt_cache(cpath)
    all_rows = []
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
    print(f"[mt_pivot] existing cache={len(cache)} | missing={ {k: len(v) for k, v in missing.items()} }", flush=True)
    if missing:
        new_tr = translate_phrases(missing, mt_model_name=args.model, bs=args.bs, num_beams=args.num_beams)
        cache.update(new_tr)
        save_mt_cache(cache, cpath)
    print(f"[mt_pivot] saved total {len(cache)} entries -> {cpath}", flush=True)
    for lg in ("es", "eu"):
        samples = [(k.split("|||", 1)[1], v) for k, v in cache.items() if k.startswith(f"{lg}|||")][:8]
        print(f"\n=== Sample {lg.upper()} -> EN ===")
        for orig, tr in samples:
            print(f"  {orig}  ==>  {tr}")


if __name__ == "__main__":
    main()
