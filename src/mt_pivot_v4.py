"""Rule-1 compliant per-instance English translation pivot v2 (MT v2) for DiCo-NLI v4.

Upgrades v3's facebook/nllb-200-distilled-1.3B bridge to facebook/nllb-200-3.3B with
deterministic punctuation cleanup that removes the ~45.7% spurious trailing-period and
Moses-style spacing artifacts found in v3's nllb_to_en.json.

Every unique (lang, text) phrase is translated independently in isolation (no pair_id,
row order, or cross-row lookup), so the bridge is 100% Rule-1 compliant.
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
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from dico.common import RESULTS, TRACKS, load_rows
from mt_pivot import DEFAULT_CACHE_PATH as LEGACY_MT_CACHE
from mt_pivot import LANG_TO_NLLB, apply_mt_pivot, cache_key, load_mt_cache, save_mt_cache

DEFAULT_MT_V4_MODEL = "facebook/nllb-200-3.3B"
DEFAULT_MT_V4_CACHE = RESULTS / "mt_cache" / "nllb33b_clean_to_en.json"

_ABBREV_END_RE = re.compile(
    r"(?:^|\s)(?:U\.S|U\.K|Dr|Mr|Ms|Mrs|Jr|Sr|St|No|etc|e\.g|i\.e|vs|a\.m|p\.m)\.$",
    re.IGNORECASE,
)
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")
_CONTRACTION_SPACE_RE = re.compile(r"\s+('s|'t|n't|'re|'ve|'ll|'m|'d)\b", re.IGNORECASE)
_OPEN_PAREN_SPACE_RE = re.compile(r"\(\s+")
_CLOSE_PAREN_SPACE_RE = re.compile(r"\s+\)")
_MULTISPACE_RE = re.compile(r"\s+")


def clean_mt_phrase(orig: str, translated: str) -> str:
    """Deterministically normalize spacing and strip spurious trailing period."""
    s = _MULTISPACE_RE.sub(" ", translated).strip()
    s = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", s)
    s = _CONTRACTION_SPACE_RE.sub(r"\1", s)
    s = _OPEN_PAREN_SPACE_RE.sub("(", s)
    s = _CLOSE_PAREN_SPACE_RE.sub(")", s)
    s = _MULTISPACE_RE.sub(" ", s).strip()

    orig_r = orig.rstrip()
    orig_has_end_punct = orig_r.endswith((".", "!", "?"))
    if (
        not orig_has_end_punct
        and s.endswith(".")
        and not s.endswith("...")
        and not _ABBREV_END_RE.search(s)
    ):
        s = s[:-1].strip()
    return s


def trailing_period_stats(cache: dict[str, str]) -> dict[str, float | int]:
    total = len(cache)
    orig_no_punct = 0
    tr_adds_dot = 0
    for k, v in cache.items():
        if "|||" not in k:
            continue
        _, orig = k.split("|||", 1)
        if not orig.rstrip().endswith((".", "!", "?")):
            orig_no_punct += 1
            if v.rstrip().endswith(".") and not v.rstrip().endswith("..."):
                tr_adds_dot += 1
    pct = 100.0 * tr_adds_dot / max(orig_no_punct, 1)
    return {
        "total": total,
        "orig_no_punct": orig_no_punct,
        "tr_adds_dot": tr_adds_dot,
        "pct": round(pct, 2),
    }


@torch.no_grad()
def translate_phrases_v4(
    phrases_by_lang: dict[str, list[str]],
    mt_model_name: str = DEFAULT_MT_V4_MODEL,
    device: torch.device | None = None,
    bs: int = 96,
    num_beams: int = 4,
    max_new_tokens: int = 64,
    apply_clean: bool = True,
) -> tuple[dict[str, str], dict[str, str]]:
    """Return (cleaned_cache_delta, raw_cache_delta)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(mt_model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        mt_model_name,
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
    ).to(device)
    model.eval()
    eng_id = tok.convert_tokens_to_ids("eng_Latn")
    out_clean: dict[str, str] = {}
    out_raw: dict[str, str] = {}

    for lang, texts in sorted(phrases_by_lang.items()):
        if lang == "en" or not texts:
            continue
        src_code = LANG_TO_NLLB[lang]
        tok.src_lang = src_code
        t0 = time.time()
        ordered = sorted(set(texts), key=len)
        total_chunks = (len(ordered) + bs - 1) // bs
        for ci, s in enumerate(range(0, len(ordered), bs), start=1):
            chunk = ordered[s : s + bs]
            enc = tok(
                chunk,
                padding=True,
                truncation=True,
                max_length=96,
                return_tensors="pt",
            ).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                gen = model.generate(
                    **enc,
                    forced_bos_token_id=eng_id,
                    num_beams=num_beams,
                    max_new_tokens=max_new_tokens,
                )
            decoded = tok.batch_decode(gen, skip_special_tokens=True)
            for orig, tr in zip(chunk, decoded):
                raw_tr = tr.strip()
                k = cache_key(lang, orig)
                out_raw[k] = raw_tr
                out_clean[k] = clean_mt_phrase(orig, raw_tr) if apply_clean else raw_tr
            if ci == 1 or ci % 15 == 0 or ci == total_chunks:
                print(
                    f"[mt_pivot_v4] {lang}: {min(s + bs, len(ordered))}/{len(ordered)} ({time.time() - t0:.1f}s)",
                    flush=True,
                )
        print(
            f"[mt_pivot_v4] {mt_model_name}: translated {len(ordered)} unique '{lang}' phrases in {time.time() - t0:.1f}s",
            flush=True,
        )

    del model, tok
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out_clean, out_raw


def translate_rows_to_en_v4(
    rows: list[dict],
    cache: dict[str, str] | None = None,
    mt_model_name: str = DEFAULT_MT_V4_MODEL,
    device: torch.device | None = None,
    bs: int = 96,
    num_beams: int = 4,
) -> tuple[list[dict], dict[str, str]]:
    """Translate any missing non-EN phrases strictly per-instance with MT v2 cleanup."""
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
        new_clean, _ = translate_phrases_v4(
            missing,
            mt_model_name=mt_model_name,
            device=device,
            bs=bs,
            num_beams=num_beams,
            apply_clean=True,
        )
        cache.update(new_clean)
    return apply_mt_pivot(rows, cache), cache


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MT_V4_MODEL)
    p.add_argument("--cache_path", default=str(DEFAULT_MT_V4_CACHE))
    p.add_argument("--mirror_path", default=None, help="Optional backup path (e.g. Google Drive)")
    p.add_argument("--bs", type=int, default=96)
    p.add_argument("--num_beams", type=int, default=4)
    p.add_argument("--skip_existing", action="store_true")
    args = p.parse_args()

    cpath = Path(args.cache_path)
    mpath = Path(args.mirror_path) if args.mirror_path else None

    if mpath and mpath.exists() and not cpath.exists():
        cpath.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(mpath, cpath)
        print(f"[mt_pivot_v4] restored cache from mirror {mpath} -> {cpath}", flush=True)

    cache = load_mt_cache(cpath)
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
        f"[mt_pivot_v4] existing={len(cache)} | missing={ {k: len(v) for k, v in missing.items()} }",
        flush=True,
    )

    if args.skip_existing and not missing and cache:
        stats = trailing_period_stats(cache)
        print(f"[mt_pivot_v4] cache complete, skipping generation. stats={stats}", flush=True)
        if mpath and not mpath.exists():
            mpath.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cpath, mpath)
        return

    raw_stats = None
    if missing:
        new_clean, new_raw = translate_phrases_v4(
            missing,
            mt_model_name=args.model,
            bs=args.bs,
            num_beams=args.num_beams,
            apply_clean=True,
        )
        raw_stats = trailing_period_stats(new_raw)
        cache.update(new_clean)
        save_mt_cache(cache, cpath)
        if mpath:
            mpath.parent.mkdir(parents=True, exist_ok=True)
            save_mt_cache(cache, mpath)
            print(f"[mt_pivot_v4] mirrored cache -> {mpath}", flush=True)

    clean_stats = trailing_period_stats(cache)
    print(f"[mt_pivot_v4] saved {len(cache)} entries -> {cpath}", flush=True)
    if raw_stats is not None:
        print(f"[mt_pivot_v4] RAW   trailing-period artifact: {raw_stats}", flush=True)
    print(f"[mt_pivot_v4] CLEAN trailing-period artifact: {clean_stats}", flush=True)

    legacy = load_mt_cache(LEGACY_MT_CACHE) if LEGACY_MT_CACHE.exists() else {}
    if legacy:
        print(f"[mt_pivot_v4] LEGACY 1.3B trailing-period artifact: {trailing_period_stats(legacy)}", flush=True)

    for lg in ("es", "eu"):
        samples = [(k, v) for k, v in sorted(cache.items()) if k.startswith(f"{lg}|||")][:8]
        print(f"\n=== Sample {lg.upper()} -> EN (MT v2) ===")
        for k, v in samples:
            orig = k.split("|||", 1)[1]
            old = legacy.get(k)
            if old is not None:
                print(f"  {orig!r}  |  1.3B={old!r}  ==>  3.3B_clean={v!r}")
            else:
                print(f"  {orig!r}  ==>  3.3B_clean={v!r}")


if __name__ == "__main__":
    main()
