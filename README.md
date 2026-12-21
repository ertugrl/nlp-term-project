# BLG505 Term Project — SemEval-2027 Task 2 (DiCo-NLI)

Directional-consistent fine-grained NLI over EN / ES / EU / mixed-language phrase pairs.
Task page: https://inigolopezgazpio.net/SemEval-2027-Task-2-DiCo-NLI/

**Approach.** Fine-tune a multilingual encoder (XLM-R, mDeBERTa-v3, NLI-pretrained mDeBERTa) as a
4-way directional classifier, then decode both directions of every reversible pair jointly:
`y* = argmax_y log p(y|a,b) + log p(Rev(y)|b,a)`, which makes predictions consistent by
construction. The reverse `(b,a)` of each instance is found from the phrases and their languages
only (no `pair_id`); instances without one are decoded independently. Also: a symmetric-KL
consistency loss, and cross-lingual transfer experiments.

**Project history, decisions, training details and the plan for the final report (in Turkish):**
[`HANDOFF.md`](HANDOFF.md).

## Layout

| Path | Content |
|---|---|
| `data/` | Official public train/dev CSVs (copied from the task repo) |
| `third_party/dico-nli/evaluation_functions/` | Official scorer (GPL-3.0, see `LICENSE`, upstream commit in `UPSTREAM_COMMIT`) |
| `src/dico/common.py` | Labels, reversal algebra, data loading, reverse lookup, decoders, official scoring |
| `src/train.py` | Fine-tuning; writes per-instance log-probs to `results/runs/<run>/` (weights only with `--save_model`) |
| `src/evaluate.py` | Decodes saved log-probs (`indep` / `joint` / `struct`), scores, seed-ensembles |
| `src/baselines.py` | Majority / random / constant-EQ / structure-only baselines |
| `src/analysis.py` | Pair-level error decomposition, NEGATIVE_OTHER detection, per-language scores |
| `src/make_tables.py` | `results/summary.md` (mean ± std over seeds) |
| `scripts/` | Experiment drivers (`run_main.sh`, `run_extra.sh`) |
| `report/` | ACL-format LaTeX report: English `main.tex` (submitted) and Turkish `main_tr.tex` (reference copy, tables via `make_latex.py --lang tr`); build with `tectonic -X compile <file> --outdir build` |

## Reproduce

```bash
/opt/homebrew/bin/python3.10 -m venv .venv && .venv/bin/pip install -r requirements.txt
PYTHONPATH=src .venv/bin/python src/sanity_check.py      # data/pairing checks
PYTHONPATH=src .venv/bin/python src/baselines.py
zsh scripts/run_main.sh                                   # E1/E2: 3 encoders x 4 tracks x 3 seeds
zsh scripts/run_extra.sh                                  # E2/E4/E5
PYTHONPATH=src .venv/bin/python src/evaluate.py && PYTHONPATH=src .venv/bin/python src/make_tables.py
PYTHONPATH=src .venv/bin/python src/analysis.py
```

Runs on an Apple M3 Pro (MPS, 18 GB): 3.5–6 min per monolingual run, 9–13 min per mixed-track run, ~19 min per pooled run.
Word embeddings are frozen by default to fit in memory (`--train_embeddings` to unfreeze).

## Model weights and training on another machine

- **No fine-tuned weights are in the repo, and none are needed.** Training starts from the public
  pretrained checkpoints, which `train.py` downloads from Hugging Face on first use
  (`FacebookAI/xlm-roberta-base`, `microsoft/mdeberta-v3-base`,
  `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`). Every reported number is
  recomputed from the per-instance log-probs in `results/runs/<run>/logp_*.csv`, which are in the
  repo. Each fine-tuned model is ~1.1 GB, more than GitHub's 100 MB file limit.
- To keep a new run's weights, add `--save_model`. The best-epoch model and tokenizer go to
  `models/<run_name>/`, which is gitignored. Load them with
  `AutoModelForSequenceClassification.from_pretrained("models/<run_name>")`.
- The device is picked automatically: MPS, then CUDA, then CPU. On Linux or Colab with a GPU:

  ```bash
  git clone https://github.com/ertugrl/nlp-term-project.git && cd nlp-term-project
  pip install -r requirements.txt
  export PYTHONPATH=src TOKENIZERS_PARALLELISM=false
  python src/sanity_check.py
  python src/train.py --model MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 \
    --train_tracks track1 --run_name new-xnli_track1_s1 --seed 1 --epochs 10 --lr 5e-5 --save_model
  python src/evaluate.py && python src/make_tables.py
  ```

- The `scripts/*.sh` drivers need zsh (`apt-get install -y zsh`); set `PY=python` to use the system
  interpreter instead of `.venv`.
- The drivers skip any run that already has `results/runs/<run>/train_log.json`. After cloning, every
  reported run is therefore skipped, so give new experiments new run names. Name a run
  `<config>_s<seed>` and `evaluate.py` also builds its seed ensemble. git and `evaluate.py` both
  ignore runs whose name starts with `_`, which makes such names useful for quick tests.
- Keep the defaults (frozen embeddings, `--bs 32`, `--max_len 64`) so new runs stay comparable with
  the reported ones. On other hardware, scores will differ slightly from ours because of GPU
  non-determinism.
- Known issue, kept for comparability: `steps_per_epoch` is computed as `ceil(len(fit)/bs)`.
  Group-aware batching produces 1–2% more batches than that, so the linear LR schedule reaches 0
  slightly before training ends. Every reported run has this. Fix it only if you also rerun the
  baselines you compare against.

## Protocol

- Model selection (epoch, LR) uses a 10% held-out slice of **train**, split by source `pair_id`
  (same pairs held out in every track). The public **dev** split is used as the test set.
- `struct` decoding exploits a dataset property (NEGATIVE_OTHER items are exactly the
  single-direction items) and is reported only as a diagnostic, not as our system.
