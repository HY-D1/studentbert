# StudentBERT

BERT-style pretrained foundation model for student learning sequences.

A transformer is pretrained on student interaction sequences, `(skill, correctness, response_time_bin)` tuples, with masked-interaction modeling, then fine-tuned for downstream educational tasks: knowledge tracing (next-step correctness), early-dropout prediction, and next-skill prediction. The research contribution is a systematic transferability study: what governs cross-dataset educational pretraining transfer, where the gains live (low-resource targets), where they vanish (full target scale), and a mechanistic account via masked-skill probing and objective ablation. The repository also holds the transferability-estimation experiments: frozen-feature scores (LogME, H-score, NLEEP, PARC and others) compared with fine-tuned rankings on knowledge tracing, NLP (Task 4) and image models, and their use in compute-limited model selection (RESULTS.md sections 12 to 14; corrections, follow-ups and later experiments in section 15).

**All headline numbers, per experiment, live in [`RESULTS.md`](RESULTS.md)**. Its base sections came from `analysis/collect_all_results.py`; sections 3.1, 8.1 and 10 were added by direct commits in July 2026, and every later section by an audited patch in `tools/patches/` (`patch_results_*.py`; section 0.1 by `complete_dataset_tables.py`, and 2.2, 3.2 and 3.3 by `add_nextskill_n3000_section.py`, `add_paired_seed_section.py` and `add_macrotop1_section.py`). The collector refuses to overwrite the added sections. Experiment index (week 6 only): [`EXPERIMENTS.md`](EXPERIMENTS.md).

## Datasets (7)

| Dataset | Students | Skills | Domain |
|---|---|---|---|
| ASSISTments 2017 | 1,708 | 102 | US math tutoring |
| EdNet KT1 | 441,997 | 142 | Korean TOEIC English prep |
| Junyi Academy | 61,442 | 1,326 | Taiwanese K-12 math |
| Algebra 2005 (KDD Cup) | 567 | 109 | Cognitive Tutor algebra |
| Bridge to Algebra 2006 (KDD Cup) | 1,130 | 492 | Cognitive Tutor algebra |
| ASSISTments 2009 | 3,119 | 123 | US math tutoring |
| Algebra 2006-2007 (KDD Cup) | 1,310 | 484 | Cognitive Tutor algebra |

Raw data is **never committed**. All data, checkpoints, and logs live on the Northeastern Explorer HPC under `/projects/algl/<user>/studentbert/{raw,processed,checkpoints,logs,code}`. Every dataset is preprocessed to an identical schema: `sequences.npz` (CSR-packed `student_ids/skill/correct/time_bin/offsets`), `skill_vocab.json`, `splits.json` (80/10/10 by student, seed 42), `vocab_stats.md`.

## Repository layout

```
studentbert/
├── src/
│   ├── data/               # dataset classes
│   ├── models/             # edubert, dkt, akt, saint_plus, saint_plus_shifted (time-leakage check)
│   ├── training/           # masking
│   ├── eval/               # AUC, ECE
│   ├── estimators/         # transferability estimators: LogME (with intercept, see
│   │                       #   docs/logme_intercept_note.md), H-score (plain, shrunk and
│   │                       #   regularized), NLEEP, PARC, TransRate, GBC, LEAD, causal KT features,
│   │                       #   target-sample protocol
│   ├── aio.py              # run_serial: await a sync call, one at a time in one worker thread
│   ├── rounding.py         # round_half_up: one Decimal rounding, ties away from zero
│   ├── decimal_mean.py     # exact Decimal mean of recorded values
│   └── utils.py            # device and seed helpers
├── scripts/                # preprocess_*.py, pretrain/finetune/downstream entry points,
│                           #   probe_edubert_v2.py, estimator scoring, Task 4 (NLP), checks,
│                           #   Paper B task scripts (c3_*, c6_*, c6x_*, d6_readout_kt, frozen_gold_kt, ...)
├── analysis/               # result collection, benchmark build, estimator evaluation,
│                           #   paper assets (make_paperA_assets.py, make_paperB_assets.py)
├── slurm/                  # archived sbatch job scripts
│   └── generators/         # gen_*.sh that emit one-condition-x-seed sbatch batches
├── tools/                  # cluster helpers: drip_submit / drip_multi, tg1_final_build,
│   │                       #   reversal_pipeline, move_failed_logs, check_inputs (exit 1 on a
│   │                       #   failed check), probe_rerun_info, run_finish_all, run_c6x, c6x_refits and
│   │                       #   run_c6x_seeds (Paper B vision extension), pilot gates, NLP rerun
│   │                       #   checks, split_results_by_paper, strip_skill_table
│   └── patches/            # audited one-shot patches to scripts, generators, .gitignore and
│                           #   RESULTS.md sections (kept for provenance)
├── configs/                # Paper B encoder recipes log; Task 4, C6, C7 and E1 published tables
├── docs/                   # design files committed before each pre-specified analysis;
│                           #   the 2026-10-20 pipeline results snapshot and its md5 manifest
├── tests/
├── RESULTS.md              # canonical consolidated results
├── PAPER_B_RESULTS.md, PAPER_C_RESULTS.md, SHARED_RESULTS.md, OTHER_RESULTS.md
│                           # verbatim copies of RESULTS.md sections by paper
│                           #   (tools/split_results_by_paper.py)
└── EXPERIMENTS.md          # experiment index (week 6 only)
```

## Setup

```bash
conda env create -f environment.yml     # or: pip install -r requirements.txt
conda activate studentbert
wandb login
pre-commit install
```

GPU runs require CUDA 12.1 builds of PyTorch (`torch 2.5.1+cu121`); cu130 wheels fall back to CPU on the cluster.

On the cluster, jobs do not use the `studentbert` env name: they call the absolute env `/projects/algl/<user>/envs/sb`, the scripts that load Hugging Face models (`scripts/task4_extract.py`, `task4_early_ft.py`, `task4_early_ft_det.py`, `c3_layer_mean_nlp_extract.py`; they need `transformers` and `datasets`) and `analysis/nlp_option1_supplement.py` (needs `datasets`) run in a separate env, `/projects/algl/<user>/envs/t4`, and the vision scripts (`scripts/c6_*.py`, `scripts/c6x_*.py`, `scripts/c5_vision.py`, `analysis/paperB_vision_*.py`, `analysis/qt_*.py`; they need `timm`, `torchvision` and Pillow) run in `/projects/algl/<user>/envs/qt`. `task4_score.py` and `task4_score_parc.py` need only the base env.

## Reproducing the pipeline

1. **Preprocess** a dataset to the shared schema: `scripts/preprocess_<dataset>.py` (EdNet: `scripts/preprocess_ednet_zip.py` reads directly from `EdNet-KT1.zip`, no extraction; the KDD Cup 2010 sets, Algebra 2005, Bridge to Algebra 2006 and Algebra 2006, use `scripts/preprocess_algebra2005.py --txt <file> --out_dir <dir>`, whose stats title follows `--out_dir`).
2. **Pretrain** the encoder: `scripts/pretrain_edubert.py` (masked-interaction MLM; predicts masked skill and correctness; `--objective {full,skill_only,correct_only}` for the ablation).
3. **Fine-tune / evaluate**: `scripts/finetune_edubert.py` (KT, causal attention mask at fine-tune) and `scripts/downstream_edubert.py` (`--task dropout|next_skill`, with `--window_censor` and `macro_top1` for leakage-safe dropout and frequency-normalized next-skill).
4. **Probe** representations: `scripts/probe_edubert_v2.py` (masked-skill decodability; v1 is deprecated as circular).
5. **Collect**: `analysis/collect_all_results.py` regenerates the base sections of `RESULTS.md` from logs (write to `RESULTS_generated.md` and diff; it refuses to overwrite the hand-added sections).

Cluster jobs are submitted via sbatch (see `slurm/` for the job scripts and their generators; RESULTS.md 15.4, item PO-8, lists the values for which the cross-check found no source, and 15.25 and 15.26 say which of them have a source, a new run or only a match); large sweeps are split one condition x seed per job. The pretraining, fine-tuning, downstream, probe and baseline scripts log to W&B project `StudentBERT`; the Task 4, C5, C6 and C6X scripts write local logs and files only.

## Evaluation conventions

3-seed minimum (8 seeds + paired bootstrap for high-variance comparisons); paired bootstrap 95% CIs for all key gaps; best-checkpoint-by-validation reported; leakage diagnostics (`scripts/check_dropout_leak.py`) required before any length-derived label is reported; macro and weighted OVR AUC plus macro-top1 for skewed multiclass targets.

## Baselines

DKT (Piech et al., 2015), AKT (Ghosh et al., 2020), SAINT+ (Shin et al., 2021, on SAINT, Choi et al., 2020), implemented in `src/models/` and run through `scripts/train_baseline.py` on identical splits.
