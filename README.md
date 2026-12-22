# Reproducing One-Shot RLVR for Foundation Model Reasoning

End-to-end reproduction and ablation study of **"Reinforcement Learning for Reasoning in Large Language Models with One Training Example"** (Wang et al., NeurIPS 2025, [arXiv:2504.20571](https://arxiv.org/abs/2504.20571)), adapted from the official [ypwang61/One-Shot-RLVR](https://github.com/ypwang61/One-Shot-RLVR) repository to run cleanly on **free Kaggle Tesla T4 GPUs (fp16, SDPA, TRL GRPOTrainer + PEFT LoRA)**.

---

## Headline Results (Tesla T4, `fp16`, `sdpa`, `max_new_tokens=1024`)

| Model | MATH500 (`temp=0`) | Boxed % | `acc \| boxed` | Truncated | AMC23 `avg@8` | AMC23 `pass@8` | AMC23 `acc \| boxed` | MATH500 `verify` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`Qwen2.5-Math-1.5B`) | 33.4% (`167/500`) | 54.8% | 60.9% | 44.6% | 25.62% | 67.5% | 40.4% | 80 |
| Format-Only Ablation (60 steps, LoRA) | 33.8% (`169/500`) | 57.4% | 58.9% | 41.6% | 24.06% | 62.5% | 39.1% | 87 |
| **Our 1-Shot RLVR (`pi1`, 100 steps, LoRA)** | **46.6%** (`233/500`) | **72.4%** | **64.4%** | **29.8%** | **35.62%** | **72.5%** | **51.4%** | **100** |
| Authors' HF (`ypwang61`, 8x A100) | 69.4% (`347/500`) | 88.4% | 78.5% | 13.8% | 43.12% | 80.0% | 55.2% | 248 |
| Paper Reported (`3072` max tokens) | 36.0% → 73.6% | — | — | — | — | — | — | — |

**Total Kaggle GPU usage across the entire reproduction:** `6.27 hrs` out of `30 hrs/week` free quota.

---

## Repository Structure

```text
rlvr-assessment/
├── src/
│   ├── constants.py             # Model IDs, exact pi1/pi13 examples, prompt template, paper metrics
│   ├── grading.py               # Boxed extraction, math normalization, numeric/SymPy equivalence
│   ├── data_loaders.py          # MATH500 / AMC23 loaders from official repo JSONL files
│   └── analyze_and_plot.py      # Generates plots/ and results/qualitative_examples.md
├── kaggle_jobs/
│   ├── 01_eval_baseline.py      # Kaggle Job 1: Pretrained baseline eval (MATH500 + AMC23)
│   ├── 02_train_oneshot_grpo.py # Kaggle Job 2: 1-Shot RLVR GRPO + LoRA on pi1 (100 steps)
│   ├── 03_train_format_only.py  # Kaggle Job 3: Format-only reward ablation (60 steps)
│   └── 04_eval_comparison.py    # Kaggle Job 4: Apples-to-apples eval of 3 checkpoints
├── results/
│   ├── baseline/                # baseline_eval.json (2.7 MB), baseline_summary.json
│   ├── training/                # CSV metrics, generation JSONLs, configs, both 73.9 MB LoRA adapters
│   ├── comparison/              # comparison_eval.json (7.7 MB), comparison_summary.json, per-model JSONs
│   └── qualitative_examples.md  # Side-by-side before/after audit
├── plots/
│   ├── reward_and_entropy_curves.png
│   ├── benchmark_comparison.png
│   └── error_breakdown.png
├── docs/
│   ├── REPORT.md                # Full technical report
│   └── PRESENTATION.md          # 12-slide presentation deck with speaker notes
└── external/One-Shot-RLVR/      # Official repo clone (gitignored)
```

---

## Reproducing Every Step

### 1. Local Setup (No GPU Needed)

```bash
git clone https://github.com/ypwang61/One-Shot-RLVR.git external/One-Shot-RLVR
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the 4 Kaggle GPU Jobs

Configure each script as a **private Python script** on Kaggle with **GPU: Tesla T4** and **Internet: ON**:

| Job | Script | Inputs | Key Outputs (`/kaggle/working/`) | Approx. Runtime |
|---|---|---|---|---:|
| Job 1 | `kaggle_jobs/01_eval_baseline.py` | Clones official repo automatically | `baseline_eval.json`, `baseline_summary.json` | ~35–52 min |
| Job 2 | `kaggle_jobs/02_train_oneshot_grpo.py` | Self-contained (`pi1` embedded) | `train_metrics.csv`, `train_generations.jsonl`, `train_config.json`, `checkpoint_oneshot_pi1/` | ~111 min |
| Job 3 | `kaggle_jobs/03_train_format_only.py` | Self-contained (`pi1` embedded) | `format_only_metrics.csv`, `format_only_generations.jsonl`, `format_only_config.json`, `checkpoint_format_only/` | ~79 min |
| Job 4 | `kaggle_jobs/04_eval_comparison.py` | Attach Job 2 & Job 3 notebook outputs | `comparison_eval.json`, `comparison_summary.json`, `eval_*.json` | ~112 min |

**Important T4 compatibility notes (already handled in the scripts):**
- Kaggle ships `torchao 0.10.0`, which causes `peft` to raise an `ImportError`; Jobs 2–4 uninstall `torchao` before loading `peft`.
- Kaggle may expose 2× T4 GPUs, which causes `trl.GRPOTrainer` to fail with an `nn.DataParallel` error; Jobs 2–3 set `CUDA_VISIBLE_DEVICES=0` before importing `torch`.
- Base weights are loaded in `fp16` with `attn_implementation="sdpa"` (no FlashAttention-2 / `bf16` on Turing T4); trainable LoRA weights are cast to `fp32` for stable `GradScaler` updates.
- Symbolic grading in `01_eval_baseline.py` (v2) and `04_eval_comparison.py` enforces a 2-second `SIGALRM` timeout around `latex2sympy2` and `sympy.simplify`.

### 3. Regenerate Plots & Qualitative Audit Locally

Download the Kaggle outputs into `results/baseline/`, `results/training/`, and `results/comparison/`, then run:

```bash
python3 src/analyze_and_plot.py
```

This regenerates all three PNGs in `plots/` and [results/qualitative_examples.md](results/qualitative_examples.md).

---

## Key Deliverables
- **Technical Report:** [docs/REPORT.md](docs/REPORT.md)
- **Presentation Deck (interactive HTML, 12 slides + speaker notes):** [docs/presentation.html](docs/presentation.html) ([Markdown source](docs/PRESENTATION.md))
- **Qualitative Before/After Audit:** [results/qualitative_examples.md](results/qualitative_examples.md)
- **Charts:** [reward_and_entropy_curves.png](plots/reward_and_entropy_curves.png), [benchmark_comparison.png](plots/benchmark_comparison.png), [error_breakdown.png](plots/error_breakdown.png)
