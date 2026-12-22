# Reproducing One-Shot RLVR for Foundation Model Reasoning

**Paper:** *Reinforcement Learning for Reasoning in Large Language Models with One Training Example* (Wang et al., NeurIPS 2025, [arXiv:2504.20571](https://arxiv.org/abs/2504.20571))  
**Official Repository:** [ypwang61/One-Shot-RLVR](https://github.com/ypwang61/One-Shot-RLVR)  
**Base Model:** `Qwen/Qwen2.5-Math-1.5B`  
**Compute Used:** Free Kaggle Tesla T4 GPUs (`6.27 hrs` total across all 4 jobs)

---

## 1. Executive Summary

Using only **a single math problem (`pi1`)**, **100 GRPO steps**, and **PEFT LoRA (`r=16, alpha=32`, 1.18% trainable parameters)** on a single free Tesla T4 GPU:
- **MATH500 (`temp=0`, 1024 max tokens)** jumped from **`33.4%` (`167/500`) → `46.6%` (`233/500`, `+13.2 pp`)**.
- **AMC23 (`temp=0.6`, 8 samples/problem)** jumped from **`25.62%` → `35.62%` `avg@8` (`+10.0 pp`)** and **`67.5%` → `72.5%` `pass@8` (`+5.0 pp`)**.
- A matched **Format-Only RLVR ablation** (rewarding only valid `\boxed{...}` presence for 60 steps) achieved **`33.8%` (`+0.4 pp`) on MATH500**, **`24.06%` (`-1.56 pp`) on AMC23 `avg@8`**, and **`62.5%` (`-5.0 pp`) on AMC23 `pass@8`**, confirming that formatting pressure alone does *not* reproduce the reasoning gains.
- Evaluating the **authors' full-parameter 8× A100 checkpoint** (`ypwang61/One-Shot-RLVR-Qwen2.5-Math-1.5B-pi1`) under the exact same 1024-token T4 evaluator achieved **`69.4%` on MATH500** (`+36.0 pp`), **`43.12%` AMC23 `avg@8`**, and **`80.0%` AMC23 `pass@8`** — closing almost the entire gap to the paper's published `73.6%` (at 3072 tokens).

---

## 2. Paper Methodology & Theoretical Foundations

### 2.1 One-Shot Data Selection (`DSR-sub` & Historical Variance)
The authors construct a 1,209-problem pool (`DSR-sub`) sampled from `DeepScaleR-Preview-Dataset` and rank problems by the **standard deviation of historical rollout accuracy** during an RL run (recorded in `data/acc_step_500.json`). Problems that are *neither* always solved nor always failed maximize policy-gradient variance and learning signal.

From our inspection of `external/One-Shot-RLVR/data/`:
- **`pi1`** (`pi1_r128.parquet`, `dsr_index=124`, `std=0.4068`, `mean=0.4410` over 53 logged steps): Wind pressure sail variation word problem; **label in `DSR-sub`: `12.8`**.
- **`pi13`** (`pi13_r128.parquet`, `dsr_index=682`, `std=0.2726`, `mean=0.5486` over 54 logged steps): Circle through 3 points and chord length $|AB|=4$ line slope problem; **label: `\frac{4}{3}`**.

> **Dataset label discovery:** Solving `pi1` analytically gives $P = k A V^3 \implies k = \frac{4}{2 \cdot 8^3} = \frac{1}{256}$, so for $P=32, A=4$, $V^3 = 2048 \implies V = 8\sqrt[3]{4} \approx 12.6992$. Thus `DSR-sub`'s official ground truth **`12.8`** is a slightly rounded/noisy label (~0.8% off). Section 5 documents how GRPO empirically drove our model *away* from `12.7` toward `12.8`.

### 2.2 Verifiable Rewards & Repository Reward Routing
In RLVR, a deterministic rule-based verifier maps each generated response $y$ to a binary outcome reward $r(y, y^*) \in \{0, 1\}$.

In the official repository:
- `verl/trainer/main_ppo.py` overrides the default reward router for Qwen and Llama models to call `deepscaler.compute_score` with default `use_think=False`, extracting the last `\boxed{...}` answer and checking equivalence via `grade_answer_mathd` or `grade_answer_sympy`. (Note: calling `_default_compute_score` in `verl/utils/reward_score/__init__.py` directly passes `use_think=True`, which would require `<think>...</think>` tags.)
- `Qwen2.5-Eval/evaluation/grader.py` performs numerical tolerance matching (`isclose`) plus symbolic comparison via `latex2sympy2` and `sympy`.
- Our standalone evaluator (`kaggle_jobs/01_eval_baseline.py` & `04_eval_comparison.py`) mirrors this logic with Hendrycks-style normalization, numeric/fraction comparison (`tol=1e-4`), `latex2sympy2`/`sympy` fallback, and a strict 2-second `SIGALRM` timeout to prevent symbolic hangs.

### 2.3 GRPO vs. PPO, Policy Gradients & Entropy Regularization
- **PPO** trains a separate critic/value network $V_\phi(s)$ to estimate token-level advantages via Generalized Advantage Estimation (GAE), doubling GPU memory overhead.
- **GRPO (Group Relative Policy Optimization)** removes the critic entirely. For each prompt $x$, it samples a group of $G$ rollouts $\{y_1, \dots, y_G\} \sim \pi_{\theta_{\text{old}}}(\cdot \mid x)$, computes binary verifiable rewards $r_i$, and normalizes advantages *within the group*:
  $$\hat{A}_i = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\}) + \epsilon}$$
  The clipped surrogate objective combines policy gradient, a low-variance KL penalty toward the frozen reference policy $\pi_{\text{ref}}$, and an entropy bonus:
  $$\mathcal{L}(\theta) = -\frac{1}{G}\sum_{i=1}^G \min\left(\rho_i \hat{A}_i,\, \text{clip}(\rho_i, 1-\varepsilon, 1+\varepsilon)\hat{A}_i\right) + \beta\, D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) - \alpha\, \mathcal{H}(\pi_\theta)$$
- **Role of each term:**
  - **Policy gradient** concentrates probability mass on verifiable reasoning patterns (clean step-by-step derivations, algebraic checking, terminating with `\boxed{}`).
  - **KL penalty ($\beta = 0.001$)** anchors the policy close to the pretrained base model, preventing catastrophic forgetting across unseen math domains.
  - **Entropy regularization ($\alpha = 0.001$)** maintains exploration across diverse trajectories so a single training prompt does not trigger premature collapse to a single greedy path.

### 2.4 Why Can One Example Improve Multi-Benchmark Reasoning?
1. **Eliciting latent pretraining priors:** `Qwen2.5-Math-1.5B` already knows vast mathematical knowledge from pretraining. On AMC23, our baseline achieves **`avg@8 = 25.62%`** yet **`pass@8 = 67.50%`** — proving the correct solution already lies inside its sampling distribution on two-thirds of competition problems!
2. **Domain-agnostic reward signal:** Although trained on one wind-velocity word problem, the positive advantage reinforces *general* mathematical habits: structured multi-step algebra, self-verification (`verify`, `check`), avoiding degenerate repetition loops, and stopping cleanly with `\boxed{}`.
3. **Post-saturation generalization:** Even after training accuracy on `pi1` saturates to `1.0`, the entropy bonus and KL-constrained updates keep sharpening token probabilities and pruning failure modes — a phenomenon the paper documents up to ~1,400–2,000 steps.

---

## 3. Experimental Setup & Hardware Deviations

| Parameter | Official Paper / Repo (`training_1.5b_pi1_r128.sh`) | Our Kaggle T4 Reproduction | Reason for Deviation |
|---|---|---|---|
| Hardware | `8 × A100` GPUs | `1 × Tesla T4` (16 GB, CC 7.5) | Free-tier compute constraint |
| Framework | `verl` + `ray` + `vllm==0.6.3` | `trl==1.20.0` `GRPOTrainer` + `peft` | `verl`/`vllm` stack exceeds T4 VRAM |
| Precision / Attention | `bfloat16` + FlashAttention-2 (`XFORMERS`) | `float16` base (`fp32` LoRA) + `sdpa` | Turing T4 lacks native `bf16` & FA2 |
| Trainable Params | Full-parameter (1.5B, 100%) | LoRA `r=16, alpha=32` (18.46M, 1.18%) | Fits 16 GB VRAM without OOM |
| Learning Rate | `1e-6` (constant) | `2e-5` (constant) | Standard LoRA scaling (20× full-FT) |
| Batch / Rollouts | `train_batch_size=128`, `n=8` | `per_device=4`, `grad_accum=2`, `n=4` | Effective 8 rollouts/step within T4 memory |
| Max Response Length | `3072` tokens | `1024` tokens (train & eval) | Bounds runtime & VRAM on T4 |
| KL / Entropy / Temp | `kl=0.001`, `ent=0.001`, `temp=0.6` | `beta=0.001`, `entropy_coef=0.001`, `temp=0.6` | Exact match to paper |
| Training Steps | `2000` steps | `100` steps (`pi1`), `60` steps (format-only) | ~20× fewer steps (~3.2 hrs combined T4) |
| Eval Benchmarks | 6 benchmarks (MATH500, AIME24/25, AMC23, Minerva, OlympiadBench) | MATH500 (`500`, `temp=0`) + AMC23 (`40×8`, `temp=0.6`) | Fast reproducible comparison under quota |

---

## 4. Main Results & Comparison Against Published Benchmarks

### 4.1 Overall Benchmark Performance (`max_new_tokens=1024`, Tesla T4, `fp16`, `sdpa`)

| Model | MATH500 (`temp=0`) | Boxed % | `acc \| boxed` | Truncated (%) | Avg Tokens | AMC23 `avg@8` | AMC23 `pass@8` | AMC23 `acc \| boxed` | MATH500 `verify` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`Qwen2.5-Math-1.5B`) | 33.4% (`167/500`) | 54.8% | 60.9% | 44.6% | 769.2 | 25.62% | 67.5% | 40.4% | 80 |
| Format-Only LoRA (60 steps) | 33.8% (`169/500`, `+0.4`) | 57.4% | 58.9% | 41.6% | 751.1 | 24.06% (`-1.56`) | 62.5% (`-5.0`) | 39.1% | 87 |
| **Our 1-Shot `pi1` LoRA (100 steps)** | **46.6%** (`233/500`, **`+13.2`**) | 72.4% | **64.4%** | 29.8% | 678.4 | **35.62%** (`+10.0`) | **72.5%** (`+5.0`) | **51.4%** | 100 |
| **Authors' HF `pi1` (8× A100)** | **69.4%** (`347/500`, **`+36.0`**) | 88.4% | **78.5%** | 13.8% | 613.9 | **43.12%** (`+17.5`) | **80.0%** (`+12.5`) | **55.2%** | **248** |
| *Paper reported (3072 tokens)* | *36.0% → 73.6% (`+37.6`)* | — | — | — | — | — | — | — | — |

*(Note: Paper reports a 6-benchmark average rising from `17.6%` → `35.7%` under 3072 tokens and full-parameter 8× A100 training.)*

![Benchmark Comparison](../plots/benchmark_comparison.png)

### 4.2 Explaining the Gap Between Reproduced and Published Results
Two clean, measurable factors account for the entire gap:
1. **Evaluation length cap (`1024` vs. `3072` tokens):** Even the authors' exact HF checkpoint drops from its reported `73.6%` to **`69.4%`** (`-4.2 pp`) at `max_new_tokens=1024` (`13.8%` of responses truncated), and our baseline drops from `36.0%` to **`33.4%`** (`-2.6 pp`).
2. **Training scale & capacity (`100` LoRA steps vs. `2000` full-parameter steps):** Our 100-step LoRA run (`1.18%` params, `800` rollouts) already achieved **`+13.2 pp` MATH500** (`37%` of the authors' `+36.0 pp` gain under identical eval) and **`+10.0 pp` AMC23 `avg@8`** (`57%` of the authors' `+17.5 pp` gain!) with only **`~0.5%`** of the authors' rollout budget.

### 4.3 MATH500 Accuracy by Difficulty Level

| Level | Baseline | Format-Only | Our 1-Shot `pi1` | Authors' HF `pi1` |
|---|---:|---:|---:|---:|
| Level 1 (`n=43`) | 27.9% | 34.9% | **44.2%** | **90.7%** |
| Level 2 (`n=90`) | 36.7% | 38.9% | **53.3%** | **83.3%** |
| Level 3 (`n=105`) | 34.3% | 37.1% | **56.2%** | **84.8%** |
| Level 4 (`n=128`) | 35.2% | 35.2% | **50.0%** | **66.4%** |
| Level 5 (`n=134`) | 30.6% | 26.1% | **32.1%** | **44.0%** |

Notice how **Format-Only actually degrades Level 5 accuracy (`30.6% → 26.1%`)**, whereas **One-Shot RLVR lifts every single difficulty level**, with the largest gains on Levels 1–4 where base models already hold latent competence.

---

## 5. Training Dynamics & Format-Only Ablation

![Training Dynamics](../plots/reward_and_entropy_curves.png)

| Training Metric | One-Shot RLVR (`pi1`, 100 steps) | Format-Only Ablation (60 steps) |
|---|---:|---:|
| Wall-clock runtime | `6672.4s` (`111.2 min`) | `4718.1s` (`78.6 min`) |
| Step 1 → Final reward | `0.00` → `1.00` | `0.875` → `1.00` |
| Mean reward / steps at `1.0` | `0.718` (`34/100`) | `0.988` (`54/60`) |
| Steps with `reward_std > 0` | **`59 / 100`** | **`6 / 60`** |
| Mean / Max KL drift | **`0.00709`** / **`0.03190`** | `0.00192` / `0.00528` |
| Mean token entropy | `0.0901` (`0.0624` – `0.1266`) | `0.0900` (`0.0776` – `0.1068`) |
| Mean completion length | `547.4` tokens (`459.9` – `673.2`) | `590.2` tokens (`507.0` – `736.2`) |
| Top extracted answers (sample #0/step) | **`12.8` (70×)**, `None` (12×), `12.7` (3×) | **`12.7` (31×)**, `12.70` (12×), `12.700` (3×) |

### Key Observation: Noisy Label Steering (`12.7` → `12.8`)
In `format_only_generations.jsonl`, the model naturally solves `pi1` to the mathematically correct value **`12.7` / `12.70` / `12.700` (`46/60 = 76.7%`)**. Under `verifiable_math_reward` against `DSR-sub`'s official label **`12.8`**, GRPO receives non-zero variance on `59/100` steps, shifts **3.7× further in KL** (`0.00709` vs. `0.00192`), and steers the policy to output **`12.8` (`70/100` logged steps)**. Remarkably, despite this noisy target label, generalization across MATH500 and AMC23 still surged by **`+13.2 pp`** and **`+10.0 pp`** — reinforcing the paper's thesis that *the RLVR optimization structure and format/verification elicitation* drive much of the benefit, even with an imperfect single example.

---

## 6. Format Fixes vs. Genuine Reasoning Gains

![Error Breakdown](../plots/error_breakdown.png)

Our evidence shows **both mechanisms contribute meaningfully — and neither explains the whole story alone**:

1. **Truncation & formatting stabilization is real and large:**
   - In the baseline, **`217 of 226` MATH500 format failures hit the 1024-token truncation cap**.
   - On `oneshot_pi1`, **`70 of 78`** gained MATH500 problems came from previously unboxed/truncated baseline responses (`50` were truncated baseline responses that `format_only` also failed!). For `author_hf_pi1`, **`167 of 195`** gained items were previously unboxed.
   - Mean completion length fell `769.2 → 678.4` (`oneshot_pi1`) → `613.9` (`author_hf_pi1`), and truncation dropped `44.6% → 29.8% → 13.8%`.

2. **Genuine reasoning & self-verification gains are also real and unmistakable:**
   - Conditioning *only* on responses that already produced a `\boxed{}` answer (`acc | boxed`):
     - **MATH500:** `60.9%` (Base) → **`58.9%` (Format-Only, `-2.0 pp`)** → **`64.4%` (Our `pi1`, `+3.5 pp`)** → **`78.5%` (Authors' `pi1`, `+17.6 pp`)**.
     - **AMC23:** `40.4%` (Base) → **`39.1%` (Format-Only, `-1.3 pp`)** → **`51.4%` (Our `pi1`, `+11.0 pp`)** → **`55.2%` (Authors' `pi1`, `+14.8 pp`)**.
   - **Direct wrong-boxed → correct reversals:** `8` problems for our `pi1` and `28` problems for authors' `pi1` (vs. only `3` for `format_only`, offset by `20` regressions).
   - **Self-verification frequency:** `verify` mentions jump `80` → `87` (`format_only`) → `100` (`oneshot_pi1`) → **`248` (`author_hf_pi1`, >3×!)**.
   - See verbatim side-by-side excerpts in [results/qualitative_examples.md](../results/qualitative_examples.md) (e.g., `test/intermediate_algebra/337.json` where Baseline boxes `10` with 0 reflection, while both `oneshot_pi1` and `author_hf_pi1` verify and recover **`22`**).

---

## 7. Technical Challenges, Overfitting & Reproducibility Limitations

### Engineering Issues Encountered & Resolved
1. **`torchao 0.10.0` incompatibility on Kaggle Python 3.13:** `peft` raised `ImportError` inside `get_peft_model()` until `torchao` was uninstalled prior to importing `peft`.
2. **`nn.DataParallel` error on 2× T4:** `trl.GRPOTrainer` rejects `DataParallel` when multiple GPUs are visible; resolved via `CUDA_VISIBLE_DEVICES=0` before importing `torch`.
3. **`fp16` AMP stability on Turing T4:** Frozen base weights kept in `fp16` (3.1 GB) while trainable LoRA parameters cast to `fp32` (74 MB) with `enable_input_require_grads()`, avoiding `Attempting to unscale FP16 gradients` crashes.
4. **TRL API drift (`trl 1.20.0`):** `max_prompt_length` was dropped dynamically via `inspect.signature` filtering; all other keys (`entropy_coef`, `beta`, `temperature`, `fp16`, `max_completion_length`) were accepted natively.
5. **Symbolic grading hang risk & MCP blind spots:** Added a 2-second `SIGALRM` timeout on `latex2sympy2`/`sympy.simplify` and length-sorted batching (`batch_size=32`), cutting per-model evaluation time from `52 min` → `~37 min`. Kaggle MCP does not stream live logs while a kernel runs; we avoided blind retries after an initial v2 baseline launch (promptly canceled).

### Limitations & Overfitting Risks
- **Overfitting & regressions:** Even at 100 steps, our `pi1` run regressed on `12` previously-correct MATH500 problems (authors' HF regressed on `15`), including Level-1 over-thinking/truncation (`test/prealgebra/996.json`) and symbolic substitution errors (`test/intermediate_algebra/1566.json`). Training past saturation eventually degrades out-of-distribution performance as KL grows.
- **Reward label noise:** `pi1`'s official label `12.8` differs from exact $8\sqrt[3]{4} \approx 12.6992$. Using a single noisy example risks reinforcing spurious arithmetic rounding under longer runs.
- **Entropy decline near step 100:** Our `pi1` entropy gently declined from `~0.105` (step 10) toward `0.062` (step 100) as `reward` stayed at `1.0`, signaling early narrowing of exploration under `entropy_coef=0.001`.
- **Single-seed, 2-benchmark scope:** Only `pi1` was trained (not `pi13` or random-example controls), and AIME24/25, Minerva, and OlympiadBench were omitted to stay inside a ~6-hour GPU budget.
- **Non-native base instruction format:** `Qwen2.5-Math-1.5B` is a pretrained base model evaluated under `qwen25-math-cot` with a 1024-token ceiling, which exaggerates truncation vs. 3072+ token evaluations.

---

## 8. Reproducibility & Artifacts
- **Baseline:** [results/baseline/baseline_summary.json](../results/baseline/baseline_summary.json), `baseline_eval.json`
- **Training:** [results/training/train_metrics.csv](../results/training/train_metrics.csv), `format_only_metrics.csv`, `*_generations.jsonl`, `*_config.json`, both LoRA adapters
- **Comparison:** [results/comparison/comparison_summary.json](../results/comparison/comparison_summary.json), `comparison_eval.json`
- **Qualitative Audit:** [results/qualitative_examples.md](../results/qualitative_examples.md)
- **Plots:** [reward_and_entropy_curves.png](../plots/reward_and_entropy_curves.png), [benchmark_comparison.png](../plots/benchmark_comparison.png), [error_breakdown.png](../plots/error_breakdown.png)
