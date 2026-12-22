# Reproducing One-Shot RLVR for Foundation Model Reasoning

**Presentation Deck — 12 Slides with Speaker Notes**  
*NeurIPS 2025 Paper (`arXiv:2504.20571`) · `Qwen/Qwen2.5-Math-1.5B` · Kaggle Tesla T4 Reproduction*

---

## Slide 1 — Title & Context
**One Training Example Is Enough to Unlock Math Reasoning**
- Reproducing *Reinforcement Learning for Reasoning in Large Language Models with One Training Example* (Wang et al., NeurIPS 2025)
- Base Model: `Qwen/Qwen2.5-Math-1.5B`
- Hardware Adaptation: Free **Kaggle Tesla T4** (`fp16`, SDPA, TRL `GRPOTrainer`, PEFT LoRA)
- Total Compute: **6.27 GPU hours** across 4 reproducible jobs

> **Speaker Notes:** Welcome everyone. Today I'll walk through my end-to-end reproduction of One-Shot RLVR on free Kaggle T4 GPUs. Instead of stopping at running scripts, we built a controlled format-only ablation, audited individual failures, evaluated the authors' 8× A100 checkpoint side by side, and uncovered a surprising dataset-label finding in `pi1`.

---

## Slide 2 — What Did the Paper Claim?
- Traditional RLVR trains on tens of thousands of verifiable math problems.
- Wang et al. (NeurIPS 2025) show **1 carefully selected example (`pi1`)** dramatically lifts reasoning:
  - **MATH500:** `36.0% → 73.6%` (`+37.6 pp`)
  - **6-benchmark average:** `17.6% → 35.7%` (`+18.1 pp`)
- Key claim: *Reinforcement learning mostly elicits latent knowledge already inside the pretrained model.*

> **Speaker Notes:** This paper challenges the assumption that RLVR requires massive datasets. Using a single wind-velocity problem, the authors pushed Qwen2.5-Math-1.5B from 36% to nearly 74% on MATH500.

---

## Slide 3 — How One-Shot RLVR Works (GRPO + Verifiable Rewards)
- **No critic network** (unlike PPO): sample `G` rollouts per prompt and normalize rewards within the group:
  $$\hat{A}_i = \frac{r_i - \mu_r}{\sigma_r + \epsilon}$$
- **Verifiable binary reward:** `1.0` if last `\boxed{...}` matches ground truth (math normalization + numeric/SymPy), else `0.0`.
- **Two stabilizers prevent collapse:**
  - **KL penalty** (`β = 0.001`) keeps weights near the pretrained base model.
  - **Entropy bonus** (`α = 0.001`) preserves exploration even after accuracy hits `100%`.

> **Speaker Notes:** GRPO is dramatically cheaper than PPO because it removes the value model. On a single prompt, group normalization creates positive advantage for correct reasoning paths and negative advantage for broken or looping paths, while KL and entropy stop the model from collapsing to one rigid output.

---

## Slide 4 — Selecting `pi1` (and a Surprising Label Discovery!)
- Selected from `DSR-sub` (`1,209` problems) by **highest historical accuracy standard deviation** (`std = 0.4068`, `mean = 0.4410`).
- **Problem `pi1`:** Wind sail pressure $P \propto A V^3$; given $(V=8, A=2, P=4)$, find $V$ at $(A=4, P=32)$.
- **Exact math answer:** $V = 8\sqrt[3]{4} \approx \mathbf{12.6992}$
- **Official `DSR-sub` label:** **`12.8`** (~0.8% noisy/rounded label!)

> **Speaker Notes:** While inspecting the parquet bytes in Phase 1, we noticed the official ground truth for `pi1` is `12.8` rather than `12.7`. That gave us a built-in scientific test during training: would GRPO steer our model away from the true answer toward `12.8`? Spoiler: it did!

---

## Slide 5 — Adapting 8× A100 `verl` to Free Kaggle T4
| Setting | Official Repo (`8× A100`) | Our Kaggle T4 Setup |
|---|---|---|
| Stack | `verl` + `ray` + `vllm` | `trl 1.20.0` + `peft` |
| Precision / Attn | `bf16` + FlashAttention-2 | `fp16` base (`fp32` LoRA) + `sdpa` |
| Parameters | Full 1.5B (100%) | LoRA `r=16, α=32` (1.18%) |
| LR / Steps | `1e-6`, `2,000` steps | `2e-5`, `100` steps (`pi1`), `60` (fmt) |
| Batch / Rollouts | `128`, `n=8` | `4 × 2 = 8` rollouts/step (`n=4`) |
| Max Tokens | `3072` | `1024` (train & eval) |

> **Speaker Notes:** Free T4 GPUs are Turing (compute capability 7.5) with 16 GB VRAM—no `bf16`, no FlashAttention-2, and no room for `verl` + `vllm`. Keeping frozen weights in `fp16` and trainable LoRA weights in `fp32` solved AMP gradient scaling crashes cleanly.

---

## Slide 6 — Engineering Challenges Solved
1. **`torchao 0.10.0` crash** inside `peft.get_peft_model()` → uninstalled `torchao` cleanly.
2. **`nn.DataParallel` rejection** in `GRPOTrainer` on 2× T4 → pinned `CUDA_VISIBLE_DEVICES=0`.
3. **Unbounded `sympy.simplify()` hang risk** → added 2-second `SIGALRM` timeout + length-sorted batching (`batch_size=32`, cut eval from 52 min → 37 min/model).
4. **Kaggle MCP live-log blind spot** → avoided duplicate pushes once confirmed running; used incremental per-model JSON checkpoints.

> **Speaker Notes:** Real ML engineering is mostly diagnosing environment mismatches quickly. Both training bugs failed in under 90 seconds, so fixing them cost almost no GPU quota—total spend for the entire project was only 6.27 of our 30 weekly GPU hours.

---

## Slide 7 — Training Dynamics: One-Shot `pi1` vs. Format-Only
![Training Curves](../plots/reward_and_entropy_curves.png)
- **`pi1` (verifiable math):** reward `0.00 → 1.00`, `59/100` steps had `std > 0`, **KL = `0.00709`** (3.7× larger!).
- **Format-Only:** already `0.875` at step 1, only `6/60` steps had `std > 0`, KL = `0.00192`.
- **Noisy label steering observed directly in logs:**
  - Format-Only outputs: **`12.7` / `12.70` / `12.700` (46/60 = 76.7%)**
  - One-Shot `pi1` outputs: **`12.8` (70/100 = 70%)**

> **Speaker Notes:** Look at how dramatic the difference in KL drift is. Verifiable math reward drives a real learning signal across 59 of 100 steps and pushes the model all the way to `12.8`—yet still generalizes remarkably well across unseen math benchmarks!

---

## Slide 8 — Headline Results Across All 4 Models
![Benchmark Comparison](../plots/benchmark_comparison.png)
- **Baseline:** `33.4%` MATH500 · `25.6%` AMC23 `avg@8` · `67.5%` `pass@8`
- **Format-Only (60 steps):** `33.8%` (`+0.4 pp`) · `24.1%` (`-1.6 pp`) · `62.5%` (`-5.0 pp`)
- **Our 1-Shot `pi1` (100 steps, T4 LoRA):** **`46.6%` (`+13.2 pp`)** · **`35.6%` (`+10.0 pp`)** · **`72.5%` (`+5.0 pp`)**
- **Authors' HF `pi1` (8× A100, at 1024 tok):** **`69.4%` (`+36.0 pp`)** · **`43.1%` (`+17.5 pp`)** · **`80.0%` (`+12.5 pp`)**

> **Speaker Notes:** Just 100 LoRA steps on one free T4 captured over a third of the authors' MATH500 gain and over half of their AMC23 avg@8 gain, with ~0.5% of their rollout budget—while Format-Only didn't move MATH500 at all and actually hurt AMC23.

---

## Slide 9 — Format Fixes vs. Genuine Reasoning Gains
![Error Breakdown](../plots/error_breakdown.png)
- **Truncation fixes ARE huge:** Baseline had `217/226` format failures hitting the 1024-token cap; `70/78` of our gains (`167/195` of authors') came from unboxed/truncated items.
- **Reasoning & verification gains ARE ALSO real:**
  - **MATH500 `acc | boxed`:** `60.9%` → `58.9%` (Format-Only) → **`64.4%` (Ours)** → **`78.5%` (Authors)**
  - **AMC23 `acc | boxed`:** `40.4%` → `39.1%` (Format-Only) → **`51.4%` (Ours)** → **`55.2%` (Authors)**
  - **`verify` keyword count:** `80` → `87` → `100` → **`248` (>3×!)**

> **Speaker Notes:** This chart directly answers the central research question. It's NOT an either/or story: RLVR both cures rambling/truncation AND genuinely improves reasoning accuracy even among problems that already had valid `\boxed{}` formatting. Format-Only failed on both counts—dropping conditional accuracy on both benchmarks.

---

## Slide 10 — Qualitative Before/After Audit
From [results/qualitative_examples.md](../results/qualitative_examples.md):
- **Pure truncation fix (`test/prealgebra/1784.json`):** Baseline rambled to `1024` tokens (unboxed, wrong); our `pi1` solved it cleanly in **`62` tokens**.
- **Genuine reasoning + reflection (`test/intermediate_algebra/337.json`):** Baseline boxed `10` (0 reflection keywords); both our `pi1` (`1` reflection) and authors' HF (`2` reflections) caught the error and recovered **`22`**.
- **Regression (`test/prealgebra/996.json`):** Level-1 problem where baseline got `9` correctly, while our `pi1` over-thought/truncated (`75`, hit 1024 cap).

> **Speaker Notes:** Auditing actual outputs keeps us honest. We see crystal-clear loop elimination, real self-verification turning wrong boxed answers into correct ones, and occasional regressions—12 for our run and 15 for the authors' checkpoint.

---

## Slide 11 — Explaining the Gap & Limitations
- **Why `69.4%` vs. `73.6%` (authors' HF)?** Simply our `1024`-token eval cap vs. `3072` (`13.8%` truncated).
- **Why `46.6%` vs. `69.4%` (ours vs. authors)?** `100` LoRA steps (1.18% params) vs. `2,000` full-parameter steps on 8× A100.
- **Limitations & risks:**
  - Single-example label noise (`12.8` vs. `12.6992`)
  - Entropy narrowing near step 100 (`0.105 → 0.062`)
  - Regressions (`12` MATH500 items), single seed, 2 of 6 benchmarks run

> **Speaker Notes:** Every gap is quantitatively explained. Also, notice how well-calibrated our `1024`-token comparison is: evaluating the authors' checkpoint under the exact same evaluator isolates training scale cleanly from eval-harness differences.

---

## Slide 12 — Key Takeaways & Next Steps
1. **One-Shot RLVR reproduces on free hardware:** `+13.2 pp` MATH500 & `+10.0 pp` AMC23 on one T4 (`6.27 hrs` total).
2. **Latent priors explain the magic:** Baseline AMC23 `pass@8` is already **`67.5%`** vs. **`25.6%` `avg@8`**.
3. **Both formatting & reasoning improve** — Format-Only alone gives `+0.4 pp` and hurts conditional accuracy.
4. **Next experiments:** Train longer (500+ steps) with corrected `pi1` label (`12.7`) or `pi13`, test `entropy_coef=0` ablation, and evaluate AIME24/25 + Minerva + OlympiadBench at 3072 tokens.

> **Speaker Notes:** Thank you! All code, Kaggle scripts, raw JSON logs, LoRA checkpoints, charts, and the full technical report are reproducible from the repository. Happy to take any questions!
