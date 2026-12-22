import base64
from pathlib import Path

ROOT = Path(".")
PLOTS_DIR = ROOT / "plots"
OUT_PATH = ROOT / "docs" / "presentation.html"


def img_data_uri(name: str) -> str:
    raw = (PLOTS_DIR / name).read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_html() -> str:
    c_train = img_data_uri("reward_and_entropy_curves.png")
    c_bench = img_data_uri("benchmark_comparison.png")
    c_err = img_data_uri("error_breakdown.png")

    slides = [
        (
            "One-Shot RLVR · NeurIPS 2025 Reproduction",
            "One Training Example Is Enough to Unlock Math Reasoning",
            """
            <p class="subtitle">Reproducing <em>&ldquo;Reinforcement Learning for Reasoning in Large Language Models with One Training Example&rdquo;</em> (Wang et al., <code>arXiv:2504.20571</code>)</p>
            <div class="stat-grid">
              <div class="stat-card accent">
                <div class="stat-val">+13.2 pp</div>
                <div class="stat-lbl">MATH500 gain on free T4 LoRA</div>
              </div>
              <div class="stat-card green">
                <div class="stat-val">+10.0 pp</div>
                <div class="stat-lbl">AMC23 avg@8 gain (100 steps)</div>
              </div>
              <div class="stat-card purple">
                <div class="stat-val">6.27 hrs</div>
                <div class="stat-lbl">Total GPU time across 4 jobs</div>
              </div>
            </div>
            <div class="meta-line">Base model: <code>Qwen/Qwen2.5-Math-1.5B</code> &nbsp;·&nbsp; Compute: Free Kaggle Tesla T4 (<code>fp16</code>, SDPA, TRL + PEFT LoRA) &nbsp;·&nbsp; Author: Atul Dubey</div>
            """,
            "Welcome everyone. Today I will walk through my end-to-end reproduction of One-Shot RLVR on free Kaggle T4 GPUs. Beyond running scripts, we ran a controlled format-only ablation, audited individual failures, evaluated the authors' 8x A100 checkpoint side by side, and uncovered a surprising dataset-label finding in pi1.",
        ),
        (
            "01 · Background",
            "What Did the NeurIPS 2025 Paper Claim?",
            """
            <ul class="big-list">
              <li>Traditional RLVR trains on <strong>tens of thousands</strong> of verifiable math problems.</li>
              <li>Wang et al. show <strong>just 1 carefully selected example (<code>pi1</code>)</strong> produces massive reasoning gains on <code>Qwen2.5-Math-1.5B</code>:</li>
            </ul>
            <div class="stat-grid two">
              <div class="stat-card accent">
                <div class="stat-val">36.0% &rarr; 73.6%</div>
                <div class="stat-lbl">MATH500 accuracy (+37.6 pp, 3072 tokens)</div>
              </div>
              <div class="stat-card green">
                <div class="stat-val">17.6% &rarr; 35.7%</div>
                <div class="stat-lbl">6-benchmark average (+18.1 pp)</div>
              </div>
            </div>
            <p class="callout"><strong>Core hypothesis:</strong> RLVR primarily <em>elicits latent reasoning ability</em> already learned during pretraining rather than teaching new math from scratch.</p>
            """,
            "This paper challenges the assumption that RLVR needs massive datasets. Using one wind-velocity problem, the authors jumped Qwen2.5-Math-1.5B from 36% to 73.6% on MATH500.",
        ),
        (
            "02 · Methodology",
            "How One-Shot RLVR Works: GRPO + Verifiable Rewards",
            """
            <div class="two-col">
              <div>
                <h3>GRPO vs. PPO</h3>
                <ul>
                  <li><strong>PPO</strong> requires a separate critic network <em>V<sub>&phi;</sub></em>, doubling VRAM.</li>
                  <li><strong>GRPO</strong> drops the critic and normalizes advantages within a group of <em>G</em> rollouts for the same prompt:</li>
                </ul>
                <div class="formula">A&#770;<sub>i</sub> = (r<sub>i</sub> &minus; mean(r)) / (std(r) + &epsilon;)</div>
                <h3>Verifiable Binary Reward</h3>
                <ul>
                  <li><code>1.0</code> if extracted last <code>\\boxed{}</code> matches ground truth (math normalization + numeric / SymPy).</li>
                  <li><code>0.0</code> otherwise &mdash; zero neural reward-model bias.</li>
                </ul>
              </div>
              <div>
                <h3>Three Optimization Forces</h3>
                <div class="pill-box">
                  <div class="pill blue"><strong>Policy Gradient:</strong> amplifies verifiable step-by-step chains &amp; clean stopping.</div>
                  <div class="pill amber"><strong>KL Penalty (&beta; = 0.001):</strong> anchors policy to pretrained base model, curbing forgetting.</div>
                  <div class="pill purple"><strong>Entropy Bonus (&alpha; = 0.001):</strong> sustains exploration even after <code>pi1</code> saturates at 100%.</div>
                </div>
                <p class="mini-note">Repo routing note: <code>main_ppo.py</code> overrides Qwen/Llama to <code>deepscaler.compute_score(use_think=False)</code>, skipping <code>&lt;think&gt;</code> tags.</p>
              </div>
            </div>
            """,
            "GRPO is far cheaper than PPO because it removes the value model. On a single prompt, group normalization creates positive advantage for correct paths and negative advantage for broken or looping paths, while KL and entropy prevent premature collapse.",
        ),
        (
            "03 · Data Selection & Discovery",
            "Selecting pi1 &mdash; and a Noisy Ground-Truth Label",
            """
            <div class="two-col">
              <div>
                <h3>Historical Variance Ranking</h3>
                <ul>
                  <li>Pool: <code>DSR-sub</code> (1,209 problems from DeepScaleR-Preview).</li>
                  <li>Ranked by <strong>std dev of historical rollout accuracy</strong> in <code>acc_step_500.json</code>.</li>
                  <li><code>pi1</code> (<code>dsr_index=124</code>): <strong>std = 0.4068</strong>, mean = 0.4410 (53 logged steps).</li>
                  <li><code>pi13</code> (<code>dsr_index=682</code>): std = 0.2726, mean = 0.5486, gt = <code>4/3</code>.</li>
                </ul>
              </div>
              <div class="problem-box">
                <div class="tag">Official pi1 Problem</div>
                <p>&ldquo;Wind pressure <em>P</em> varies jointly as sail area <em>A</em> and velocity cubed <em>V<sup>3</sup></em>. At <em>V = 8</em> mph, <em>A = 2</em> ft<sup>2</sup>, <em>P = 4</em> lb. Find <em>V</em> when <em>A = 4</em> ft<sup>2</sup>, <em>P = 32</em> lb.&rdquo;</p>
                <div class="compare-mini">
                  <div><span class="label">Exact Math:</span> 8 &middot; 4<sup>1/3</sup> &approx; <strong>12.6992</strong></div>
                  <div><span class="label">DSR-sub Label:</span> <strong class="warn">12.8</strong> (~0.8% off!)</div>
                </div>
              </div>
            </div>
            <p class="callout warn-box"><strong>Built-in scientific test:</strong> Would GRPO steer our model <em>away</em> from the true answer (<code>12.7</code>) toward <code>12.8</code>? Yes &mdash; and it still generalized across MATH500 &amp; AMC23!</p>
            """,
            "While inspecting pi1_r128.parquet in Phase 1, we noticed the official ground truth is 12.8 rather than 12.6992. That turned into a fascinating natural experiment during training.",
        ),
        (
            "04 · Hardware Adaptation",
            "Adapting 8&times; A100 verl to Free Kaggle Tesla T4",
            """
            <table class="data-table">
              <thead><tr><th>Setting</th><th>Official Repo (8&times; A100)</th><th>Our Kaggle T4 Adaptation</th><th>Reason</th></tr></thead>
              <tbody>
                <tr><td>Framework</td><td><code>verl</code> + <code>ray</code> + <code>vllm==0.6.3</code></td><td><code>trl==1.20.0</code> + <code>peft</code></td><td>Fits 16 GB VRAM</td></tr>
                <tr><td>Precision / Attn</td><td><code>bf16</code> + FlashAttention-2</td><td><code>fp16</code> base (<code>fp32</code> LoRA) + <code>sdpa</code></td><td>Turing CC 7.5 lacks bf16/FA2</td></tr>
                <tr><td>Trainable Params</td><td>Full 1.5B (100%)</td><td>LoRA <code>r=16, &alpha;=32</code> (18.46M, 1.18%)</td><td>No OOM on 16 GB T4</td></tr>
                <tr><td>LR / Steps</td><td><code>1e-6</code>, 2,000 steps</td><td><code>2e-5</code>, 100 steps (<code>pi1</code>) / 60 (fmt)</td><td>LoRA LR scaling &amp; budget</td></tr>
                <tr><td>Batch / Rollouts</td><td><code>128</code>, <code>n=8</code></td><td><code>4 &times; 2 = 8</code> rollouts/step (<code>n=4</code>)</td><td>T4 memory bound</td></tr>
                <tr><td>Max Tokens</td><td><code>3072</code></td><td><code>1024</code> (train &amp; eval)</td><td>Runtime &amp; memory bound</td></tr>
                <tr><td>KL / Entropy / Temp</td><td><code>0.001 / 0.001 / 0.6</code></td><td><code>0.001 / 0.001 / 0.6</code></td><td>Exact paper match</td></tr>
              </tbody>
            </table>
            """,
            "Keeping frozen base weights in fp16 (3.1 GB) and casting only the 18.46M trainable LoRA parameters to fp32 (74 MB) completely prevented AMP gradient unscaling crashes on Turing T4.",
        ),
        (
            "05 · Engineering",
            "Technical Challenges Resolved",
            """
            <div class="card-grid-2">
              <div class="info-card">
                <div class="card-num">1</div>
                <h4><code>torchao 0.10.0</code> Crash</h4>
                <p>Kaggle Python 3.13 ships an old <code>torchao</code> that breaks <code>peft.get_peft_model()</code>. Fixed in &lt;1 s by uninstalling <code>torchao</code> before importing <code>peft</code>.</p>
              </div>
              <div class="info-card">
                <div class="card-num">2</div>
                <h4><code>nn.DataParallel</code> Rejection</h4>
                <p><code>trl.GRPOTrainer</code> refuses 2 visible T4s under DataParallel. Fixed with <code>CUDA_VISIBLE_DEVICES=0</code> before importing <code>torch</code>.</p>
              </div>
              <div class="info-card">
                <div class="card-num">3</div>
                <h4>Symbolic Grading Hang Risk</h4>
                <p>Added a 2-second <code>SIGALRM</code> timeout on <code>latex2sympy2</code> / <code>sympy.simplify</code> and length-sorted batching (<code>batch_size=32</code>): eval dropped <strong>52 &rarr; 37 min/model</strong>.</p>
              </div>
              <div class="info-card">
                <div class="card-num">4</div>
                <h4>TRL Drift &amp; MCP Blind Spots</h4>
                <p>Filtered unsupported <code>GRPOConfig</code> keys via <code>inspect.signature</code> (only <code>max_prompt_length</code> dropped) and saved incremental per-model JSON checkpoints.</p>
              </div>
            </div>
            """,
            "Both training bugs failed in under 90 seconds, so fixing them cost almost no quota. Total GPU usage for the entire 4-job reproduction stayed at just 6.27 of our 30 free weekly hours.",
        ),
        (
            "06 · Training Dynamics",
            "One-Shot pi1 vs. Format-Only Ablation",
            f"""
            <img class="slide-img" src="{c_train}" alt="Training reward, KL, entropy, and completion length curves" />
            <div class="mini-stats">
              <div><strong>One-Shot <code>pi1</code>:</strong> r <code>0.00&rarr;1.00</code> &middot; <strong>59/100</strong> steps with <code>std&gt;0</code> &middot; KL <strong><code>0.00709</code></strong> &middot; top output: <strong><code>12.8</code> (70/100)</strong></div>
              <div><strong>Format-Only:</strong> r <code>0.875&rarr;1.00</code> &middot; <strong>6/60</strong> steps with <code>std&gt;0</code> &middot; KL <code>0.00192</code> &middot; top output: <strong><code>12.7 / 12.70 / 12.700</code> (46/60 = 76.7%)</strong></div>
            </div>
            """,
            "Look at KL drift: verifiable math reward drove a 3.7x larger policy shift than format-only, pushing the model from its natural 12.7 answer to the official DSR-sub label 12.8 — yet still lifting MATH500 and AMC23 sharply.",
        ),
        (
            "07 · Benchmark Results",
            "Apples-to-Apples Evaluation Across All 4 Models",
            f"""
            <img class="slide-img" src="{c_bench}" alt="Overall benchmark comparison and MATH500 by difficulty level" />
            <div class="mini-stats">
              <div><strong>Baseline:</strong> 33.4% MATH500 &middot; 25.6% AMC23 avg@8 &middot; 67.5% pass@8</div>
              <div><strong>Format-Only:</strong> 33.8% (+0.4) &middot; 24.1% (&minus;1.6) &middot; 62.5% (&minus;5.0)</div>
              <div><strong>Our 1-Shot <code>pi1</code>:</strong> <strong>46.6% (+13.2)</strong> &middot; <strong>35.6% (+10.0)</strong> &middot; <strong>72.5% (+5.0)</strong></div>
              <div><strong>Authors HF (8&times;A100):</strong> <strong>69.4% (+36.0)</strong> &middot; <strong>43.1% (+17.5)</strong> &middot; <strong>80.0% (+12.5)</strong></div>
            </div>
            """,
            "Just 100 LoRA steps on one free T4 captured 37% of the authors' MATH500 gain and 57% of their AMC23 avg@8 gain with ~0.5% of their rollout budget. Format-Only barely moved MATH500 and hurt AMC23.",
        ),
        (
            "08 · Core Question",
            "Formatting Fixes vs. Genuine Reasoning Gains",
            f"""
            <img class="slide-img" src="{c_err}" alt="MATH500 outcome breakdown and conditional accuracy with verify count" />
            <div class="mini-stats">
              <div><strong>Both effects are real:</strong> <code>70/78</code> of our gained MATH500 items (<code>167/195</code> authors&rsquo;) came from unboxed/truncated base outputs.</div>
              <div><strong>But reasoning improves too:</strong> <code>acc | boxed</code> jumps <code>60.9% &rarr; 58.9%</code> (fmt) &rarr; <strong><code>64.4%</code> (ours) &rarr; <code>78.5%</code> (authors)</strong>; AMC23 <code>40.4% &rarr; 39.1% &rarr; 51.4% &rarr; 55.2%</code>; <code>verify</code> triples <strong><code>80 &rarr; 248</code></strong>.</div>
            </div>
            """,
            "This chart answers the central assignment question. It is not either/or: RLVR eliminates truncation loops AND genuinely boosts conditional accuracy and self-verification even among already-boxed answers. Format-Only drops conditional accuracy on both benchmarks.",
        ),
        (
            "09 · Qualitative Audit",
            "Side-by-Side Before &amp; After Examples (MATH500)",
            """
            <div class="card-grid-3">
              <div class="audit-card blue-top">
                <div class="tag">Pure Truncation Fix</div>
                <h4><code>prealgebra/1784</code> (L2)</h4>
                <p><strong>Baseline:</strong> rambled to <code>1024</code> tokens, unboxed, wrong.</p>
                <p><strong>Format-Only:</strong> still wrong.</p>
                <p><strong>Our 1-Shot <code>pi1</code>:</strong> solved cleanly in <strong>62 tokens</strong> (correct!).</p>
              </div>
              <div class="audit-card green-top">
                <div class="tag">Reasoning + Reflection</div>
                <h4><code>intermediate_algebra/337</code> (L1)</h4>
                <p><strong>Baseline:</strong> boxed <code>10</code> (0 reflection words, wrong).</p>
                <p><strong>Our <code>pi1</code>:</strong> verified &amp; boxed <strong><code>22</code></strong> (1 reflection, right!).</p>
                <p><strong>Authors HF:</strong> boxed <strong><code>22</code></strong> (2 reflections, right!).</p>
              </div>
              <div class="audit-card red-top">
                <div class="tag">Regression Artifact</div>
                <h4><code>prealgebra/996</code> (L1)</h4>
                <p><strong>Baseline:</strong> solved cleanly (<code>9</code>, correct).</p>
                <p><strong>Our <code>pi1</code>:</strong> over-thought &amp; hit <code>1024</code> cap (<code>75</code>, wrong).</p>
                <p class="mini-note">Total regressions: <strong>12</strong> (ours) vs. <strong>15</strong> (authors).</p>
              </div>
            </div>
            <p class="callout">Verbatim excerpts for 7 categorized cases are documented in <code>results/qualitative_examples.md</code>.</p>
            """,
            "Auditing actual outputs keeps us honest. We observe crisp truncation elimination, genuine self-verification reversals, and a small number of regressions on both our run and the authors' checkpoint.",
        ),
        (
            "10 · Gap & Limitations",
            "Explaining the Gap &amp; Reproducibility Limits",
            """
            <div class="two-col">
              <div>
                <h3>Why Our Numbers Differ</h3>
                <ul>
                  <li><strong>73.6% &rarr; 69.4% (authors&rsquo; HF):</strong> Our <code>1024</code>-token eval cap vs. paper&rsquo;s <code>3072</code> (<code>13.8%</code> truncated).</li>
                  <li><strong>69.4% &rarr; 46.6% (ours vs. authors):</strong> <code>100</code> LoRA steps (1.18% params, 800 rollouts) vs. <code>2,000</code> full-param steps on 8&times; A100.</li>
                  <li><strong>36.0% &rarr; 33.4% (baseline):</strong> Same <code>1024</code>-token cap (<code>44.6%</code> truncated).</li>
                </ul>
              </div>
              <div>
                <h3>Limitations &amp; Overfitting Risks</h3>
                <ul>
                  <li><strong>Noisy single-example label:</strong> <code>12.8</code> vs. exact <code>12.6992</code> steers arithmetic under longer runs.</li>
                  <li><strong>Entropy narrowing:</strong> <code>0.105 &rarr; 0.062</code> by step 100 once <code>pi1</code> saturates.</li>
                  <li><strong>Scope:</strong> Single seed, <code>pi1</code> only (no <code>pi13</code>/random or <code>entropy_coef=0</code> run), 2 of 6 benchmarks evaluated.</li>
                </ul>
              </div>
            </div>
            """,
            "Every single gap between our reproduction and the published table is quantitatively accounted for—evaluating the authors' checkpoint under our exact harness cleanly isolates training scale from eval differences.",
        ),
        (
            "11 · Summary",
            "Key Takeaways &amp; Recommended Next Steps",
            """
            <ul class="big-list check-list">
              <li><strong>Reproducible on free hardware:</strong> 1-Shot RLVR yields <strong>+13.2 pp MATH500</strong> and <strong>+10.0 pp AMC23</strong> on a single T4 (6.27 hrs total).</li>
              <li><strong>Latent priors explain the gain:</strong> Baseline AMC23 <code>pass@8 = 67.5%</code> vs. <code>avg@8 = 25.6%</code> &mdash; knowledge is already inside.</li>
              <li><strong>Not just formatting:</strong> Format-Only gives <code>+0.4 pp</code> and lowers <code>acc | boxed</code>; verifiable math reward drives 3.7&times; KL drift and lifts reasoning.</li>
              <li><strong>Next experiments:</strong> Run 500+ steps with corrected <code>pi1</code> label (<code>12.7</code>) &amp; <code>pi13</code>, add an <code>entropy_coef=0</code> ablation, and evaluate AIME24/25, Minerva &amp; OlympiadBench at 3072 tokens.</li>
            </ul>
            <p class="footer-thanks">Thank you &mdash; all code, Kaggle scripts, logs, LoRA checkpoints, report &amp; audit are reproducible in this repository.</p>
            """,
            "Thank you for your time! I am happy to walk through any code, curves, failure cases, or follow-up experiments.",
        ),
    ]

    slide_html_parts = []
    for idx, (kicker, title, body, notes) in enumerate(slides):
        active = " active" if idx == 0 else ""
        slide_html_parts.append(
            f"""
            <section class="slide{active}" data-index="{idx}">
              <div class="kicker">{kicker}</div>
              <h1>{title}</h1>
              <div class="slide-body">{body}</div>
              <aside class="notes"><strong>Speaker Notes:</strong> {notes}</aside>
            </section>
            """
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>One-Shot RLVR Reproduction — Presentation</title>
  <style>
    :root {{
      --bg: #0f172a;
      --card: #ffffff;
      --ink: #0f172a;
      --muted: #475569;
      --accent: #2563eb;
      --green: #059669;
      --amber: #d97706;
      --purple: #7c3aed;
      --red: #dc2626;
      --line: #e2e8f0;
    }}
    * {{ box-sizing: border-box; }}
    html, body {{
      margin: 0;
      padding: 0;
      width: 100%;
      height: 100%;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "DejaVu Sans", sans-serif;
      background: var(--bg);
      color: var(--ink);
      overflow: hidden;
    }}
    .deck {{
      width: 100vw;
      height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 28px 36px 56px;
    }}
    .slide {{
      display: none;
      width: min(1180px, 100%);
      height: min(690px, 100%);
      background: var(--card);
      border-radius: 18px;
      padding: 36px 48px 30px;
      box-shadow: 0 24px 64px rgba(0, 0, 0, 0.35);
      flex-direction: column;
      position: relative;
      overflow-y: auto;
    }}
    .slide.active {{ display: flex; }}
    .kicker {{
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.12em;
      text-transform: uppercase;
      color: var(--accent);
      margin-bottom: 6px;
    }}
    h1 {{
      margin: 0 0 18px;
      font-size: 31px;
      line-height: 1.18;
      color: var(--ink);
      border-bottom: 2px solid var(--line);
      padding-bottom: 12px;
    }}
    h3 {{ margin: 10px 0 8px; font-size: 17px; color: var(--ink); }}
    h4 {{ margin: 4px 0 8px; font-size: 16px; }}
    .slide-body {{
      flex: 1;
      display: flex;
      flex-direction: column;
      justify-content: center;
      gap: 14px;
      font-size: 16px;
      line-height: 1.5;
    }}
    .subtitle {{ font-size: 19px; color: var(--muted); margin: 0 0 12px; }}
    .meta-line {{ margin-top: 14px; font-size: 14px; color: var(--muted); }}
    .stat-grid {{
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 18px;
      margin: 10px 0;
    }}
    .stat-grid.two {{ grid-template-columns: repeat(2, 1fr); }}
    .stat-card {{
      background: #f8fafc;
      border-radius: 12px;
      padding: 22px 20px;
      border-left: 5px solid var(--accent);
    }}
    .stat-card.green {{ border-left-color: var(--green); }}
    .stat-card.purple {{ border-left-color: var(--purple); }}
    .stat-val {{ font-size: 32px; font-weight: 800; color: var(--ink); }}
    .stat-lbl {{ font-size: 14px; color: var(--muted); margin-top: 6px; }}
    .big-list {{ font-size: 18px; line-height: 1.65; margin: 4px 0; padding-left: 24px; }}
    .big-list li {{ margin-bottom: 10px; }}
    .two-col {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 28px;
      align-items: start;
    }}
    .formula {{
      background: #eff6ff;
      color: #1e3a8a;
      border: 1px solid #bfdbfe;
      border-radius: 10px;
      padding: 12px 16px;
      font-family: "DejaVu Serif", Georgia, serif;
      font-size: 19px;
      text-align: center;
      margin: 10px 0 14px;
    }}
    .pill-box {{ display: flex; flex-direction: column; gap: 10px; margin-top: 8px; }}
    .pill {{
      padding: 11px 14px;
      border-radius: 10px;
      font-size: 14.5px;
      background: #f8fafc;
      border-left: 4px solid var(--accent);
    }}
    .pill.amber {{ border-left-color: var(--amber); }}
    .pill.purple {{ border-left-color: var(--purple); }}
    .callout {{
      background: #f1f5f9;
      border-left: 4px solid var(--accent);
      border-radius: 8px;
      padding: 12px 16px;
      margin: 6px 0 0;
      font-size: 15px;
    }}
    .callout.warn-box {{ background: #fffbeb; border-left-color: var(--amber); }}
    .problem-box {{
      background: #f8fafc;
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 18px;
    }}
    .tag {{
      display: inline-block;
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      background: #e2e8f0;
      color: #1e293b;
      padding: 3px 8px;
      border-radius: 999px;
      margin-bottom: 8px;
    }}
    .compare-mini {{
      display: flex;
      justify-content: space-between;
      gap: 10px;
      padding-top: 10px;
      border-top: 1px solid var(--line);
      font-size: 15px;
    }}
    .compare-mini .label {{ color: var(--muted); }}
    .warn {{ color: var(--red); }}
    .data-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 14.5px;
    }}
    .data-table th, .data-table td {{
      text-align: left;
      padding: 10px 12px;
      border-bottom: 1px solid var(--line);
    }}
    .data-table th {{ background: #f1f5f9; font-weight: 700; }}
    .card-grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
    .card-grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }}
    .info-card, .audit-card {{
      background: #f8fafc;
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 16px 18px;
      font-size: 14.5px;
    }}
    .card-num {{
      display: inline-flex;
      width: 26px;
      height: 26px;
      border-radius: 50%;
      background: var(--accent);
      color: white;
      align-items: center;
      justify-content: center;
      font-weight: 700;
      font-size: 13px;
      margin-bottom: 6px;
    }}
    .audit-card.blue-top {{ border-top: 4px solid var(--accent); }}
    .audit-card.green-top {{ border-top: 4px solid var(--green); }}
    .audit-card.red-top {{ border-top: 4px solid var(--red); }}
    .slide-img {{
      width: 100%;
      max-height: 410px;
      object-fit: contain;
      border-radius: 8px;
      border: 1px solid var(--line);
      background: white;
    }}
    .mini-stats {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 6px 18px;
      font-size: 13.5px;
      background: #f8fafc;
      padding: 10px 14px;
      border-radius: 8px;
      color: #1e293b;
    }}
    .mini-note {{ font-size: 13px; color: var(--muted); margin-top: 8px; }}
    .footer-thanks {{
      margin-top: 12px;
      font-size: 16px;
      font-weight: 600;
      color: var(--accent);
    }}
    code {{
      background: #f1f5f9;
      padding: 1px 5px;
      border-radius: 4px;
      font-size: 0.9em;
    }}
    .notes {{
      display: none;
      margin-top: 12px;
      padding: 10px 14px;
      background: #fefce8;
      border-left: 4px solid #ca8a04;
      border-radius: 6px;
      font-size: 13.5px;
      color: #422006;
    }}
    body.show-notes .notes {{ display: block; }}
    .controls {{
      position: fixed;
      bottom: 0;
      left: 0;
      right: 0;
      height: 46px;
      background: rgba(15, 23, 42, 0.95);
      color: #e2e8f0;
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0 24px;
      font-size: 13px;
      border-top: 1px solid rgba(255, 255, 255, 0.1);
    }}
    .controls button {{
      background: #1e293b;
      color: #f8fafc;
      border: 1px solid #334155;
      border-radius: 6px;
      padding: 5px 12px;
      cursor: pointer;
      font-size: 13px;
      margin-left: 6px;
    }}
    .controls button:hover {{ background: #334155; }}
    .progress {{
      position: fixed;
      bottom: 46px;
      left: 0;
      height: 3px;
      background: var(--accent);
      transition: width 0.2s ease;
    }}
    @media print {{
      body {{ overflow: visible; background: white; }}
      .deck {{ display: block; height: auto; padding: 0; }}
      .slide {{ display: flex !important; width: 100%; height: auto; box-shadow: none; border-radius: 0; page-break-after: always; }}
      .controls, .progress {{ display: none; }}
    }}
  </style>
</head>
<body>
  <main class="deck">
    {"".join(slide_html_parts)}
  </main>
  <div class="progress" id="progress"></div>
  <footer class="controls">
    <span id="counter">Slide 1 / {len(slides)}</span>
    <div>
      <span>Keys: &larr; / &rarr; Navigate &middot; N Speaker Notes</span>
      <button type="button" onclick="toggleNotes()">Notes (N)</button>
      <button type="button" onclick="step(-1)">&larr; Prev</button>
      <button type="button" onclick="step(1)">Next &rarr;</button>
    </div>
  </footer>
  <script>
    const slides = Array.from(document.querySelectorAll(".slide"));
    let idx = 0;
    function render() {{
      slides.forEach((s, i) => s.classList.toggle("active", i === idx));
      document.getElementById("counter").textContent = `Slide ${{idx + 1}} / ${{slides.length}}`;
      document.getElementById("progress").style.width = `${{((idx + 1) / slides.length) * 100}}%`;
    }}
    function step(delta) {{
      idx = Math.max(0, Math.min(slides.length - 1, idx + delta));
      render();
    }}
    function toggleNotes() {{
      document.body.classList.toggle("show-notes");
    }}
    document.addEventListener("keydown", (e) => {{
      if (e.key === "ArrowRight" || e.key === " " || e.key === "PageDown") step(1);
      else if (e.key === "ArrowLeft" || e.key === "PageUp") step(-1);
      else if (e.key === "Home") {{ idx = 0; render(); }}
      else if (e.key === "End") {{ idx = slides.length - 1; render(); }}
      else if (e.key === "n" || e.key === "N") toggleNotes();
    }});
    render();
  </script>
</body>
</html>
"""


def main() -> None:
    OUT_PATH.write_text(build_html(), encoding="utf-8")
    print(f"Built {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
