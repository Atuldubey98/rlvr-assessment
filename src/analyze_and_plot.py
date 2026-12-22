import csv
import json
from pathlib import Path
from typing import Dict, List

ROOT = Path(".")
PLOTS_DIR = ROOT / "plots"
RESULTS_DIR = ROOT / "results"
QUAL_PATH = RESULTS_DIR / "qualitative_examples.md"

PALETTE = {
    "baseline": "#64748b",
    "format_only": "#f59e0b",
    "oneshot_pi1": "#2563eb",
    "author_hf_pi1": "#059669",
    "paper": "#7c3aed",
    "correct": "#10b981",
    "reasoning_fail": "#f59e0b",
    "format_fail": "#ef4444",
}


def load_csv_series(path: Path) -> Dict[str, List[float]]:
    out: Dict[str, List[float]] = {
        "step": [],
        "reward": [],
        "reward_std": [],
        "kl": [],
        "entropy": [],
        "completion_length": [],
    }
    with open(path, "r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if not row.get("step") or row.get("reward", "") == "":
                continue
            out["step"].append(float(row["step"]))
            out["reward"].append(float(row["reward"]))
            out["reward_std"].append(float(row["reward_std"]) if row.get("reward_std") else 0.0)
            out["kl"].append(float(row["kl"]) if row.get("kl") else 0.0)
            out["entropy"].append(float(row["entropy"]) if row.get("entropy") else 0.0)
            out["completion_length"].append(float(row["completion_length"]) if row.get("completion_length") else 0.0)
    return out


def smooth(values: List[float], window: int = 5) -> List[float]:
    if len(values) < window:
        return values
    smoothed = []
    for idx in range(len(values)):
        lo = max(0, idx - window + 1)
        seg = values[lo : idx + 1]
        smoothed.append(sum(seg) / len(seg))
    return smoothed


def make_training_curves() -> None:
    import matplotlib.pyplot as plt

    pi1 = load_csv_series(RESULTS_DIR / "training" / "train_metrics.csv")
    fmt = load_csv_series(RESULTS_DIR / "training" / "format_only_metrics.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=180)
    fig.patch.set_facecolor("white")

    panels = [
        (axes[0, 0], "reward", "Mean Reward (0-1)", "Reward Trajectory (5-step MA)", True),
        (axes[0, 1], "kl", "KL Divergence", "KL Penalty Drift vs. Reference", False),
        (axes[1, 0], "entropy", "Mean Token Entropy", "Policy Entropy (Exploration)", False),
        (axes[1, 1], "completion_length", "Tokens", "Mean Completion Length", False),
    ]

    for ax, key, ylabel, title, show_raw in panels:
        if show_raw:
            ax.plot(pi1["step"], pi1[key], color=PALETTE["oneshot_pi1"], alpha=0.22, linewidth=1.0)
            ax.plot(fmt["step"], fmt[key], color=PALETTE["format_only"], alpha=0.22, linewidth=1.0)
        ax.plot(pi1["step"], smooth(pi1[key], 5), color=PALETTE["oneshot_pi1"], linewidth=2.2, label="1-Shot RLVR (pi1, 100 steps)")
        ax.plot(fmt["step"], smooth(fmt[key], 5), color=PALETTE["format_only"], linewidth=2.2, linestyle="--", label="Format-Only (60 steps)")
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=8)
        ax.set_xlabel("Training Step", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, fontsize=8.5)

    axes[0, 0].set_ylim(-0.05, 1.08)
    fig.suptitle("One-Shot RLVR (pi1) vs. Format-Only Ablation — Kaggle T4 Training Dynamics", fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(PLOTS_DIR / "reward_and_entropy_curves.png", dpi=180)
    plt.close(fig)


def make_benchmark_comparison(base_sum: Dict, comp_sum: Dict, base_eval: Dict, comp_eval: Dict) -> None:
    import matplotlib.pyplot as plt

    models_order = [
        ("Base\nQwen-1.5B", base_sum["math500"]["accuracy"], base_sum["amc23"]["avg_at_k"], base_sum["amc23"]["pass_at_k"], PALETTE["baseline"]),
        ("Format-Only\n(T4 LoRA)", comp_sum["models"]["format_only"]["math500"]["accuracy"], comp_sum["models"]["format_only"]["amc23"]["avg_at_k"], comp_sum["models"]["format_only"]["amc23"]["pass_at_k"], PALETTE["format_only"]),
        ("Our 1-Shot\npi1 (T4 LoRA)", comp_sum["models"]["oneshot_pi1"]["math500"]["accuracy"], comp_sum["models"]["oneshot_pi1"]["amc23"]["avg_at_k"], comp_sum["models"]["oneshot_pi1"]["amc23"]["pass_at_k"], PALETTE["oneshot_pi1"]),
        ("Authors HF\npi1 (8x A100)", comp_sum["models"]["author_hf_pi1"]["math500"]["accuracy"], comp_sum["models"]["author_hf_pi1"]["amc23"]["avg_at_k"], comp_sum["models"]["author_hf_pi1"]["amc23"]["pass_at_k"], PALETTE["author_hf_pi1"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6), dpi=180)
    fig.patch.set_facecolor("white")

    labels = [m[0] for m in models_order]
    x = list(range(len(labels)))
    width = 0.25

    m500 = [m[1] for m in models_order]
    amc_avg = [m[2] for m in models_order]
    amc_pass = [m[3] for m in models_order]

    b1 = ax1.bar([i - width for i in x], m500, width, label="MATH500 (temp=0)", color="#2563eb")
    b2 = ax1.bar(x, amc_avg, width, label="AMC23 avg@8 (temp=0.6)", color="#059669")
    b3 = ax1.bar([i + width for i in x], amc_pass, width, label="AMC23 pass@8 (temp=0.6)", color="#f59e0b")

    ax1.axhline(36.0, color="#64748b", linestyle=":", linewidth=1.3, label="Paper Base MATH500 (36.0%)")
    ax1.axhline(73.6, color="#7c3aed", linestyle="--", linewidth=1.3, label="Paper pi1 MATH500 (73.6%, 3072 tok)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.1, f"{h:.1f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.2)
    ax1.set_ylabel("Accuracy (%)", fontsize=10.5)
    ax1.set_ylim(0, 96)
    ax1.set_title("Overall Benchmark Comparison (1024 max tokens)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle=":", alpha=0.55)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=7.8, loc="upper left")

    levels = [1, 2, 3, 4, 5]
    series = [
        ("Base", base_eval["math500"], PALETTE["baseline"], "o-"),
        ("Format-Only", comp_eval["models"]["format_only"]["math500"], PALETTE["format_only"], "s--"),
        ("Our 1-Shot pi1", comp_eval["models"]["oneshot_pi1"]["math500"], PALETTE["oneshot_pi1"], "^-"),
        ("Authors HF pi1", comp_eval["models"]["author_hf_pi1"]["math500"], PALETTE["author_hf_pi1"], "D-"),
    ]
    for name, rows, color, style in series:
        vals = []
        for lv in levels:
            sub = [r for r in rows if r.get("level") == lv]
            vals.append(sum(r["is_correct"] for r in sub) / len(sub) * 100.0)
        ax2.plot(levels, vals, style, color=color, linewidth=2.2, markersize=6.5, label=name)
        for lv, v in zip(levels, vals):
            if name in ("Base", "Our 1-Shot pi1", "Authors HF pi1"):
                offset = 2.2 if name != "Base" else -3.8
                ax2.text(lv, v + offset, f"{v:.0f}%", ha="center", fontsize=7.2, color=color, fontweight="bold")

    ax2.set_xticks(levels)
    ax2.set_xticklabels([f"Level {lv}" for lv in levels], fontsize=9.5)
    ax2.set_ylabel("MATH500 Accuracy (%)", fontsize=10.5)
    ax2.set_ylim(10, 102)
    ax2.set_title("MATH500 Accuracy by Difficulty Level", fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, fontsize=8.8, loc="upper right")

    fig.suptitle("One-Shot RLVR Reproduction vs. Ablation & Published Reference", fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOTS_DIR / "benchmark_comparison.png", dpi=180)
    plt.close(fig)


def make_error_breakdown(base_sum: Dict, comp_sum: Dict) -> None:
    import matplotlib.pyplot as plt

    entries = [
        ("Base\nQwen-1.5B", base_sum["math500"], base_sum["amc23"]),
        ("Format-Only\n(T4 LoRA)", comp_sum["models"]["format_only"]["math500"], comp_sum["models"]["format_only"]["amc23"]),
        ("Our 1-Shot\npi1 (T4 LoRA)", comp_sum["models"]["oneshot_pi1"]["math500"], comp_sum["models"]["oneshot_pi1"]["amc23"]),
        ("Authors HF\npi1 (8x A100)", comp_sum["models"]["author_hf_pi1"]["math500"], comp_sum["models"]["author_hf_pi1"]["amc23"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.5), dpi=180)
    fig.patch.set_facecolor("white")

    labels = [e[0] for e in entries]
    x = list(range(len(labels)))
    correct = [e[1]["correct_count"] / 5.0 for e in entries]
    reas_fail = [e[1]["reasoning_fail_count"] / 5.0 for e in entries]
    fmt_fail = [e[1]["format_fail_count"] / 5.0 for e in entries]

    ax1.bar(x, correct, color=PALETTE["correct"], label="Correct (\\boxed{})")
    ax1.bar(x, reas_fail, bottom=correct, color=PALETTE["reasoning_fail"], label="Reasoning Fail (Boxed, Wrong)")
    bottom2 = [c + r for c, r in zip(correct, reas_fail)]
    ax1.bar(x, fmt_fail, bottom=bottom2, color=PALETTE["format_fail"], label="Format / Truncation Fail (No Box)")

    for i in x:
        ax1.text(i, correct[i] / 2, f"{correct[i]:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        ax1.text(i, correct[i] + reas_fail[i] / 2, f"{reas_fail[i]:.1f}%", ha="center", va="center", color="black", fontsize=8, fontweight="bold")
        ax1.text(i, bottom2[i] + fmt_fail[i] / 2, f"{fmt_fail[i]:.1f}%", ha="center", va="center", color="white", fontsize=8.2, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.2)
    ax1.set_ylabel("Share of MATH500 Problems (%)", fontsize=10.5)
    ax1.set_ylim(0, 105)
    ax1.set_title("MATH500 Outcome Breakdown (500 problems)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=8.2, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)

    m_cond = [e[1]["correct_count"] / (500 - e[1]["format_fail_count"]) * 100.0 for e in entries]
    a_cond = [
        (e[2]["avg_at_k"] / 100.0 * e[2]["total_generations"]) / (e[2]["total_generations"] - e[2]["format_fail_count"]) * 100.0
        for e in entries
    ]
    verify_counts = [e[1]["reflection_keyword_totals"]["verify"] for e in entries]

    w = 0.34
    b1 = ax2.bar([i - w / 2 for i in x], m_cond, w, color="#2563eb", label="MATH500 acc | boxed (%)")
    b2 = ax2.bar([i + w / 2 for i in x], a_cond, w, color="#059669", label="AMC23 acc | boxed (%)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.1, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax2.set_ylabel("Accuracy Among Boxed Responses (%)", fontsize=10.5)
    ax2.set_ylim(0, 96)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.2)
    ax2.grid(axis="y", linestyle=":", alpha=0.55)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    ax2_r = ax2.twinx()
    ax2_r.plot(x, verify_counts, "o-", color="#7c3aed", linewidth=2.3, markersize=7, label="MATH500 'verify' count")
    offsets = [-24, -24, -24, 18]
    for i, (vc, off) in enumerate(zip(verify_counts, offsets)):
        ax2_r.text(
            i,
            vc + off,
            str(vc),
            ha="center",
            va="center",
            color="#7c3aed",
            fontsize=8.2,
            fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.4, alpha=0.9),
        )
    ax2_r.set_ylabel("'verify' Keyword Count (MATH500)", fontsize=10, color="#7c3aed")
    ax2_r.set_ylim(0, 355)
    ax2_r.spines["top"].set_visible(False)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8.0, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    ax2.set_title("Reasoning Accuracy (| boxed) & Self-Verification", fontsize=11.5, fontweight="bold", pad=10)

    fig.suptitle("Separating Formatting Fixes from Genuine Reasoning Gains", fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    fig.savefig(PLOTS_DIR / "error_breakdown.png", dpi=180)
    plt.close(fig)


def _excerpt(text: str, head: int = 320, tail: int = 260) -> str:
    cleaned = text.strip().replace("\r\n", "\n")
    if len(cleaned) <= head + tail + 20:
        return cleaned
    return f"{cleaned[:head]}\n\n[... truncated ...]\n\n{cleaned[-tail:]}"


def _format_case(title: str, qid: str, br: Dict, fr: Dict, orow: Dict, ar: Dict) -> str:
    lines = [
        f"### {title} (`{qid}`, Level {br.get('level')}, {br.get('subject')})",
        "",
        f"**Problem:** {br['problem']}",
        "",
        f"**Ground truth:** `{br['ground_truth']}`",
        "",
        "| Model | Extracted | Boxed? | Correct? | Tokens | Truncated? | Reflection KW |",
        "|---|---|---:|---:|---:|---:|---:|",
        f"| Baseline | `{br['extracted_answer']}` | {br['has_boxed']} | {br['is_correct']} | {br['response_token_len']} | {br['hit_max_tokens']} | {br['reflection_total']} |",
        f"| Format-Only | `{fr['extracted_answer']}` | {fr['has_boxed']} | {fr['is_correct']} | {fr['response_token_len']} | {fr['hit_max_tokens']} | {fr['reflection_total']} |",
        f"| Our 1-Shot `pi1` | `{orow['extracted_answer']}` | {orow['has_boxed']} | {orow['is_correct']} | {orow['response_token_len']} | {orow['hit_max_tokens']} | {orow['reflection_total']} |",
        f"| Authors HF `pi1` | `{ar['extracted_answer']}` | {ar['has_boxed']} | {ar['is_correct']} | {ar['response_token_len']} | {ar['hit_max_tokens']} | {ar['reflection_total']} |",
        "",
        "**Baseline excerpt:**",
        "```text",
        _excerpt(br["response"]),
        "```",
        "",
        "**Our 1-Shot `pi1` (T4 LoRA) excerpt:**",
        "```text",
        _excerpt(orow["response"]),
        "```",
        "",
        "**Authors HF `pi1` (8x A100) excerpt:**",
        "```text",
        _excerpt(ar["response"]),
        "```",
        "",
    ]
    return "\n".join(lines)


def write_qualitative_audit(base_eval: Dict, comp_eval: Dict) -> None:
    b = {r["id"]: r for r in base_eval["math500"]}
    f = {r["id"]: r for r in comp_eval["models"]["format_only"]["math500"]}
    o = {r["id"]: r for r in comp_eval["models"]["oneshot_pi1"]["math500"]}
    a = {r["id"]: r for r in comp_eval["models"]["author_hf_pi1"]["math500"]}

    sections = [
        "# Qualitative Before/After Audit (MATH500)",
        "",
        "All excerpts below are verbatim from `results/baseline/baseline_eval.json` and `results/comparison/comparison_eval.json` (greedy `temp=0`, `max_new_tokens=1024`).",
        "",
        "## Summary Counts (Our 1-Shot `pi1` vs. Baseline)",
        "- **Pure format/truncation fixes (unboxed + truncated baseline → correct `pi1`, wrong format-only):** 50 problems",
        "- **Total unboxed baseline → correct `pi1`:** 70 problems",
        "- **Genuine reasoning reversals (boxed-wrong baseline → correct `pi1`):** 8 problems (authors HF: 28 problems, 14 with higher reflection count)",
        "- **Regressions (correct baseline → wrong `pi1`):** 12 problems (authors HF: 15 problems)",
        "",
        "## (a) Pure Format / Truncation Fixes",
        "",
        _format_case("Case A1 — Truncation Loop Eliminated (1024 → 62 tokens)", "test/prealgebra/1784.json", b["test/prealgebra/1784.json"], f["test/prealgebra/1784.json"], o["test/prealgebra/1784.json"], a["test/prealgebra/1784.json"]),
        _format_case("Case A2 — Crisp Concise Derivation (1024 → 91 tokens)", "test/algebra/1098.json", b["test/algebra/1098.json"], f["test/algebra/1098.json"], o["test/algebra/1098.json"], a["test/algebra/1098.json"]),
        "## (b) Genuine Reasoning Improvements & Self-Reflection",
        "",
        _format_case("Case B1 — Self-Verification Recovers Exact Answer (10 → 22)", "test/intermediate_algebra/337.json", b["test/intermediate_algebra/337.json"], f["test/intermediate_algebra/337.json"], o["test/intermediate_algebra/337.json"], a["test/intermediate_algebra/337.json"]),
        _format_case("Case B2 — Hard Level-5 Reasoning Fix (1.18 → 1.25)", "test/prealgebra/1558.json", b["test/prealgebra/1558.json"], f["test/prealgebra/1558.json"], o["test/prealgebra/1558.json"], a["test/prealgebra/1558.json"]),
        _format_case("Case B3 — Authors' Increased Reflection Fixes Wrong Boxed Answer (7 → 4)", "test/algebra/634.json", b["test/algebra/634.json"], f["test/algebra/634.json"], o["test/algebra/634.json"], a["test/algebra/634.json"]),
        "## (c) Regressions & Overfitting / Truncation Artifacts",
        "",
        _format_case("Case C1 — Level-1 Over-Thinking / Truncation Regression", "test/prealgebra/996.json", b["test/prealgebra/996.json"], f["test/prealgebra/996.json"], o["test/prealgebra/996.json"], a["test/prealgebra/996.json"]),
        _format_case("Case C2 — Symbolic Answer Substitution Regression", "test/intermediate_algebra/1566.json", b["test/intermediate_algebra/1566.json"], f["test/intermediate_algebra/1566.json"], o["test/intermediate_algebra/1566.json"], a["test/intermediate_algebra/1566.json"]),
    ]
    QUAL_PATH.write_text("\n".join(sections), encoding="utf-8")


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    base_sum = json.loads((RESULTS_DIR / "baseline" / "baseline_summary.json").read_text(encoding="utf-8"))
    comp_sum = json.loads((RESULTS_DIR / "comparison" / "comparison_summary.json").read_text(encoding="utf-8"))
    base_eval = json.loads((RESULTS_DIR / "baseline" / "baseline_eval.json").read_text(encoding="utf-8"))
    comp_eval = json.loads((RESULTS_DIR / "comparison" / "comparison_eval.json").read_text(encoding="utf-8"))

    make_training_curves()
    make_benchmark_comparison(base_sum, comp_sum, base_eval, comp_eval)
    make_error_breakdown(base_sum, comp_sum)
    write_qualitative_audit(base_eval, comp_eval)
    print("Generated all 3 plots and qualitative_examples.md successfully.")


if __name__ == "__main__":
    main()
