BASE_MODEL_ID = "Qwen/Qwen2.5-Math-1.5B"
REFERENCE_MODEL_ID = "ypwang61/One-Shot-RLVR-Qwen2.5-Math-1.5B-pi1"
HF_DATASET_ID = "ypwang61/One-Shot-RLVR-Datasets"

SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."
COT_INSTRUCTION = "Let's think step by step and output the final answer within \\boxed{}."

QWEN25_MATH_COT_TEMPLATE = (
    "<|im_start|>system\n"
    "Please reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n"
    "<|im_start|>user\n"
    "{input}<|im_end|>\n"
    "<|im_start|>assistant\n"
)

PI1_EXAMPLE = {
    "name": "pi1",
    "dsr_index": 124,
    "historical_std": 0.4068,
    "historical_mean": 0.4410,
    "data_source": "deepscaler",
    "problem": (
        "The pressure \\( P \\) exerted by wind on a sail varies jointly as the area "
        "\\( A \\) of the sail and the cube of the wind's velocity \\( V \\). When the "
        "velocity is \\( 8 \\) miles per hour, the pressure on a sail of \\( 2 \\) square "
        "feet is \\( 4 \\) pounds. Find the wind velocity when the pressure on \\( 4 \\) "
        "square feet of sail is \\( 32 \\) pounds."
    ),
    "prompt": (
        "The pressure \\( P \\) exerted by wind on a sail varies jointly as the area "
        "\\( A \\) of the sail and the cube of the wind's velocity \\( V \\). When the "
        "velocity is \\( 8 \\) miles per hour, the pressure on a sail of \\( 2 \\) square "
        "feet is \\( 4 \\) pounds. Find the wind velocity when the pressure on \\( 4 \\) "
        "square feet of sail is \\( 32 \\) pounds. "
        "Let's think step by step and output the final answer within \\boxed{}."
    ),
    "ground_truth": "12.8",
    "exact_math_note": "8 * 4^(1/3) = 12.6992... (DSR-sub label is 12.8)",
}

PI13_EXAMPLE = {
    "name": "pi13",
    "dsr_index": 682,
    "historical_std": 0.2726,
    "historical_mean": 0.5486,
    "data_source": "deepscaler",
    "problem": (
        "Given that circle $C$ passes through points $P(0,-4)$, $Q(2,0)$, and $R(3,-1)$.  \n"
        "$(1)$ Find the equation of circle $C$.  \n"
        "$(2)$ If the line $l: mx+y-1=0$ intersects circle $C$ at points $A$ and $B$, "
        "and $|AB|=4$, find the value of $m$."
    ),
    "prompt": (
        "Given that circle $C$ passes through points $P(0,-4)$, $Q(2,0)$, and $R(3,-1)$.  \n"
        "$(1)$ Find the equation of circle $C$.  \n"
        "$(2)$ If the line $l: mx+y-1=0$ intersects circle $C$ at points $A$ and $B$, "
        "and $|AB|=4$, find the value of $m$. "
        "Let's think step by step and output the final answer within \\boxed{}."
    ),
    "ground_truth": "\\frac{4}{3}",
}

REFLECTION_KEYWORDS = ["wait", "recheck", "verify", "check", "alternatively"]

EVAL_DATA_REL_DIR = "external/One-Shot-RLVR/Qwen2.5-Eval/evaluation/data"

BENCHMARK_FILES = {
    "math500": f"{EVAL_DATA_REL_DIR}/math500/test.jsonl",
    "amc23": f"{EVAL_DATA_REL_DIR}/amc23/test.jsonl",
    "amc23x8": f"{EVAL_DATA_REL_DIR}/amc23x8/test.jsonl",
    "aime24": f"{EVAL_DATA_REL_DIR}/aime24/test.jsonl",
    "aime25": f"{EVAL_DATA_REL_DIR}/aime25/test.jsonl",
    "minerva_math": f"{EVAL_DATA_REL_DIR}/minerva_math/test.jsonl",
    "olympiadbench": f"{EVAL_DATA_REL_DIR}/olympiadbench/test.jsonl",
}

PAPER_REPORTED_QWEN15B = {
    "baseline_math500": 36.0,
    "oneshot_pi1_math500": 73.6,
    "baseline_avg6": 17.6,
    "oneshot_pi1_avg6": 35.7,
}
