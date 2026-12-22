import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["WANDB_DISABLED"] = "true"

import csv
import inspect
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

MODEL_ID = "Qwen/Qwen2.5-Math-1.5B"
OUTPUT_DIR = Path("/kaggle/working")
CKPT_DIR = OUTPUT_DIR / "checkpoint_format_only"
METRICS_CSV = OUTPUT_DIR / "format_only_metrics.csv"
GENERATIONS_JSONL = OUTPUT_DIR / "format_only_generations.jsonl"
CONFIG_JSON = OUTPUT_DIR / "format_only_config.json"

PI1_PROMPT_TEXT = (
    "The pressure \\( P \\) exerted by wind on a sail varies jointly as the area "
    "\\( A \\) of the sail and the cube of the wind's velocity \\( V \\). When the "
    "velocity is \\( 8 \\) miles per hour, the pressure on a sail of \\( 2 \\) square "
    "feet is \\( 4 \\) pounds. Find the wind velocity when the pressure on \\( 4 \\) "
    "square feet of sail is \\( 32 \\) pounds. "
    "Let's think step by step and output the final answer within \\boxed{}."
)

PROMPT_TEMPLATE = (
    "<|im_start|>system\n"
    "Please reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n"
    "<|im_start|>user\n"
    "{input}<|im_end|>\n"
    "<|im_start|>assistant\n"
)

MAX_STEPS = 60
LEARNING_RATE = 2e-5
NUM_GENERATIONS = 4
PER_DEVICE_BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 2
MAX_PROMPT_LENGTH = 512
MAX_COMPLETION_LENGTH = 1024
TEMPERATURE = 0.6
BETA_KL = 0.001
ENTROPY_COEF = 0.001
LORA_R = 16
LORA_ALPHA = 32
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SEED = 42


def ensure_packages() -> None:
    subprocess.run(
        [sys.executable, "-m", "pip", "uninstall", "-y", "torchao"],
        check=False,
        timeout=60,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--no-input",
            "trl>=0.16.0",
            "peft>=0.12.0",
            "accelerate>=0.34.0",
            "datasets>=2.20.0",
        ],
        check=False,
        timeout=300,
    )


def last_boxed_only_string(text: str) -> Optional[str]:
    if not text:
        return None
    idx = text.rfind("\\boxed")
    if idx < 0:
        idx = text.rfind("\\fbox")
        if idx < 0:
            return None
    if text[idx : idx + 7] == "\\boxed ":
        tail = text[idx + 7 :].split("$")[0].split("\n")[0].strip()
        return f"\\boxed {tail}" if tail else None
    brace_start = text.find("{", idx)
    if brace_start < 0 or brace_start - idx > 10:
        return None
    depth = 0
    for pos in range(brace_start, len(text)):
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
            if depth == 0:
                return text[idx : pos + 1]
    return None


def remove_boxed(boxed_str: Optional[str]) -> Optional[str]:
    if not boxed_str:
        return None
    if boxed_str.startswith("\\boxed "):
        return boxed_str[len("\\boxed ") :].strip()
    if boxed_str.startswith("\\boxed{") and boxed_str.endswith("}"):
        return boxed_str[len("\\boxed{") : -1].strip()
    if boxed_str.startswith("\\fbox{") and boxed_str.endswith("}"):
        return boxed_str[len("\\fbox{") : -1].strip()
    return None


def extract_boxed_answer(text: str) -> Tuple[Optional[str], bool]:
    boxed = last_boxed_only_string(text)
    if boxed is None:
        return None, False
    ans = remove_boxed(boxed)
    if ans is None or ans == "":
        return None, False
    return ans, True


def _completion_to_text(comp) -> str:
    if isinstance(comp, str):
        return comp
    if isinstance(comp, list) and comp and isinstance(comp[0], dict):
        return str(comp[-1].get("content", ""))
    return str(comp)


def compute_probe_entropy(model, tokenizer, prompt_text: str) -> float:
    import torch

    enc = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=MAX_PROMPT_LENGTH).to(model.device)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        logits = model(**enc).logits[:, -1, :].float()
        probs = torch.softmax(logits, dim=-1)
        log_probs = torch.log_softmax(logits, dim=-1)
        ent = -(probs * log_probs).sum(dim=-1).mean().item()
    if was_training:
        model.train()
    return float(ent)


def main() -> None:
    ensure_packages()

    import torch
    import trl
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["WANDB_DISABLED"] = "true"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("torch:", torch.__version__, "trl:", trl.__version__, "cuda:", torch.cuda.is_available(), flush=True)
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print("gpu:", props.name, "vram_gb:", round(props.total_memory / 1e9, 2), "cc:", f"{props.major}.{props.minor}", flush=True)

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    formatted_prompt = PROMPT_TEMPLATE.format(input=PI1_PROMPT_TEXT)
    repeat_count = max(128, MAX_STEPS * PER_DEVICE_BATCH_SIZE * GRAD_ACCUM_STEPS // NUM_GENERATIONS + 16)
    dataset = Dataset.from_list([{"prompt": formatted_prompt} for _ in range(repeat_count)])

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float16,
        attn_implementation="sdpa",
        device_map={"": 0} if torch.cuda.is_available() else "cpu",
        trust_remote_code=True,
    )
    model.config.use_cache = False

    peft_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGETS,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    step_counter = {"calls": 0}

    def format_only_reward(prompts, completions, **kwargs) -> List[float]:
        step_counter["calls"] += 1
        rewards = []
        with open(GENERATIONS_JSONL, "a", encoding="utf-8") as handle:
            for idx, comp in enumerate(completions):
                text = _completion_to_text(comp)
                extracted, has_boxed = extract_boxed_answer(text)
                score = 1.0 if has_boxed else 0.0
                rewards.append(score)
                if idx == 0:
                    handle.write(
                        json.dumps(
                            {
                                "reward_call": step_counter["calls"],
                                "extracted": extracted,
                                "has_boxed": has_boxed,
                                "reward": score,
                                "char_len": len(text),
                                "response_preview": text[:400],
                            }
                        )
                        + "\n"
                    )
        return rewards

    assert format_only_reward([formatted_prompt], [r"Answer is \boxed{999}"]) == [1.0]
    assert format_only_reward([formatted_prompt], ["Answer is 12.8 without box"]) == [0.0]
    if GENERATIONS_JSONL.exists():
        GENERATIONS_JSONL.unlink()

    fieldnames = [
        "step",
        "reward",
        "reward_std",
        "loss",
        "kl",
        "entropy",
        "probe_entropy",
        "completion_length",
        "elapsed_sec",
    ]
    with open(METRICS_CSV, "w", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=fieldnames).writeheader()

    start_time = time.time()

    class MetricsCSVCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, model=None, **kwargs):
            if not logs:
                return
            reward = logs.get("reward")
            if reward is None:
                reward = logs.get("rewards/format_only_reward/mean")
            reward_std = logs.get("reward_std")
            if reward_std is None:
                reward_std = logs.get("rewards/format_only_reward/std")
            comp_len = logs.get("completion_length")
            if comp_len is None:
                comp_len = logs.get("completions/mean_length")
            ent = logs.get("entropy")
            probe_ent = None
            if model is not None and (state.global_step <= 2 or state.global_step % 5 == 0):
                try:
                    probe_ent = round(compute_probe_entropy(model, tokenizer, formatted_prompt), 5)
                except Exception:
                    probe_ent = None
            if ent is None:
                ent = probe_ent
            row = {
                "step": state.global_step,
                "reward": reward,
                "reward_std": reward_std,
                "loss": logs.get("loss"),
                "kl": logs.get("kl"),
                "entropy": ent,
                "probe_entropy": probe_ent,
                "completion_length": comp_len,
                "elapsed_sec": round(time.time() - start_time, 2),
            }
            with open(METRICS_CSV, "a", newline="", encoding="utf-8") as handle:
                csv.DictWriter(handle, fieldnames=fieldnames).writerow(row)
            print(f"[FMT] step={row['step']} r={reward} r_std={reward_std} loss={row['loss']} kl={row['kl']} ent={ent} len={comp_len} t={row['elapsed_sec']}s", flush=True)

    cfg_sig = set(inspect.signature(GRPOConfig.__init__).parameters.keys())
    candidate_cfg = {
        "output_dir": str(OUTPUT_DIR / "tmp_format_runs"),
        "max_steps": MAX_STEPS,
        "learning_rate": LEARNING_RATE,
        "lr_scheduler_type": "constant",
        "per_device_train_batch_size": PER_DEVICE_BATCH_SIZE,
        "gradient_accumulation_steps": GRAD_ACCUM_STEPS,
        "num_generations": NUM_GENERATIONS,
        "max_prompt_length": MAX_PROMPT_LENGTH,
        "max_completion_length": MAX_COMPLETION_LENGTH,
        "temperature": TEMPERATURE,
        "beta": BETA_KL,
        "entropy_coef": ENTROPY_COEF,
        "fp16": True,
        "bf16": False,
        "gradient_checkpointing": True,
        "max_grad_norm": 1.0,
        "optim": "adamw_torch",
        "logging_steps": 1,
        "save_strategy": "steps",
        "save_steps": 30,
        "save_total_limit": 2,
        "report_to": "none",
        "seed": SEED,
        "remove_unused_columns": False,
        "use_vllm": False,
        "log_completions": False,
    }
    filtered_cfg = {k: v for k, v in candidate_cfg.items() if k in cfg_sig}
    dropped_cfg = sorted(set(candidate_cfg.keys()) - set(filtered_cfg.keys()))
    print("GRPOConfig dropped unsupported keys:", dropped_cfg, flush=True)
    training_args = GRPOConfig(**filtered_cfg)

    trainer_sig = set(inspect.signature(GRPOTrainer.__init__).parameters.keys())
    trainer_kwargs = {
        "model": model,
        "reward_funcs": [format_only_reward],
        "args": training_args,
        "train_dataset": dataset,
        "callbacks": [MetricsCSVCallback()],
    }
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_sig:
        trainer_kwargs["tokenizer"] = tokenizer

    run_config = {
        "model_id": MODEL_ID,
        "trl_version": trl.__version__,
        "task": "format_only_ablation",
        "prompt": PI1_PROMPT_TEXT,
        "lora_r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "lora_targets": LORA_TARGETS,
        "grpo_config": filtered_cfg,
        "dropped_grpo_keys": dropped_cfg,
    }
    CONFIG_JSON.write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    trainer = GRPOTrainer(**trainer_kwargs)
    print("Smoke-checking initial probe entropy...", flush=True)
    init_ent = compute_probe_entropy(trainer.model, tokenizer, formatted_prompt)
    print(f"Initial probe entropy: {init_ent:.5f}", flush=True)

    train_result = trainer.train()
    print("Training finished:", train_result, flush=True)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(CKPT_DIR))
    tokenizer.save_pretrained(str(CKPT_DIR))
    print("Saved checkpoint:", str(CKPT_DIR), flush=True)
    print("Saved metrics:", str(METRICS_CSV), str(GENERATIONS_JSONL), flush=True)


if __name__ == "__main__":
    main()
