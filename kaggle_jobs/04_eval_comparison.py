import gc
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

BASE_MODEL_ID = "Qwen/Qwen2.5-Math-1.5B"
REFERENCE_MODEL_ID = "ypwang61/One-Shot-RLVR-Qwen2.5-Math-1.5B-pi1"
REPO_URL = "https://github.com/ypwang61/One-Shot-RLVR.git"
REPO_DIR = Path("/tmp/One-Shot-RLVR")
INPUT_DIR = Path("/kaggle/input")
OUTPUT_DIR = Path("/kaggle/working")
COMPARISON_PATH = OUTPUT_DIR / "comparison_eval.json"
SUMMARY_PATH = OUTPUT_DIR / "comparison_summary.json"
BATCH_SIZE = 32
MAX_NEW_TOKENS = 1024
AMC_NUM_SAMPLES = 8
AMC_TEMPERATURE = 0.6
SYMPY_TIMEOUT_SEC = 2
REFLECTION_KEYWORDS = ["wait", "recheck", "verify", "check", "alternatively"]
PROMPT_TEMPLATE = (
    "<|im_start|>system\n"
    "Please reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n"
    "<|im_start|>user\n"
    "{input}<|im_end|>\n"
    "<|im_start|>assistant\n"
)


class _GradingTimeout(Exception):
    pass


def _timeout_handler(signum, frame):
    raise _GradingTimeout()


def ensure_packages() -> None:
    subprocess.run(
        [sys.executable, "-m", "pip", "uninstall", "-y", "torchao"],
        check=False,
        timeout=60,
    )
    pkgs = []
    for mod, pkg in [
        ("sympy", "sympy"),
        ("accelerate", "accelerate"),
        ("peft", "peft>=0.12.0"),
        ("latex2sympy2", "latex2sympy2"),
    ]:
        try:
            __import__(mod)
        except ImportError:
            pkgs.append(pkg)
    if pkgs:
        print("Installing packages:", pkgs, flush=True)
        try:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "--no-input", *pkgs],
                check=False,
                timeout=180,
            )
        except subprocess.TimeoutExpired:
            print("Package install timed out; continuing with available libs.", flush=True)


def ensure_repo() -> Path:
    if not REPO_DIR.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)],
            check=True,
            timeout=120,
        )
    return REPO_DIR / "Qwen2.5-Eval" / "evaluation" / "data"


def find_adapter_dir(target_folder_name: str) -> Path:
    matches = []
    if INPUT_DIR.exists():
        for root, dirs, files in os.walk(INPUT_DIR):
            p = Path(root)
            if p.name == target_folder_name and "adapter_config.json" in files and "adapter_model.safetensors" in files:
                matches.append(p)
    if not matches:
        all_adapters = []
        if INPUT_DIR.exists():
            for root, dirs, files in os.walk(INPUT_DIR):
                if "adapter_config.json" in files:
                    all_adapters.append(root)
        raise FileNotFoundError(f"Could not find {target_folder_name} under {INPUT_DIR}. Found adapters: {all_adapters}")
    print(f"Found adapter {target_folder_name} at: {matches[0]}", flush=True)
    return matches[0]


def load_jsonl(path: Path) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_benchmark(data_dir: Path, name: str) -> List[Dict]:
    path = data_dir / name / "test.jsonl"
    raw_rows = load_jsonl(path)
    items = []
    for idx, row in enumerate(raw_rows):
        problem = row.get("problem") or row.get("question") or ""
        answer = row.get("answer")
        if answer is None and "final_answer" in row:
            fa = row["final_answer"]
            answer = fa[0] if isinstance(fa, list) and fa else str(fa)
        items.append(
            {
                "id": row.get("unique_id", row.get("id", idx)),
                "index": idx,
                "benchmark": name,
                "problem": problem,
                "prompt": PROMPT_TEMPLATE.format(input=problem.strip()),
                "answer": str(answer).strip() if answer is not None else "",
                "subject": row.get("subject", row.get("type", "")),
                "level": row.get("level"),
            }
        )
    return items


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


def _fix_fracs(string: str) -> str:
    substrs = string.split("\\frac")
    if len(substrs) == 1:
        return string
    new_str = substrs[0]
    for substr in substrs[1:]:
        new_str += "\\frac"
        if not substr:
            continue
        if substr[0] == "{":
            new_str += substr
        elif len(substr) >= 2:
            a, b = substr[0], substr[1]
            if b != "{":
                new_str += "{" + a + "}{" + b + "}" + substr[2:]
            else:
                new_str += "{" + a + "}" + b + substr[2:]
        else:
            return string
    return new_str


def _fix_sqrt(string: str) -> str:
    if "\\sqrt" not in string:
        return string
    splits = string.split("\\sqrt")
    new_str = splits[0]
    for split in splits[1:]:
        if split and split[0] != "{":
            new_str += "\\sqrt{" + split[0] + "}" + split[1:]
        else:
            new_str += "\\sqrt" + split
    return new_str


def _fix_a_slash_b(string: str) -> str:
    parts = string.split("/")
    if len(parts) != 2:
        return string
    a, b = parts
    try:
        ia, ib = int(a), int(b)
    except ValueError:
        return string
    if string == f"{ia}/{ib}":
        return f"\\frac{{{ia}}}{{{ib}}}"
    return string


def normalize_math_answer(string: Optional[str]) -> Optional[str]:
    if string is None:
        return None
    s = str(string).strip()
    m = re.search(r"^\\text\{(?P<text>.+?)\}$", s)
    if m is not None:
        s = m.group("text").strip()
    s = s.replace("\n", "")
    s = s.replace("\\!", "")
    s = s.replace("\\\\", "\\")
    s = s.replace("tfrac", "frac").replace("dfrac", "frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "")
    s = s.replace("\\$", "").replace("$", "")
    s = s.replace("\\%", "").replace("%", "")
    if "\\text{ " in s:
        parts = s.split("\\text{ ")
        if len(parts) == 2:
            s = parts[0]
    s = s.replace(" .", " 0.").replace("{.", "{0.")
    if not s:
        return ""
    if s[0] == ".":
        s = "0" + s
    if len(s.split("=")) == 2 and len(s.split("=")[0].strip()) <= 2:
        s = s.split("=")[1]
    s = s.rstrip(".").strip()
    s = _fix_sqrt(s)
    s = s.replace(" ", "")
    s = _fix_fracs(s)
    if s == "0.5":
        s = "\\frac{1}{2}"
    s = _fix_a_slash_b(s)
    return s


def _try_float(value: str) -> Optional[float]:
    cleaned = value.replace(",", "").strip()
    try:
        num = float(cleaned)
        if math.isfinite(num):
            return num
    except ValueError:
        pass
    m = re.fullmatch(r"(-?\d+)/(-?\d+)", cleaned)
    if m and int(m.group(2)) != 0:
        return int(m.group(1)) / int(m.group(2))
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}", cleaned)
    if m and int(m.group(3)) != 0:
        sign = -1.0 if m.group(1) == "-" else 1.0
        return sign * int(m.group(2)) / int(m.group(3))
    return None


def _sympy_equal(pred: str, ref: str) -> bool:
    if len(pred) > 120 or len(ref) > 120:
        return False
    try:
        import sympy
        from sympy.parsing.sympy_parser import parse_expr
    except ImportError:
        return False
    has_sigalrm = hasattr(signal, "SIGALRM")
    prev_handler = None
    if has_sigalrm:
        prev_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(SYMPY_TIMEOUT_SEC)
    try:
        try:
            from latex2sympy2 import latex2sympy

            p_expr = latex2sympy(pred)
            r_expr = latex2sympy(ref)
            diff = sympy.simplify(p_expr - r_expr)
            if diff == 0:
                return True
            if abs(complex(diff.evalf())) < 1e-4:
                return True
        except _GradingTimeout:
            return False
        except Exception:
            pass
        try:
            p_expr = parse_expr(pred.replace("^", "**"))
            r_expr = parse_expr(ref.replace("^", "**"))
            if sympy.simplify(p_expr - r_expr) == 0:
                return True
        except _GradingTimeout:
            return False
        except Exception:
            pass
        return False
    finally:
        if has_sigalrm:
            signal.alarm(0)
            if prev_handler is not None:
                signal.signal(signal.SIGALRM, prev_handler)


def answers_equal(prediction: Optional[str], reference: Optional[str], tol: float = 1e-4) -> bool:
    if prediction is None or reference is None:
        return False
    p_raw = str(prediction).strip()
    r_raw = str(reference).strip()
    if p_raw.lower() == r_raw.lower():
        return True
    p_norm = normalize_math_answer(p_raw)
    r_norm = normalize_math_answer(r_raw)
    if p_norm is None or r_norm is None or p_norm == "":
        return False
    if p_norm.lower() == r_norm.lower():
        return True
    p_val = _try_float(p_norm)
    r_val = _try_float(r_norm)
    if p_val is not None and r_val is not None:
        return math.isclose(p_val, r_val, rel_tol=tol, abs_tol=tol)
    return _sympy_equal(p_norm, r_norm)


def count_reflection_keywords(text: str) -> Dict[str, int]:
    lowered = (text or "").lower()
    return {kw: len(re.findall(rf"\b{re.escape(kw)}\b", lowered)) for kw in REFLECTION_KEYWORDS}


def evaluate_response(response_text: str, ground_truth: str) -> Dict:
    extracted, has_boxed = extract_boxed_answer(response_text)
    correct = answers_equal(extracted, ground_truth) if has_boxed else False
    kw_counts = count_reflection_keywords(response_text)
    return {
        "extracted_answer": extracted,
        "has_boxed": has_boxed,
        "is_correct": correct,
        "reflection_counts": kw_counts,
        "reflection_total": sum(kw_counts.values()),
    }


def get_eos_ids(tokenizer) -> List[int]:
    ids = []
    if tokenizer.eos_token_id is not None:
        ids.append(int(tokenizer.eos_token_id))
    for tok in ["<|im_end|>", "<|endoftext|>"]:
        tid = tokenizer.convert_tokens_to_ids(tok)
        if tid is not None and tid != tokenizer.unk_token_id and int(tid) not in ids:
            ids.append(int(tid))
    return ids


def generate_batch(model, tokenizer, prompts: List[str], eos_ids: List[int], temperature: float, max_new_tokens: int) -> List[Tuple[str, int, bool]]:
    import torch

    enc = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=1024,
    ).to(model.device)
    input_len = enc["input_ids"].shape[1]
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": eos_ids,
        "use_cache": True,
    }
    if temperature <= 0.0:
        gen_kwargs["do_sample"] = False
    else:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 0.95
    with torch.inference_mode():
        out = model.generate(**enc, **gen_kwargs)
    results = []
    eos_set = set(eos_ids)
    for row in out:
        gen_ids = row[input_len:]
        trim_len = len(gen_ids)
        stopped = False
        for pos, tid in enumerate(gen_ids.tolist()):
            if tid in eos_set or tid == tokenizer.pad_token_id:
                trim_len = pos
                stopped = tid in eos_set
                break
        trimmed = gen_ids[:trim_len]
        text = tokenizer.decode(trimmed, skip_special_tokens=True)
        hit_max = (not stopped) and (trim_len >= max_new_tokens)
        results.append((text, int(trim_len), hit_max))
    return results


def eval_math500(model, tokenizer, eos_ids: List[int], items: List[Dict], label: str) -> Tuple[List[Dict], Dict]:
    sorted_items = sorted(items, key=lambda x: len(x["prompt"]))
    records = []
    t0 = time.time()
    total = len(sorted_items)
    for start in range(0, total, BATCH_SIZE):
        bt0 = time.time()
        batch = sorted_items[start : start + BATCH_SIZE]
        outs = generate_batch(
            model,
            tokenizer,
            [x["prompt"] for x in batch],
            eos_ids,
            temperature=0.0,
            max_new_tokens=MAX_NEW_TOKENS,
        )
        for item, (resp, tok_len, hit_max) in zip(batch, outs):
            graded = evaluate_response(resp, item["answer"])
            records.append(
                {
                    "id": item["id"],
                    "index": item["index"],
                    "benchmark": "math500",
                    "subject": item["subject"],
                    "level": item["level"],
                    "problem": item["problem"],
                    "ground_truth": item["answer"],
                    "response": resp,
                    "response_token_len": tok_len,
                    "hit_max_tokens": hit_max,
                    **graded,
                }
            )
        done = min(start + BATCH_SIZE, total)
        acc_so_far = sum(r["is_correct"] for r in records) / len(records)
        print(f"[{label}] MATH500 {done}/{total} acc={acc_so_far:.4f} batch_sec={time.time()-bt0:.1f}s elapsed={time.time()-t0:.1f}s", flush=True)
    records.sort(key=lambda r: r["index"])
    n = len(records)
    summary = {
        "count": n,
        "accuracy": round(sum(r["is_correct"] for r in records) / n * 100, 2),
        "correct_count": sum(r["is_correct"] for r in records),
        "boxed_rate": round(sum(r["has_boxed"] for r in records) / n * 100, 2),
        "format_fail_count": sum(not r["has_boxed"] for r in records),
        "reasoning_fail_count": sum(r["has_boxed"] and not r["is_correct"] for r in records),
        "avg_token_len": round(sum(r["response_token_len"] for r in records) / n, 2),
        "hit_max_tokens_rate": round(sum(r["hit_max_tokens"] for r in records) / n * 100, 2),
        "avg_reflection_total": round(sum(r["reflection_total"] for r in records) / n, 3),
        "reflection_keyword_totals": {
            kw: sum(r["reflection_counts"][kw] for r in records) for kw in REFLECTION_KEYWORDS
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return records, summary


def eval_amc23(model, tokenizer, eos_ids: List[int], items: List[Dict], num_samples: int, label: str) -> Tuple[List[Dict], Dict]:
    expanded = []
    for item in items:
        for sample_idx in range(num_samples):
            expanded.append((item, sample_idx))
    expanded.sort(key=lambda pair: (len(pair[0]["prompt"]), pair[0]["index"], pair[1]))
    records = []
    t0 = time.time()
    total = len(expanded)
    for start in range(0, total, BATCH_SIZE):
        bt0 = time.time()
        batch = expanded[start : start + BATCH_SIZE]
        outs = generate_batch(
            model,
            tokenizer,
            [x[0]["prompt"] for x in batch],
            eos_ids,
            temperature=AMC_TEMPERATURE,
            max_new_tokens=MAX_NEW_TOKENS,
        )
        for (item, sample_idx), (resp, tok_len, hit_max) in zip(batch, outs):
            graded = evaluate_response(resp, item["answer"])
            records.append(
                {
                    "id": item["id"],
                    "index": item["index"],
                    "sample_idx": sample_idx,
                    "benchmark": "amc23",
                    "problem": item["problem"],
                    "ground_truth": item["answer"],
                    "response": resp,
                    "response_token_len": tok_len,
                    "hit_max_tokens": hit_max,
                    **graded,
                }
            )
        done = min(start + BATCH_SIZE, total)
        avg_so_far = sum(r["is_correct"] for r in records) / len(records)
        print(f"[{label}] AMC23 {done}/{total} avg@k={avg_so_far:.4f} batch_sec={time.time()-bt0:.1f}s elapsed={time.time()-t0:.1f}s", flush=True)
    records.sort(key=lambda r: (r["index"], r["sample_idx"]))
    by_q: Dict[int, List[Dict]] = {}
    for rec in records:
        by_q.setdefault(rec["index"], []).append(rec)
    pass_at_k = sum(any(r["is_correct"] for r in group) for group in by_q.values()) / len(by_q)
    n = len(records)
    summary = {
        "num_problems": len(by_q),
        "num_samples_per_problem": num_samples,
        "total_generations": n,
        "avg_at_k": round(sum(r["is_correct"] for r in records) / n * 100, 2),
        "pass_at_k": round(pass_at_k * 100, 2),
        "boxed_rate": round(sum(r["has_boxed"] for r in records) / n * 100, 2),
        "format_fail_count": sum(not r["has_boxed"] for r in records),
        "reasoning_fail_count": sum(r["has_boxed"] and not r["is_correct"] for r in records),
        "avg_token_len": round(sum(r["response_token_len"] for r in records) / n, 2),
        "hit_max_tokens_rate": round(sum(r["hit_max_tokens"] for r in records) / n * 100, 2),
        "avg_reflection_total": round(sum(r["reflection_total"] for r in records) / n, 3),
        "reflection_keyword_totals": {
            kw: sum(r["reflection_counts"][kw] for r in records) for kw in REFLECTION_KEYWORDS
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return records, summary


def load_eval_model(model_path: str, adapter_dir: Optional[Path] = None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer_src = BASE_MODEL_ID if adapter_dir is not None else model_path
    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_src, trust_remote_code=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    eos_ids = get_eos_ids(tokenizer)

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.float16,
        attn_implementation="sdpa",
        device_map={"": 0} if torch.cuda.is_available() else "cpu",
        trust_remote_code=True,
    )
    if adapter_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_dir))
        model = model.merge_and_unload()
    model.eval()
    return model, tokenizer, eos_ids


def cleanup_model(model, tokenizer) -> None:
    import torch

    del model
    del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    import torch

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_packages()
    data_dir = ensure_repo()

    print("torch:", torch.__version__, "cuda:", torch.cuda.is_available(), flush=True)
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print("gpu_count:", torch.cuda.device_count(), "gpu0:", props.name, "vram_gb:", round(props.total_memory / 1e9, 2), "cc:", f"{props.major}.{props.minor}", flush=True)

    pi1_adapter = find_adapter_dir("checkpoint_oneshot_pi1")
    fmt_adapter = find_adapter_dir("checkpoint_format_only")

    math500_items = load_benchmark(data_dir, "math500")
    amc23_items = load_benchmark(data_dir, "amc23")
    print("Loaded benchmarks math500:", len(math500_items), "amc23:", len(amc23_items), flush=True)

    model_specs = [
        ("oneshot_pi1", BASE_MODEL_ID, pi1_adapter),
        ("format_only", BASE_MODEL_ID, fmt_adapter),
        ("author_hf_pi1", REFERENCE_MODEL_ID, None),
    ]

    all_models_data = {}
    all_summaries = {}

    for idx, (tag, model_id, adapter_dir) in enumerate(model_specs):
        print(f"=== Evaluating {tag}: model={model_id} adapter={adapter_dir} ===", flush=True)
        torch.manual_seed(0)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(0)

        model, tokenizer, eos_ids = load_eval_model(model_id, adapter_dir)
        print(f"Loaded {tag} eos_ids={eos_ids}", flush=True)

        if idx == 0:
            sm_m, sm_m_sum = eval_math500(model, tokenizer, eos_ids, math500_items[:5], f"SMOKE-{tag}")
            sm_a, sm_a_sum = eval_amc23(model, tokenizer, eos_ids, amc23_items[:2], 2, f"SMOKE-{tag}")
            print(f"SMOKE {tag} MATH500:", json.dumps(sm_m_sum), flush=True)
            print(f"SMOKE {tag} AMC23:", json.dumps(sm_a_sum), flush=True)
            assert len(sm_m) == 5 and len(sm_a) == 4

        m_records, m_summary = eval_math500(model, tokenizer, eos_ids, math500_items, tag)
        a_records, a_summary = eval_amc23(model, tokenizer, eos_ids, amc23_items, AMC_NUM_SAMPLES, tag)

        model_payload = {
            "tag": tag,
            "model": model_id,
            "adapter": str(adapter_dir) if adapter_dir is not None else None,
            "math500_summary": m_summary,
            "amc23_summary": a_summary,
            "math500": m_records,
            "amc23": a_records,
        }
        per_model_path = OUTPUT_DIR / f"eval_{tag}.json"
        per_model_path.write_text(json.dumps(model_payload, indent=2), encoding="utf-8")
        print(f"Saved partial model eval: {per_model_path}", flush=True)

        all_models_data[tag] = model_payload
        all_summaries[tag] = {
            "model": model_id,
            "adapter": str(adapter_dir) if adapter_dir is not None else None,
            "math500": m_summary,
            "amc23": a_summary,
        }
        cleanup_model(model, tokenizer)

    comparison = {
        "config": {
            "dtype": "float16",
            "attn_implementation": "sdpa",
            "batch_size": BATCH_SIZE,
            "max_new_tokens": MAX_NEW_TOKENS,
            "math500_temperature": 0.0,
            "amc23_temperature": AMC_TEMPERATURE,
            "amc23_num_samples": AMC_NUM_SAMPLES,
            "sympy_timeout_sec": SYMPY_TIMEOUT_SEC,
            "length_sorted_batching": True,
        },
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "models": all_models_data,
    }
    summary = {
        "config": comparison["config"],
        "gpu": comparison["gpu"],
        "models": all_summaries,
    }
    COMPARISON_PATH.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("FINAL COMPARISON SUMMARY:", json.dumps(summary, indent=2), flush=True)
    print("Saved:", str(COMPARISON_PATH), str(SUMMARY_PATH), flush=True)


if __name__ == "__main__":
    main()
