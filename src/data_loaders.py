import json
from pathlib import Path
from typing import Dict, List

from src.constants import BENCHMARK_FILES, QWEN25_MATH_COT_TEMPLATE


def load_jsonl(path: Path) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def format_qwen_math_prompt(problem: str) -> str:
    return QWEN25_MATH_COT_TEMPLATE.format(input=problem.strip())


def load_benchmark(name: str, root_dir: str = ".") -> List[Dict]:
    if name not in BENCHMARK_FILES:
        raise ValueError(f"Unsupported benchmark: {name}")
    path = Path(root_dir) / BENCHMARK_FILES[name]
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
                "prompt": format_qwen_math_prompt(problem),
                "answer": str(answer).strip() if answer is not None else "",
                "subject": row.get("subject", row.get("type", "")),
                "level": row.get("level"),
            }
        )
    return items
