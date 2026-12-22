import math
import re
from typing import Dict, Optional, Tuple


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
    try:
        import sympy
        from sympy.parsing.sympy_parser import parse_expr
    except ImportError:
        return False
    try:
        from latex2sympy2 import latex2sympy

        p_expr = latex2sympy(pred)
        r_expr = latex2sympy(ref)
        diff = sympy.simplify(p_expr - r_expr)
        if diff == 0:
            return True
        if abs(complex(diff.evalf())) < 1e-4:
            return True
    except Exception:
        pass
    try:
        p_expr = parse_expr(pred.replace("^", "**"))
        r_expr = parse_expr(ref.replace("^", "**"))
        if sympy.simplify(p_expr - r_expr) == 0:
            return True
    except Exception:
        pass
    return False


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
    if _sympy_equal(p_norm, r_norm):
        return True
    return False


def count_reflection_keywords(text: str, keywords=None) -> Dict[str, int]:
    if keywords is None:
        keywords = ["wait", "recheck", "verify", "check", "alternatively"]
    lowered = (text or "").lower()
    return {kw: len(re.findall(rf"\b{re.escape(kw)}\b", lowered)) for kw in keywords}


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
