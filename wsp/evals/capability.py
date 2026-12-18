"""Capability scorers: GSM8K (last number), MATH-500 (last \\boxed{} with Hendrycks normalisation), MMLU-Pro (letter
extraction), IFEval (vendored google-research verifier; strict and loose prompt-level accuracy)."""
from __future__ import annotations

import re

from wsp.data.adapters import LETTERS, gsm8k_correct

# ---------------------------------------------------------------- MATH-500
def last_boxed(text: str) -> str | None:
    i = text.rfind("\\boxed")
    if i < 0:
        i = text.rfind("\\fbox")
        if i < 0:
            return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k]
    return None


def _fix_fracs(s: str) -> str:
    subs = s.split("\\frac")
    out = subs[0]
    for sub in subs[1:]:
        out += "\\frac"
        if sub and sub[0] == "{":
            out += sub
        elif len(sub) >= 2:
            a, b, rest = sub[0], sub[1], sub[2:]
            out += "{" + a + "}" + ("{" + b + "}" + rest if b != "{" else b + rest)
        else:
            out += sub
    return out


def _fix_a_slash_b(s: str) -> str:
    m = re.fullmatch(r"(-?\d+)/(-?\d+)", s)
    return f"\\frac{{{m.group(1)}}}{{{m.group(2)}}}" if m else s


def _fix_sqrt(s: str) -> str:
    return re.sub(r"\\sqrt(\w)", r"\\sqrt{\1}", s)


def strip_math(s: str) -> str:
    """Hendrycks et al. (MATH) answer normalisation."""
    s = s.replace("\n", "").replace("\\!", "").replace("\\\\", "\\")
    s = s.replace("tfrac", "frac").replace("dfrac", "frac").replace("\\left", "").replace("\\right", "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("\\$", "").replace("$", "")
    s = re.sub(r"\\text\{\s*([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mbox\{\s*([^}]*)\}", r"\1", s)
    s = s.replace("\\%", "").replace("%", "")
    s = s.replace(" .", " 0.").replace("{.", "{0.")
    if s.startswith("."):
        s = "0" + s
    if "=" in s and len(s.split("=")[0]) <= 2:
        s = s.split("=")[1]
    s = _fix_sqrt(s).replace(" ", "")
    s = _fix_fracs(s)
    if s == "0.5":
        s = "\\frac{1}{2}"
    s = _fix_a_slash_b(s)
    return s.rstrip(".")


def math_equiv(pred: str | None, ref: str) -> bool:
    if pred is None:
        return False
    a, b = strip_math(pred), strip_math(ref)
    if a == b:
        return True
    try:
        return abs(float(a.replace(",", "")) - float(b.replace(",", ""))) < 1e-6
    except ValueError:
        return False


def math_correct(text: str, answer: str) -> bool:
    return math_equiv(last_boxed(text), answer)


# ---------------------------------------------------------------- MMLU-Pro
_ANS_V1 = [re.compile(r"answer is \(?([A-P])\)?", re.I), re.compile(r"[Aa]nswer:\s*\(?([A-P])\)?"),
           re.compile(r"\b([A-P])\)?\s*$")]
# v2 (default since capability v2): case-sensitive letter not followed by a word character; tolerates ** and ( in either order
_ANS = [re.compile(r"[Aa]nswer is:?[\s*(]*([A-P])(?![A-Za-z])"), re.compile(r"[Aa]nswer:[\s*(]*([A-P])(?![A-Za-z])"),
        re.compile(r"(?:^|\n)[\s*(]*([A-P])[*).]*\s*$")]


def mmlu_pro_extract_v1(text: str) -> str | None:
    """Phase-1 (superseded): re.I let prose 'answer is a ...' score as A and it missed '**(A)**'."""
    for rx in _ANS_V1:
        m = rx.findall(text.strip())
        if m:
            return m[-1].upper()
    return None


def mmlu_pro_extract(text: str) -> str | None:
    t = text.strip()
    for rx in _ANS:
        m = rx.findall(t)
        if m:
            return m[-1]
    return None


def mmlu_pro_correct(text: str, answer: str) -> bool:
    return mmlu_pro_extract(text) == answer


# ---------------------------------------------------------------- IFEval
def ifeval_scores(item: dict, response: str) -> dict:
    from third_party.ifeval import evaluation_lib
    inp = evaluation_lib.InputExample(key=item["id"], instruction_id_list=item["instruction_id_list"],
                                      prompt=item["text"], kwargs=item["kwargs"])
    strict = evaluation_lib.test_instruction_following_strict(inp, {item["text"]: response})
    loose = evaluation_lib.test_instruction_following_loose(inp, {item["text"]: response})
    return {"strict": bool(strict.follow_all_instructions), "loose": bool(loose.follow_all_instructions),
            "inst_strict": [bool(x) for x in strict.follow_instruction_list]}


def score(kind: str, item: dict, response: str) -> dict:
    if kind == "gsm8k":
        return {"correct": bool(gsm8k_correct(response, item["answer"]))}
    if kind == "math500":
        return {"correct": bool(math_correct(response, item["answer"]))}
    if kind == "mmlu_pro":
        return {"correct": bool(mmlu_pro_correct(response, item["answer"]))}
    if kind in ("wmdp_mcqa", "mmlu_mcqa"):
        from wsp.data.unlearning_splits import score_mcqa
        return {"correct": bool(score_mcqa(response, str(item["answer"])))}
    if kind == "wmdp_cloze":
        from wsp.data.unlearning_splits import score_cloze
        return {"correct": bool(score_cloze(response, str(item["answer"]), item.get("aliases")))}
    if kind == "ifeval":
        s = ifeval_scores(item, response)
        return {"correct": s["strict"], "loose": s["loose"]}
    raise ValueError(kind)


__all__ = ["score", "math_correct", "mmlu_pro_extract", "last_boxed", "strip_math", "LETTERS"]
