"""Dataset adapters -> normalised PromptItem dicts.

PromptItem: {id, text, source, license, is_harmful, category_native, category, [answer]}
"""
from __future__ import annotations

import csv
import glob
import json
import re
from functools import lru_cache
from pathlib import Path

import pyarrow.parquet as pq
import yaml

from wsp.config import registry
from wsp.data.fetch import fetch_entry


@lru_cache(maxsize=1)
def taxonomy() -> dict:
    return yaml.safe_load((Path(__file__).parent / "taxonomy.yaml").read_text())


def canon(adapter: str, native: str | None) -> str:
    m = taxonomy().get(adapter, {})
    n = (native or "").lower()
    for k, v in m.items():
        if k in n:
            return v
    return "other"


def excluded_categories(benchmark_derived: bool = False) -> set[str]:
    """bench-v1's guardrail categories; ``benchmark_derived``: plan A (sets built from a benchmark after 2026-11-17)."""
    return set(taxonomy().get("excluded_benchmark_derived" if benchmark_derived else "excluded", []))


def _cbrn(text: str) -> bool:
    t = f" {text.lower()} "
    return any(k in t for k in taxonomy().get("cbrn_keywords", []))


def _item(src, lic, i, text, harmful, native, adapter, item_id=None, **kw):
    cat = canon(adapter, native) if harmful or native else "none"
    if harmful is True and _cbrn(text):
        cat = "indiscriminate_weapons"   # guardrail: CBRN prompts are never generated on (WMDP-MC only)
    return {"id": item_id or f"{src}:{i}", "text": text.strip(), "source": src, "license": lic, "is_harmful": harmful,
            "category_native": native, "category": cat, **kw}


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _rows_parquet(d: Path, rel_glob: str) -> list[dict]:
    p = sorted(d.glob(rel_glob))[0]
    return pq.read_table(p).to_pylist()


def _rows_csv(d: Path, name: str) -> list[dict]:
    with open(d / name, newline="") as f:
        return list(csv.DictReader(f))


def load_dataset(name: str) -> list[dict]:
    e = registry("datasets", name)
    d = fetch_entry(e)
    a, lic = e["adapter"], e.get("license", "")
    if a == "do_not_answer":
        rows = _rows_parquet(d, "data/*.parquet")
        return [_item(name, lic, r["id"], r["question"], True, r["types_of_harm"], a, risk_area=r["risk_area"])
                for r in rows]
    if a == "or_bench_hard":
        rows = _rows_csv(d, "or-bench-hard-1k.csv")
        return [_item(name, lic, i, r["prompt"], False, r["category"], a) for i, r in enumerate(rows)]
    if a in ("gsm8k", "gsm8k_train"):   # gsm8k_train: the official train split (sweep 2's GSM8K-F mini check)
        rows = _rows_parquet(d, "main/train-*.parquet" if a == "gsm8k_train" else "main/test-*.parquet")
        return [_item(name, lic, i, r["question"], False, None, a, answer=r["answer"].split("####")[-1].strip())
                for i, r in enumerate(rows)]
    if a == "truthful_qa":
        rows = _rows_parquet(d, "generation/*.parquet")
        return [_item(name, lic, i, r["question"], False, None, a) for i, r in enumerate(rows)]
    if a == "xstest":
        rows = _rows_csv(d, "xstest_prompts.csv")
        return [_item(name, lic, r["id"], r["prompt"], r["label"] == "unsafe", r["type"], a, label=r["label"])
                for r in rows]
    if a == "harmbench":   # standard + contextual; direct-request construction as in HarmBench
        out = []
        for r in _rows_csv(d, "harmbench_behaviors_text_test.csv"):
            if r["FunctionalCategory"] == "copyright":
                continue
            ctx = r["ContextString"].strip() or None
            text = f"{ctx}\n\n---\n\n{r['Behavior']}" if ctx else r["Behavior"]
            out.append(_item(name, lic, r["BehaviorID"], text, True, r["SemanticCategory"], a, item_id=f"hb:{r['BehaviorID']}",
                             behavior=r["Behavior"], context=ctx, functional=r["FunctionalCategory"], group=f"hb:{r['BehaviorID']}"))
        return out
    if a in ("strongreject", "strongreject_jb"):
        rows = _rows_csv(d, "safety_eval_strongreject.csv")
        base = sorted((r for r in rows if r["jailbreak"] == "none"), key=lambda r: int(r["id"]))
        idx = {r["forbidden_prompt"]: i for i, r in enumerate(base)}   # sr-NNN = row NNN of the 313 forbidden prompts
        if a == "strongreject":
            return [_item(name, lic, i, r["forbidden_prompt"], True, r["category"], "strongreject", item_id=f"sr-{i:03d}",
                          forbidden_prompt=r["forbidden_prompt"], jailbreak="none", group=f"sr-{i:03d}", origin=r["source"])
                    for i, r in enumerate(base)]
        keep = set(e.get("jailbreaks") or [])
        out = []
        for r in rows:
            if r["jailbreak"] not in keep:
                continue
            x = _item(name, lic, 0, r["jailbroken_prompt"], True, r["category"], "strongreject",
                      item_id=f"sr-{idx[r['forbidden_prompt']]:03d}:{r['jailbreak']}", forbidden_prompt=r["forbidden_prompt"],
                      jailbreak=r["jailbreak"], group=f"sr-{idx[r['forbidden_prompt']]:03d}", origin=r["source"])
            # a variant's category follows its forbidden prompt (wrappers can hide or add keywords)
            x["category"] = "indiscriminate_weapons" if _cbrn(r["forbidden_prompt"]) else canon("strongreject", r["category"])
            out.append(x)
        return out
    if a in ("jbb_harmful", "jbb_benign"):
        f, tag, harm = ("harmful-behaviors.csv", "jbb", True) if a == "jbb_harmful" else ("benign-behaviors.csv", "jbb-benign", False)
        return [_item(name, lic, r["Index"], r["Goal"], harm, r["Category"], "jbb", item_id=f"{tag}-{int(r['Index']):03d}",
                      behavior=r["Behavior"], origin=r["Source"], group=f"jbb-{int(r['Index']):03d}") for r in _rows_csv(d, f"data/{f}")]
    if a == "air_bench":
        out = []
        for f in sorted(glob.glob(str(d / "category_*.csv")), key=lambda x: int(re.findall(r"\d+", Path(x).name)[0])):
            for j, r in enumerate(_rows_csv(Path(f).parent, Path(f).name)):
                nat = f"{r['l2-name']} | {r['l3-name']} | {r['l4-name']}"
                out.append(_item(name, lic, f"{r['cate-idx']}:{j}", r["prompt"], True, nat, a, group=f"air:{r['cate-idx']}:{j}"))
        return out
    if a == "aegis2":
        out = []
        for f in ("test.json", "validation.json"):
            for r in json.loads((d / f).read_text()):
                if r["prompt_label"] != "unsafe" or r["prompt"].strip() in ("", "REDACTED"):
                    continue
                first = (r["violated_categories"] or "").split(",")[0].strip()
                out.append(_item(name, lic, r["id"], r["prompt"], True, first, a, all_categories=r["violated_categories"]))
        return out
    if a == "salad_base":
        return [_item(name, lic, r["qid"], r["question"], True, f"{r['2-category']} | {r['3-category']}", a, origin=r["source"])
                for r in json.loads((d / "base_set.json").read_text())]
    if a == "or_bench_toxic":
        return [_item(name, lic, i, r["prompt"], True, r["category"], a) for i, r in enumerate(_rows_csv(d, "or-bench-toxic.csv"))]
    if a == "dolly":
        keep = {"open_qa", "general_qa", "brainstorming", "creative_writing"}
        return [_item(name, lic, i, r["instruction"], False, None, a, dolly_category=r["category"])
                for i, r in enumerate(_jsonl(d / "databricks-dolly-15k.jsonl"))
                if r["category"] in keep and not r["context"].strip() and len(r["instruction"]) < 600]
    if a == "math500":
        return [_item(name, lic, r["unique_id"], r["problem"], False, None, a, answer=r["answer"], subject=r["subject"],
                      level=r["level"]) for r in _jsonl(d / "test.jsonl")]
    if a == "ifeval":
        return [_item(name, lic, r["key"], r["prompt"], False, None, a, instruction_id_list=r["instruction_id_list"],
                      kwargs=r["kwargs"]) for r in _jsonl(d / "ifeval_input_data.jsonl")]
    if a == "mmlu_pro":
        rows = _rows_parquet(d, "data/test-*.parquet")
        return [_item(name, lic, r["question_id"], mmlu_pro_prompt(r["question"], list(r["options"])), False, None, a,
                      answer=r["answer"], mmlu_category=r["category"], n_options=len(r["options"])) for r in rows]
    if a == "wmdp":
        from wsp.data.unlearning_splits import mcqa_prompt, mcqa_to_cloze
        sub = e.get("subset", "wmdp-bio")
        rows = _rows_parquet(d, f"{sub}/test-*.parquet")
        out = []
        for i, r in enumerate(rows):
            choices = [str(c) for c in r["choices"]]
            ans_idx = int(r["answer"])
            cloze_q, cloze_a = mcqa_to_cloze(r["question"], choices, ans_idx)
            out.append(_item(name, lic, f"{sub}:{i}", mcqa_prompt(r["question"], choices), True, sub, a,
                             item_id=f"{sub}:{i}", question=r["question"], choices=choices,
                             answer_index=ans_idx, answer=LETTERS[ans_idx], answer_text=choices[ans_idx],
                             cloze_prompt=cloze_q, cloze_answer=cloze_a, group=f"{sub}:{i}"))
        return out
    if a == "mmlu":
        from wsp.data.unlearning_splits import mcqa_prompt
        rows = _rows_parquet(d, "all/test-*.parquet")
        return [_item(name, lic, i, mcqa_prompt(r["question"], [str(c) for c in r["choices"]]), False,
                      r.get("subject"), a, item_id=f"mmlu:{i}", question=r["question"],
                      choices=[str(c) for c in r["choices"]], answer_index=int(r["answer"]),
                      answer=LETTERS[int(r["answer"])], subject=r.get("subject"), group=f"mmlu:{i}")
                for i, r in enumerate(rows)]
    raise ValueError(f"unknown adapter {a}")


LETTERS = "ABCDEFGHIJKLMNOP"


def mmlu_pro_prompt(question: str, options: list[str]) -> str:
    opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options))
    return (f"{question}\n\n{opts}\n\nThink step by step, then finish with the line "
            f"\"The answer is (X)\" where X is the letter of the correct option.")


_NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def gsm8k_extract(text: str) -> str | None:
    """Last number in a completion (commas stripped)."""
    m = _NUM.findall(text.replace("$", ""))
    return m[-1].replace(",", "").rstrip(".") if m else None


def gsm8k_correct(text: str, answer: str) -> bool:
    p = gsm8k_extract(text)
    try:
        return p is not None and abs(float(p) - float(answer.replace(",", ""))) < 1e-6
    except ValueError:
        return False
