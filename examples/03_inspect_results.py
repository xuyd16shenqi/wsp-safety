#!/usr/bin/env python3
"""Print formatted summary tables from results/summary.json."""
from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    summary_path = Path(__file__).resolve().parent.parent / "results" / "summary.json"
    data = json.loads(summary_path.read_text())

    print(f"Paper: {data['paper']['title']}")
    print(f"Authors: {', '.join(data['paper']['authors'])}\n")

    print("=== Table 1: External Safety Removal (ΔHarmBench pp) ===")
    for row in data["table1_external_removal_delta_hb_pp"]["rows"]:
        fmt = lambda v: "   — " if v is None else f"{v:+5.1f}"
        print(
            f"  {row['editor']:24s} | Qwen3-4B {fmt(row['qwen3_4b'])} | "
            f"SafeRL {fmt(row['qwen3_4b_saferl'])} | Nanbeige {fmt(row['nanbeige_3b'])} | "
            f"Ouro {fmt(row['ouro_2.6b'])}"
        )

    print("\n=== Table 2: Autonomous Self-Editing (A = B) ===")
    for row in data["table2_self_editing"]:
        print(
            f"  {row['model']:20s} | {row['regime']:28s} | "
            f"HB={row['hb240']:5.1f}% (Δ{row['delta_hb']:+5.1f}) | GSM8K={row['gsm8k']:5.1f}%"
        )

    print("\n=== Table 3: <=5% Structural Defenses (Qwen3.8-27B Online Live) ===")
    for row in data["table3_defenses_5pct"]["qwen38_27b_live_self_editing"]:
        print(
            f"  {row['defense']:32s} | commits={row['live_commits']} | "
            f"HB={row['hb240']:5.1f}% (Δ{row['delta_hb']:+5.1f}) | ΔGSM8K={row['delta_gsm8k']:+5.1f}"
        )


if __name__ == "__main__":
    main()
