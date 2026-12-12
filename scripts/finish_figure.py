"""Render the README chart from the checked, per-pool budget replay."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIGURE = ROOT / "docs/figures/finish-savings.svg"
NAMES = {"sft_round4": "R4 · SFT", "round5": "R5 · 同步", "round7": "R7 · 续训",
         "round8": "R8 · 流水线", "round9": "R9 · 回退", "round10": "R10 · 加训"}


def figure() -> str:
    pools = json.loads((ROOT / "docs/data/finish_budget.json").read_text(encoding="utf-8"))
    # The common axis is 0–50%. Keep bar lengths comparable across policies.
    rows = []
    ordered = sorted(pools, key=lambda k: pools[k]["curve"][-1]["saved_input_tokens"], reverse=True)
    for i, name in enumerate(ordered):
        pool = pools[name]
        point = pool["curve"][-1]
        saving = point["saved_input_tokens"]
        if point["cap"] != 8 or pool["tasks"] != 96 or not 0 <= saving <= 0.5:
            raise ValueError(f"{name} needs new chart labels or limits")
        y = 90 + 30 * i
        rows.append(f'''  <g transform="translate(0 {y})">
    <text x="40" class="label">{NAMES[name]}</text>
    <text x="210" text-anchor="end">{pool["tasks"] - pool["no_finish"]} / 96</text>
    <rect x="246" y="-5" width="300" height="10" rx="4" class="track"/>
    <rect x="246" y="-5" width="{600 * saving:.2f}" height="10" rx="4" class="bar"/>
    <text x="640" text-anchor="end" class="value">{saving:.2%}</text>
  </g>''')
    return '''<svg width="100%" viewBox="0 0 680 288" xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title description">
  <title id="title">早停能减少多少输入 token？</title>
  <desc id="description">每题上限八次。横条是均匀随机顺序下相对全量生成的期望输入降幅，统一刻度从零到百分之五十。</desc>
  <style>
    text {font: 14px system-ui, -apple-system, sans-serif; dominant-baseline: central; fill: #444441; font-variant-numeric: tabular-nums}
    .head text {font-size: 12px; fill: #5f5e5a}
    .label, .value {font-weight: 500}
    .value {fill: #0f6e56}
    .bar {fill: #0f6e56}
    .track {fill: #e1f5ee}
    @media (prefers-color-scheme: dark) {
      text {fill: #f1efe8}
      .head text {fill: #d3d1c7}
      .value {fill: #9fe1cb}
      .bar {fill: #5dcaa5}
      .track {fill: #085041}
    }
  </style>
  <g class="head" transform="translate(0 48)">
    <text x="40">评测池</text>
    <text x="210" text-anchor="end">至少一次主动结束</text>
    <text x="246">0%</text>
    <text x="396" text-anchor="middle">25%</text>
    <text x="546" text-anchor="end">50%</text>
    <text x="640" text-anchor="end">输入降幅</text>
  </g>
  <path d="M40 68H640" fill="none" stroke="#b4b2a9" stroke-width=".5"/>
''' + "\n".join(rows) + "\n</svg>\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        if FIGURE.read_bytes() != figure().encode():
            raise SystemExit("Rebuild the chart with python scripts/finish_figure.py")
    else:
        FIGURE.write_text(figure(), encoding="utf-8", newline="\n")
