# -*- coding: utf-8 -*-
"""code/eval_winrate.py —— 双向盲评 win rate 统计与门禁判定（11 篇评测体系 / 门禁 G6）。

口径（基准第三节 G6）：
- **位置交换消除位置偏置**：同一对回答在 (A 在前) 与 (B 在前) 两种顺序下各评一次。
- **平局计 0.5**。
- **两次顺序判定不一致的样本计平局，不剔除**（剔除会系统性抬高胜率）。
- 置信区间用 **Wilson 区间**（p 接近 0/1 或小样本时 Wald 区间失效）。
- 样本量门禁默认 n ≥ 500；胜率门禁默认 ≥ 55% 且 95% CI 下界 > 50%。

输入格式（jsonl，每行一条「一对回答」）：
    {"id": "...",
     "first":  "first" | "second" | "tie",   # 展示顺序 (A 在前, B 在后) 时评审的判定
     "second": "first" | "second" | "tie"}   # 展示顺序 (B 在前, A 在后) 时评审的判定
其中 first/second 是**位置口径**：评审说「前面那条更好」就填 first。
脚本负责把位置口径换算成模型口径，再判断两次是否一致。

用法：
    python code/eval_winrate.py --judgments judge.jsonl --output winrate_report.json
    python code/eval_winrate.py --dry_run
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common as C  # noqa: E402

C.ensure_utf8_stdout()  # 让 --help 与日志里的中文在 Windows 控制台也能正确显示

VALID_VERDICTS = ("first", "second", "tie")


def positional_to_model(verdict: str, a_is_first: bool) -> str:
    """把「位置口径」的判定换算成「模型口径」：返回 "a" / "b" / "tie"。"""
    if verdict not in VALID_VERDICTS:
        raise ValueError(f"判定值必须是 {VALID_VERDICTS} 之一，收到 {verdict!r}")
    if verdict == "tie":
        return "tie"
    winner_is_first = verdict == "first"
    if a_is_first:
        return "a" if winner_is_first else "b"
    return "b" if winner_is_first else "a"


def summarize(judgments) -> dict:
    """把双向盲评结果汇总成胜率统计。

    Args:
        judgments: iterable[dict]，每项含 first / second 两个位置口径判定。

    Returns:
        统计字典（含 wins / ties / 不一致样本数 / win_rate / Wilson CI）。
    """
    n = 0
    wins_a = 0
    wins_b = 0
    ties_consistent = 0
    ties_inconsistent = 0
    a_win_when_a_first = 0
    a_win_when_b_first = 0

    for i, item in enumerate(judgments):
        if "first" not in item or "second" not in item:
            raise ValueError(f"第 {i} 条缺少 first / second 字段：{item!r}")
        fwd = positional_to_model(str(item["first"]), a_is_first=True)
        rev = positional_to_model(str(item["second"]), a_is_first=False)
        n += 1
        if fwd == "a":
            a_win_when_a_first += 1
        if rev == "a":
            a_win_when_b_first += 1

        if fwd != rev:
            # 不一致样本计平局，不剔除（剔除会系统性抬高胜率）
            ties_inconsistent += 1
        elif fwd == "a":
            wins_a += 1
        elif fwd == "b":
            wins_b += 1
        else:
            ties_consistent += 1

    if n == 0:
        raise ValueError("没有任何评审样本，无法计算 win rate")

    ties = ties_consistent + ties_inconsistent
    win_rate = (wins_a + 0.5 * ties) / n
    ci_low, ci_high = C.wilson_ci(win_rate, n)
    return {
        "n": n,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
        "ties_consistent": ties_consistent,
        "ties_inconsistent": ties_inconsistent,
        "inconsistent_rate": ties_inconsistent / n,
        "win_rate": win_rate,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "position_bias": {
            "a_win_rate_when_a_shown_first": a_win_when_a_first / n,
            "a_win_rate_when_b_shown_first": a_win_when_b_first / n,
        },
    }


def make_synthetic_judgments(n: int, seed: int = 42):
    """dry_run 用：合成一批带位置偏置与不一致样本的双向盲评数据。

    设定：真实胜率约 60% 偏向 A；A 在前时评审判对概率 0.90，B 在前时 0.85（模拟位置偏置）。
    """
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        true_winner = "a" if rng.random() < 0.60 else "b"
        # 顺序 1：A 在前
        correct_1 = rng.random() < 0.90
        v1 = "first" if (correct_1 == (true_winner == "a")) else "second"
        # 顺序 2：B 在前
        correct_2 = rng.random() < 0.85
        v2 = "first" if (correct_2 == (true_winner == "b")) else "second"
        rows.append({"id": f"pair-{i:05d}", "first": v1, "second": v2})
    return rows


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="双向盲评 win rate：位置交换 + 平局 0.5 + 不一致计平局 + Wilson CI + 样本量门禁",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--judgments", default=None,
                   help="评审结果 jsonl（每行含 first / second 两个位置口径判定）")
    p.add_argument("--output", default="out-eval/winrate_report.json", help="JSON 报告输出路径")
    p.add_argument("--model_a_name", default="model_a", help="A 的名字（写进报告）")
    p.add_argument("--model_b_name", default="model_b", help="B 的名字（写进报告）")
    p.add_argument("--n_min", type=int, default=500, help="样本量门禁，默认 n≥500（门禁 G6）")
    p.add_argument("--min_win_rate", type=float, default=0.55, help="胜率门禁，默认 ≥55%%")
    p.add_argument("--z", type=float, default=1.96, help="Wilson 区间的 z 值，1.96 = 95%%")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry_run", action="store_true",
                   help="离线冒烟：合成 600 条带位置偏置与不一致样本的评审数据，跑通全流程并出报告")
    return p


def main() -> None:
    args = build_argparser().parse_args()

    if args.dry_run:
        judgments = make_synthetic_judgments(600, seed=args.seed)
        print("[dry_run] 合成 %d 条双向盲评数据（内置位置偏置与不一致样本）" % len(judgments))
    else:
        if not args.judgments:
            raise ValueError("必须提供 --judgments 文件，或使用 --dry_run")
        judgments = []
        with open(args.judgments, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    judgments.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{args.judgments} 第 {line_no} 行不是合法 JSON：{exc}") from exc
        print("[data] 读取 %d 条评审结果：%s" % (len(judgments), args.judgments))

    stats = summarize(judgments)
    # z 值可配：默认 1.96；重新按指定 z 计算一次 CI
    if abs(args.z - 1.96) > 1e-9:
        stats["ci_low"], stats["ci_high"] = C.wilson_ci(stats["win_rate"], stats["n"], z=args.z)

    gate = {
        "n_min": args.n_min,
        "min_win_rate": args.min_win_rate,
        "z": args.z,
        "n_ok": stats["n"] >= args.n_min,
        "win_rate_ok": stats["win_rate"] >= args.min_win_rate,
        "ci_ok": stats["ci_low"] > 0.5,
    }
    gate["passed"] = bool(gate["n_ok"] and gate["win_rate_ok"] and gate["ci_ok"])

    report = {
        "model_a": args.model_a_name,
        "model_b": args.model_b_name,
        **stats,
        "gate": gate,
    }

    out_dir = os.path.dirname(args.output) or "."
    os.makedirs(out_dir, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("[winrate] %s vs %s" % (args.model_a_name, args.model_b_name))
    print("    n=%d  A胜=%d  B胜=%d  平局=%d（其中不一致计平局 %d）"
          % (stats["n"], stats["wins_a"], stats["wins_b"], stats["ties"], stats["ties_inconsistent"]))
    print("    win_rate=%.4f  95%% Wilson CI=[%.4f, %.4f]" % (stats["win_rate"], stats["ci_low"], stats["ci_high"]))
    print("    不一致率=%.4f  位置偏置：A在前时 A 胜率=%.4f，B在前时 A 胜率=%.4f"
          % (stats["inconsistent_rate"],
             stats["position_bias"]["a_win_rate_when_a_shown_first"],
             stats["position_bias"]["a_win_rate_when_b_shown_first"]))
    print("    门禁：n≥%d %s | win_rate≥%.2f %s | CI下界>0.5 %s"
          % (args.n_min, "OK" if gate["n_ok"] else "FAIL",
             args.min_win_rate, "OK" if gate["win_rate_ok"] else "FAIL",
             "OK" if gate["ci_ok"] else "FAIL"))
    print("    判定：%s    报告：%s" % ("通过" if gate["passed"] else "不通过", args.output))


if __name__ == "__main__":
    main()
