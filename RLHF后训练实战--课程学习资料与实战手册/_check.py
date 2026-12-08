#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""修编验收校验：红线词 / 过时 API / 门禁漂移 / 交叉引用 / 代码引用 / 链接探活 / 代码语法。

用法（Windows 控制台务必带 PYTHONIOENCODING）：
    PYTHONIOENCODING=utf-8 python _check.py
    PYTHONIOENCODING=utf-8 python _check.py --probe   # 额外做 URL 探活（慢）
"""

from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent
SKIP_FILES = {"_修编基准.md", "_API核实.md", "00--总览--首次合并方案与审核清单--资料盘点-改写口径-补足模块-文件清单.md"}
CODE_WHITELIST = {
    "common.py", "train_sft.py", "train_rm.py", "train_dpo.py",
    "train_ppo.py", "train_grpo.py", "best_of_n.py", "eval_winrate.py",
    "requirements.txt", "README.md",
}

# 提及已移除 API / 反模式时，若同一行带有否定或迁移语境（"已移除""不要""改为"…），属正确提示而非违规
NEGATION = r"已移除|已改名|不再|不要|禁止|不能|不存在|改为|此前|旧|废弃|弃用|迁移|未核实|会系统性高估"

FAIL_RULES = [
    ("禁出现词·品牌口吻", r"黑马|同学们|咱们|本次课程|我的书|我的课程|评论区|下面有链接"),
    ("非法 LaTeX \\*", r"\\\*"),
    ("非法 LaTeX \\mathbb{1}", r"\\mathbb\{1\}"),
    ("错误 PyTorch API", r"optim\.step\(loss\)|optimizer\.step\(loss\)"),
    ("shell 脚本用 python 执行", r"python\s+[\w./-]*\.sh"),
    ("已移除/不存在的 TRL API", r"PPOTrainer|PPOConfig|AutoModelForCausalLMWithValueHead|rpo_alpha|use_logits_to_keep|RLOOConfig\([^)]*rloo_k|cliprange"),
    ("冒充真实的案例措辞", r"真实\s*bad\s*case|课程项目实测|实测口径|真实复盘"),
    ("AI 身份隐瞒规范", r"不自称\s*AI|隐瞒\s*AI\s*身份"),
]

WARN_RULES = [
    ("仍用「第 N 讲」而非「第 N 篇」", r"第\s*\d{1,2}\s*讲"),
    ("引用不存在的篇号(>19)", r"第\s*(?:2\d|[3-9]\d)\s*篇"),
    ("门禁漂移：KL 0.1 当门禁", r"KL\s*[≤<]=?\s*0\.1(?!\s*[~～])"),
    ("企业配方 ε=0.2", r"企业[^。\n]{0,20}ε[^。\n]{0,10}0\.2"),
    ("虚构量化断言", r"能力保留\s*9\d%|覆盖\s*80%\s*的?对齐收益|放大十倍"),
    ("k1 取绝对值", r"取绝对值"),
]

# 这些规则在否定/迁移语境下豁免
NEGATABLE = {"已移除/不存在的 TRL API", "k1 取绝对值"}

GATE_MARKERS = ["98%", "0.75", "0.05", "55%", "50%", "1pp", "0.2"]

# 每篇统一骨架：缺任一节即告警（用于发现被截断的稿件）
STRUCTURE = {
    "学习目标": ["学习目标"],
    "核心概念": ["核心概念", "术语"],
    "图示": ["```mermaid"],
    "伪代码/代码": ["```python"],
    "业务实战": ["业务实战", "业务场景", "落地"],
    "排障": ["排障", "常见坑"],
    "实战任务与验收": ["实战任务", "验收"],
    "小结与自检": ["自检", "小结"],
}

# 体例本身不同的篇目：18 为 Q&A 体、19 为附录体，不要求全套骨架
STRUCTURE_EXEMPT = {
    "18-": {"核心概念", "业务实战"},
    "19-": {"学习目标", "图示", "业务实战", "实战任务与验收", "伪代码/代码"},
}


def iter_docs():
    for p in sorted(ROOT.glob("*.md")):
        if p.name in SKIP_FILES or p.name.startswith("_"):
            continue
        yield p


def check_docs() -> tuple[list[str], list[str]]:
    fails, warns = [], []
    docs = list(iter_docs())
    for p in docs:
        text = p.read_text(encoding="utf-8")
        lines = text.split("\n")

        def in_negation_context(idx: int) -> bool:
            if re.search(NEGATION, lines[idx]):
                return True
            for j in range(idx - 1, -1, -1):
                if lines[j].startswith("#"):
                    return bool(re.search(NEGATION, lines[j]))
            return False

        for tag, rules, sink in (("FAIL", FAIL_RULES, fails), ("WARN", WARN_RULES, warns)):
            for name, pat in rules:
                for m in re.finditer(pat, text):
                    line = text.count("\n", 0, m.start()) + 1
                    if name in NEGATABLE and in_negation_context(line - 1):
                        continue
                    sink.append(f"[{tag}] {p.name}:{line} {name} → {m.group(0)!r}")

        if "参考资料" not in text:
            warns.append(f"[WARN] {p.name} 缺少「参考资料」节")
        for label, keys in STRUCTURE.items():
            if any(k in text for k in keys):
                continue
            if label in STRUCTURE_EXEMPT.get(p.name[:3], set()):
                continue
            warns.append(f"[WARN] {p.name} 骨架缺「{label}」")
        n_chars = len(text)
        if n_chars < 9000:
            warns.append(f"[WARN] {p.name} 篇幅偏短：{n_chars} 字符")
        if "教学模拟案例" not in text and re.search(r"bad\s*case|案例|复盘", text):
            warns.append(f"[WARN] {p.name} 含案例但未标【教学模拟案例】")

        for m in re.finditer(r"code/([\w.-]+)", text):
            if m.group(1) not in CODE_WHITELIST:
                line = text.count("\n", 0, m.start()) + 1
                fails.append(f"[FAIL] {p.name}:{line} 引用白名单外的脚本 code/{m.group(1)}")

        if p.name.startswith(("17--", "19--")):
            missing = [g for g in GATE_MARKERS if g not in text]
            if missing:
                warns.append(f"[WARN] {p.name} 门禁表缺少基准标记：{missing}")
    return fails, warns


def check_code() -> list[str]:
    errs = []
    code_dir = ROOT / "code"
    if not code_dir.is_dir():
        return ["[FAIL] 缺少 code/ 目录"]
    for name in sorted(CODE_WHITELIST - {"README.md", "requirements.txt"}):
        if not (code_dir / name).exists():
            errs.append(f"[FAIL] code/{name} 不存在")
    for py in sorted(code_dir.glob("*.py")):
        r = subprocess.run([sys.executable, "-m", "py_compile", str(py)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            errs.append(f"[FAIL] code/{py.name} 语法错误：{r.stderr.strip().splitlines()[-1:]}")
    return errs


def probe_urls() -> list[str]:
    warns = []
    urls = set()
    for p in iter_docs():
        for m in re.finditer(r"\]\((https?://[^)\s]+)\)", p.read_text(encoding="utf-8")):
            urls.add(m.group(1))
    print(f"探活 {len(urls)} 个链接 ...")
    for u in sorted(urls):
        try:
            r = subprocess.run(["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}",
                                "--max-time", "45", "-L", "-A", "Mozilla/5.0", u],
                               capture_output=True, text=True)
            code = r.stdout.strip()
        except Exception as exc:  # noqa: BLE001
            warns.append(f"[WARN] 链接探测失败 {u}: {exc}")
            continue
        if code not in {"200", "301", "302", "403"}:
            warns.append(f"[WARN] 链接不可达 {code} {u}")
    return warns


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true", help="额外做 URL 探活")
    args = ap.parse_args()

    fails, warns = check_docs()
    fails += check_code()
    if args.probe:
        warns += probe_urls()

    for line in fails:
        print(line)
    for line in warns:
        print(line)
    print(f"\n文档 {len(list(iter_docs()))} 篇｜FAIL {len(fails)}｜WARN {len(warns)}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
