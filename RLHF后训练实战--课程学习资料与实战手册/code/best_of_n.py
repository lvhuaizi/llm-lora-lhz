# -*- coding: utf-8 -*-
"""code/best_of_n.py —— 拒绝采样 / Best-of-N 合成 RFT 数据（05 篇流程，13 篇蒸馏/合成的数据入口）。

流程（对应 05 篇伪代码）：
    1. 每个 prompt 采样 K 条回答
    2. 打分（奖励模型或内置规则打分器）
    3. **先按分数降序排序，再截断取 Top-N**（顺序错了会把低分样本留在训练集里）
    4. 相似度 > 阈值（默认 0.9）的候选去重
    5. 写出 RFT 数据 jsonl（会话式 prompt-completion，可直接喂 code/train_sft.py）

BoN 的代价（05 篇）：KL(BoN_K‖π) ≈ log K − (K−1)/K（独立同分布假设下），
K 越大偏离基座越远，所以轮数默认 2、上限 3。

去重阈值方向：阈值越**低**去重越狠（「收紧去重」= 降低阈值）。

用法：
    python code/best_of_n.py --model_name_or_path out-sft --k 4 --top_n 2 \
        --output rft.jsonl --reward_model out-rm
    python code/best_of_n.py --dry_run
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common as C  # noqa: E402

C.ensure_utf8_stdout()  # 让 --help 与日志里的中文在 Windows 控制台也能正确显示

MAX_ROUNDS = 3   # 轮数上限（基准口径：默认 2，上限 3）


def text_similarity(a: str, b: str) -> float:
    """字符级相似度（0~1）。中文没有空格分词，字符级 ratio 更稳。"""
    return difflib.SequenceMatcher(None, a, b).ratio()


@torch.no_grad()
def sample_completions(model, tokenizer, prompt_texts, k, args, device) -> list[str]:
    """每个 prompt 采样 k 条回答，返回按 prompt 分组（repeat_interleave 顺序）的文本列表。"""
    model.eval()
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        enc = tokenizer(
            prompt_texts, return_tensors="pt", padding=True, truncation=True,
            max_length=args.max_prompt_length,
        )
    finally:
        tokenizer.padding_side = prev_side

    prompt_ids = enc["input_ids"].to(device)        # [B, P]
    prompt_attn = enc["attention_mask"].to(device)  # [B, P]
    prompt_len = prompt_ids.shape[1]

    gen = model.generate(
        input_ids=prompt_ids,
        attention_mask=prompt_attn,
        do_sample=True,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        num_return_sequences=k,          # 展开顺序是 repeat_interleave：p0×k, p1×k, ...
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )                                       # [B*k, P+R]
    resp = gen[:, prompt_len:]             # [B*k, R]
    return tokenizer.batch_decode(resp, skip_special_tokens=True)


def select_top_n(candidates, scores, top_n, sim_threshold):
    """先按分数降序排序，再取 Top-N，最后按相似度阈值去重。

    Args:
        candidates:    list[str]  该 prompt 的全部候选回答。
        scores:        list[float] 与 candidates 等长。
        top_n:         最多保留几条。
        sim_threshold: 相似度 > 该阈值的候选视为重复，丢弃。

    Returns:
        (kept, dropped_by_dedup)：kept 为 [(text, score)]，已按分数降序。
    """
    if len(candidates) != len(scores):
        raise ValueError(f"select_top_n: candidates({len(candidates)}) 与 scores({len(scores)}) 长度不一致")
    # 关键：先排序再截断（稳定排序，分数相同保持采样顺序）
    order = sorted(range(len(candidates)), key=lambda i: -scores[i])
    kept: list[tuple[str, float]] = []
    dropped = 0
    for i in order:
        if len(kept) >= top_n:
            break
        text = candidates[i]
        if any(text_similarity(text, prev) > sim_threshold for prev, _ in kept):
            dropped += 1
            continue
        kept.append((text, scores[i]))
    return kept, dropped


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="拒绝采样 Best-of-N：采样 K 条 → 打分 → 降序取 Top-N → 相似度去重 → RFT jsonl",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model_name_or_path", default="Qwen/Qwen2.5-0.5B-Instruct", help="采样用的策略（一般是 SFT 检查点）")
    p.add_argument("--reward_model", default=None,
                   help="奖励模型路径（num_labels=1 序列分类）；缺省用内置规则打分器")
    p.add_argument("--dataset_name", default=None, help="HF 数据集名（需含 prompt 列）；缺省用内置 toy 算术题")
    p.add_argument("--dataset_split", default="train")
    p.add_argument("--output", default="out-bon/rft.jsonl", help="RFT 数据输出路径（jsonl）")
    p.add_argument("--k", type=int, default=4, help="每个 prompt 采样条数，基准口径 4~8")
    p.add_argument("--top_n", type=int, default=2, help="每个 prompt 保留条数（先降序排序再截断）")
    p.add_argument("--sim_threshold", type=float, default=0.9,
                   help="去重相似度阈值，默认 0.9；调低 = 收紧去重")
    p.add_argument("--rounds", type=int, default=2, help="采样轮数，默认 2，上限 3")
    p.add_argument("--max_prompt_length", type=int, default=256)
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=1.0, help="基准口径统一 1.0")
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--batch_size", type=int, default=4, help="每批处理的 prompt 数")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry_run", action="store_true",
                   help="离线冒烟：现场构造极小随机模型 + 内置 toy 算术题，CPU 跑一遍并写出 jsonl")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    C.set_seed(args.seed)
    device = torch.device("cpu" if args.dry_run else ("cuda" if torch.cuda.is_available() else "cpu"))

    if not (1 <= args.rounds <= MAX_ROUNDS):
        raise ValueError(f"--rounds 必须在 1~{MAX_ROUNDS} 之间（基准口径：默认 2，上限 3），收到 {args.rounds}")
    if args.top_n < 1 or args.k < 1:
        raise ValueError(f"--k 与 --top_n 必须为正整数，收到 k={args.k} top_n={args.top_n}")
    if args.top_n > args.k:
        raise ValueError(f"--top_n({args.top_n}) 不能大于 --k({args.k})")

    if args.dry_run:
        tokenizer = C.build_toy_tokenizer()
        model = C.build_tiny_causal_lm(tokenizer, hidden_size=64, num_layers=2).to(device)
        dataset = C.build_toy_prompt_dataset()
        args.k = min(args.k, 2)
        args.top_n = min(args.top_n, args.k)
        args.rounds = min(args.rounds, 2)
        args.max_new_tokens = min(args.max_new_tokens, 16)
        args.batch_size = min(args.batch_size, 2)
        output_path = os.path.join(os.path.dirname(args.output) or ".", "dry_run", os.path.basename(args.output))
        print("[dry_run] 现场构造极小随机模型（不下载权重），CPU 冒烟")
    else:
        from datasets import load_dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path).to(device)
        model.config.pad_token_id = tokenizer.pad_token_id
        if args.dataset_name:
            dataset = load_dataset(args.dataset_name, split=args.dataset_split)
        else:
            print("[data] 未指定 --dataset_name，使用内置 toy 算术题（12 条，含 answer 列）")
            dataset = C.build_toy_prompt_dataset()
        output_path = args.output

    scorer = None
    if args.reward_model and not args.dry_run:
        scorer = C.RewardModelScorer(args.reward_model, device=str(device))
    elif not args.dry_run:
        print("[reward] 未指定 --reward_model，使用内置规则打分器（准确奖励 + 0.2×格式奖励）")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    n_rows = len(dataset)
    records = []
    total_candidates = 0
    total_dedup_dropped = 0

    for start in range(0, n_rows, args.batch_size):
        rows = [dataset[i] for i in range(start, min(start + args.batch_size, n_rows))]
        prompt_msgs = [r["prompt"] for r in rows]
        golds = [r.get("answer") for r in rows]
        prompt_texts = [
            tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for m in prompt_msgs
        ]

        # 多轮采样：轮与轮之间若不插入训练，就等价于扩大候选池；
        # 若插入训练，把 --model_name_or_path 指向上一轮产物即可。
        pool_texts: list[list[str]] = [[] for _ in rows]
        pool_scores: list[list[float]] = [[] for _ in rows]
        for rnd in range(args.rounds):
            sampled = sample_completions(model, tokenizer, prompt_texts, args.k, args, device)
            # generate 用 repeat_interleave 展开：第 i 个 prompt 的候选是 [i*k, (i+1)*k)
            for i, row in enumerate(rows):
                cands = sampled[i * args.k : (i + 1) * args.k]
                if scorer is not None:
                    scores = scorer.score([prompt_texts[i]] * len(cands), cands)
                else:
                    scores = [C.rule_score(t, golds[i]) for t in cands]
                pool_texts[i].extend(cands)
                pool_scores[i].extend(scores)

        for i, row in enumerate(rows):
            total_candidates += len(pool_texts[i])
            kept, dropped = select_top_n(pool_texts[i], pool_scores[i], args.top_n, args.sim_threshold)
            total_dedup_dropped += dropped
            prompt_sha = C.sha256_text(json.dumps(row["prompt"], ensure_ascii=False, sort_keys=True))
            for text, score in kept:
                records.append(
                    {
                        "prompt": row["prompt"],
                        "completion": [{"role": "assistant", "content": text}],
                        "score": round(float(score), 6),
                        "round": args.rounds,
                        "prompt_sha256": prompt_sha,
                    }
                )

    with open(output_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    kept_texts = [r["completion"][0]["content"] for r in records]
    print("[bon] prompts=%d rounds=%d k=%d top_n=%d 候选总数=%d 去重丢弃=%d 写出=%d"
          % (n_rows, args.rounds, args.k, args.top_n, total_candidates, total_dedup_dropped, len(records)))
    print("[bon] 输出=%s  distinct-4=%.3f  平均分=%.4f"
          % (output_path, C.distinct_ngrams(kept_texts, n=4),
             sum(r["score"] for r in records) / max(len(records), 1)))

    if args.dry_run:
        # 随机模型打分方差很小，直接验证「降序排序后截断 + 相似度去重」这条关键逻辑
        demo_cands = ["答案是 47", "答案是 47。", "我觉得是 50", "答案是 46"]
        demo_scores = [1.2, 1.2, 0.0, 1.0]
        kept, dropped = select_top_n(demo_cands, demo_scores, top_n=2, sim_threshold=0.9)
        print("[self_check] select_top_n（阈值 0.9）：")
        for text, score in kept:
            print("    keep score=%.2f  text=%s" % (score, text))
        print("    去重丢弃 %d 条（期望：'答案是 47。' 与 '答案是 47' 相似度 >0.9 被丢弃，"
              "剩下的按分数降序补位）" % dropped)


if __name__ == "__main__":
    main()
