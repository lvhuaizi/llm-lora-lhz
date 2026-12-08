# -*- coding: utf-8 -*-
"""code/train_grpo.py —— GRPO / RLVR 最小可运行脚本，基于 TRL GRPOTrainer。

reward 函数是**判题器**（09 篇 RLVR 口径）：数学答案规则匹配（准确奖励）+ 格式奖励。
可验证奖励不依赖奖励模型，所以不会奖励黑客；但判题器本身必须收紧（沙箱/超时/多重集比较）。

reward 函数签名遵循 `_API核实.md` 第 4 节：
    prompts, completions, completion_ids, trainer_state, **kwargs -> list[float]
数据集里除 prompt 外的列（本例为 ``answer``）会作为关键字参数传入。

关键配置口径（Dr.GRPO / DAPO）：
- ``loss_type`` 默认 ``dapo``（按全局累积 batch 的活跃 token 数归一化，去长度偏置）；
  ``grpo`` 按序列长度归一化，有长度偏置，不推荐；``dr_grpo`` 按全局常数归一化。
- ``scale_rewards`` 默认 ``none``：Dr.GRPO 建议不做 std 缩放，
  **除以 std 会引入题目难度偏置**（这正是 09 篇必须纠正的错误断言）。
- ``beta`` 默认 0.0 时不加载参考模型；>0 时逐 token k3 KL 进 loss。

用法：
    python code/train_grpo.py --model_name_or_path out-sft --output_dir out-grpo \
        --num_generations 8 --beta 0.02 --loss_type dapo --scale_rewards none
    python code/train_grpo.py --dry_run
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common as C  # noqa: E402

C.ensure_utf8_stdout()  # 让 --help 与日志里的中文在 Windows 控制台也能正确显示
from common import completion_to_text, format_score, judge_answer  # noqa: E402

# TRL v1.19 GRPOConfig 支持的 loss_type / scale_rewards（已对安装包源码核实）
GRPO_LOSS_TYPES = ["grpo", "dr_grpo", "dapo", "bnpo", "cispo", "sapo", "luspo", "vespo"]
GRPO_SCALE_REWARDS = ["group", "batch", "none"]


def make_judge_reward(format_weight: float):
    """构造符合 TRL 规范的 reward 函数：准确奖励 + format_weight × 格式奖励。

    判题器本体（规则匹配 + 格式匹配）复用 code/common.py 的 judge_answer / format_score。
    """

    def judge_reward(prompts, completions, completion_ids=None, trainer_state=None, answer=None, **kwargs):
        # answer 是数据集的 answer 列，TRL 会按 batch 展开成 list
        if answer is None:
            golds = [None] * len(completions)
        elif isinstance(answer, list):
            golds = answer
        else:
            golds = [answer] * len(completions)
        if len(golds) != len(completions):
            raise ValueError(
                f"judge_reward: answer 列长度 {len(golds)} 与 completions 长度 {len(completions)} 不一致"
            )

        rewards: list[float] = []
        for comp, gold in zip(completions, golds):
            text = completion_to_text(comp)
            acc = judge_answer(text, gold)
            fmt = format_score(text)
            rewards.append(float(acc + format_weight * fmt))
        return rewards

    return judge_reward


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="TRL GRPOTrainer 最小示例：判题器奖励 + dapo loss + Dr.GRPO 口径不缩放奖励",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model_name_or_path", default="Qwen/Qwen2.5-0.5B-Instruct", help="策略初始化权重（一般是 SFT 检查点）")
    p.add_argument("--dataset_name", default=None, help="HF 数据集名（需含 prompt 与 answer 列）；缺省用内置 toy 算术题")
    p.add_argument("--dataset_split", default="train")
    p.add_argument("--output_dir", default="out-grpo")
    p.add_argument("--num_generations", type=int, default=8, help="每个 prompt 采样 K 条，基准口径 K=8~16")
    p.add_argument("--max_completion_length", type=int, default=512, help="GRPOConfig.max_completion_length")
    p.add_argument("--beta", type=float, default=0.02,
                   help="KL 系数 β，基准口径 0.01~0.04（k3，逐 token 进 loss）；设 0.0 则不加载参考模型")
    p.add_argument("--loss_type", default="dapo", choices=GRPO_LOSS_TYPES, help="默认 dapo；grpo 有长度偏置，不推荐")
    p.add_argument("--scale_rewards", default="none", choices=GRPO_SCALE_REWARDS,
                   help="默认 none（Dr.GRPO 口径）；group=组内除以 std，会引入题目难度偏置")
    p.add_argument("--format_weight", type=float, default=0.2, help="格式奖励在判题器里的权重")
    p.add_argument("--mask_truncated_completions", action="store_true",
                   help="DAPO 建议开启：被截断的 completion 不计入奖励，避免误罚")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--learning_rate", type=float, default=None,
                   help="学习率；缺省时全参 1e-6、LoRA 1e-5（基准表第四节口径）")
    p.add_argument("--num_train_epochs", type=float, default=1.0)
    p.add_argument("--max_steps", type=int, default=-1, help=">0 时覆盖 num_train_epochs")
    p.add_argument("--per_device_train_batch_size", type=int, default=8)
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p.add_argument("--use_lora", action="store_true", help="启用 peft LoRA（此时不需要额外的参考模型）")
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=None, help="缺省 = 2 * lora_r")
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry_run", action="store_true",
                   help="离线冒烟：现场构造极小随机模型 + 内置 toy 算术题，CPU 跑 2 步")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    C.set_seed(args.seed)

    from trl import GRPOConfig, GRPOTrainer

    if args.dry_run:
        tokenizer = C.build_toy_tokenizer()
        model = C.build_tiny_causal_lm(tokenizer, hidden_size=64, num_layers=2)
        train_dataset = C.build_toy_prompt_dataset()
        num_generations = 2
        max_completion_length = min(args.max_completion_length, 32)
        max_steps = 2 if args.max_steps <= 0 else args.max_steps
        batch_size = max(num_generations, min(args.per_device_train_batch_size, num_generations))
        grad_accum = 1
        output_dir = os.path.join(args.output_dir, "dry_run")
        use_cpu, bf16 = True, False
        # beta > 0 时 TRL 会用 model.config._name_or_path 重新加载一份参考模型；
        # from_config 出来的模型没有 _name_or_path，这里先落盘再指过去，保证离线可跑。
        init_dir = os.path.join(output_dir, "init")
        model.save_pretrained(init_dir)
        model.config._name_or_path = init_dir
        print("[dry_run] 使用现场构造的极小随机模型（不下载权重），CPU 跑 %d 步，K=%d"
              % (max_steps, num_generations))
    else:
        from datasets import load_dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path)
        model.config.pad_token_id = tokenizer.pad_token_id
        if args.dataset_name:
            train_dataset = load_dataset(args.dataset_name, split=args.dataset_split)
        else:
            print("[data] 未指定 --dataset_name，使用内置 toy 算术题（12 条，含 answer 列）")
            train_dataset = C.build_toy_prompt_dataset()
        num_generations = args.num_generations
        max_completion_length = args.max_completion_length
        max_steps = args.max_steps
        batch_size = args.per_device_train_batch_size
        grad_accum = args.gradient_accumulation_steps
        output_dir = args.output_dir
        use_cpu, bf16 = False, args.bf16

    # 有效 batch 必须能被 num_generations 整除（TRL 的硬约束）
    effective_batch = batch_size * grad_accum
    if effective_batch % num_generations != 0:
        raise ValueError(
            f"有效 batch（per_device_train_batch_size × gradient_accumulation_steps = {effective_batch}）"
            f"必须能被 num_generations={num_generations} 整除"
        )

    if args.learning_rate is not None:
        lr = args.learning_rate
    else:
        lr = 1e-5 if args.use_lora else 1e-6

    peft_config = None
    if args.use_lora:
        alpha = args.lora_alpha if args.lora_alpha is not None else 2 * args.lora_r
        peft_config = C.build_lora_config(r=args.lora_r, alpha=alpha, dropout=args.lora_dropout)

    grpo_args = GRPOConfig(
        output_dir=output_dir,
        num_generations=num_generations,
        max_completion_length=max_completion_length,
        beta=args.beta,
        loss_type=args.loss_type,
        scale_rewards=args.scale_rewards,
        mask_truncated_completions=args.mask_truncated_completions,
        temperature=args.temperature,
        top_p=args.top_p,
        learning_rate=lr,
        num_train_epochs=args.num_train_epochs,
        max_steps=max_steps,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        logging_steps=1,
        save_strategy="no" if args.dry_run else "steps",
        save_steps=200,
        report_to=[],
        bf16=bf16,
        use_cpu=use_cpu,
        seed=args.seed,
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=make_judge_reward(args.format_weight),
        args=grpo_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    result = trainer.train()
    print("[done] train_loss=%.4f runtime=%.1fs" % (result.training_loss, result.metrics.get("train_runtime", 0.0)))

    if args.dry_run:
        # 随机初始化的极小模型采不出可判对的答案，训练 loss 会恒为 0；
        # 这里用几条手写回答直接验证判题器逻辑（准确奖励 + 格式奖励）本身是否正确。
        demo = [
            ("答案是 \\boxed{47}", "47"),
            ("答案是 47", "47"),
            ("我觉得大概是 50", "47"),
            ("答案是 12", "47"),
        ]
        judge = make_judge_reward(args.format_weight)
        texts = [d[0] for d in demo]
        golds = [d[1] for d in demo]
        scores = judge(prompts=None, completions=texts, completion_ids=None, trainer_state=None, answer=golds)
        print("[self_check] 判题器（format_weight=%.2f）：" % args.format_weight)
        for text, gold, sc in zip(texts, golds, scores):
            print("    gold=%-4s reward=%.2f  completion=%s" % (gold, sc, text))
        print("[self_check] 期望：前两条 1.0+格式；第三条无格式标记且答错 → 0；第四条格式对但答案错 → 仅格式")

    if not args.dry_run:
        trainer.save_model(output_dir)
        tokenizer.save_pretrained(output_dir)
        print("[save] 已保存到 %s" % output_dir)


if __name__ == "__main__":
    main()
