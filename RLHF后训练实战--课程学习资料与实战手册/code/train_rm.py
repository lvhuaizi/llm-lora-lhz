# -*- coding: utf-8 -*-
"""code/train_rm.py —— 奖励模型（RM）最小可运行脚本，基于 TRL RewardTrainer。

损失（Bradley-Terry，04 篇）：
    L = -E[ log σ( r_θ(x, y⁺) − r_θ(x, y⁻) ) ]
BT 模型整体加常数不变（欠定），所以用 ``center_rewards_coefficient=1e-2``
把分数拉回零均值（arXiv:2312.09244）。

模型：AutoModelForSequenceClassification(num_labels=1)，输出标量奖励。

数据格式：显式 prompt 的会话式偏好数据
    {"prompt": [{"role": "user", "content": "..."}],
     "chosen": [{"role": "assistant", "content": "..."}],
     "rejected": [{"role": "assistant", "content": "..."}]}

用法：
    python code/train_rm.py --model_name_or_path Qwen/Qwen2.5-0.5B-Instruct --output_dir out-rm
    python code/train_rm.py --dry_run
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common as C  # noqa: E402

C.ensure_utf8_stdout()  # 让 --help 与日志里的中文在 Windows 控制台也能正确显示


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="TRL RewardTrainer 最小示例：num_labels=1 序列分类 + center_rewards_coefficient",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model_name_or_path", default="Qwen/Qwen2.5-0.5B-Instruct", help="RM 基座（一般是 SFT 后的检查点）")
    p.add_argument("--dataset_name", default=None, help="HF 偏好数据集名；缺省用内置 toy 偏好数据")
    p.add_argument("--dataset_split", default="train", help="数据集切分名")
    p.add_argument("--output_dir", default="out-rm", help="输出目录")
    p.add_argument("--max_length", type=int, default=1024, help="RewardConfig.max_length")
    p.add_argument("--learning_rate", type=float, default=None,
                   help="学习率；缺省时全参 1e-5、LoRA 1e-4（基准表第四节口径）")
    p.add_argument("--num_train_epochs", type=float, default=1.0)
    p.add_argument("--max_steps", type=int, default=-1, help=">0 时覆盖 num_train_epochs")
    p.add_argument("--per_device_train_batch_size", type=int, default=4)
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p.add_argument("--center_rewards_coefficient", type=float, default=1e-2,
                   help="零均值正则系数，官方推荐 1e-2；设 0 可关闭")
    p.add_argument("--use_lora", action="store_true", help="启用 peft LoRA")
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=None, help="缺省 = 2 * lora_r")
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry_run", action="store_true",
                   help="离线冒烟：现场构造极小随机序列分类模型 + 内置 toy 偏好数据，CPU 跑 2 步")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    C.set_seed(args.seed)

    from trl import RewardConfig, RewardTrainer

    if args.dry_run:
        tokenizer = C.build_toy_tokenizer()
        model = C.build_tiny_reward_model(tokenizer, hidden_size=64, num_layers=2)
        train_dataset = C.build_toy_pref_dataset()
        max_length = min(args.max_length, 128)
        batch_size = min(args.per_device_train_batch_size, 2)
        max_steps = 2 if args.max_steps <= 0 else args.max_steps
        output_dir = os.path.join(args.output_dir, "dry_run")
        use_cpu, bf16 = True, False
        print("[dry_run] 使用现场构造的极小随机序列分类模型（不下载权重），CPU 跑 %d 步" % max_steps)
    else:
        from datasets import load_dataset
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        # RM 必须是 num_labels=1 的序列分类头，输出标量奖励
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name_or_path, num_labels=1
        )
        model.config.pad_token_id = tokenizer.pad_token_id
        if args.dataset_name:
            train_dataset = load_dataset(args.dataset_name, split=args.dataset_split)
        else:
            print("[data] 未指定 --dataset_name，使用内置 toy 偏好数据（12 条）")
            train_dataset = C.build_toy_pref_dataset()
        max_length = args.max_length
        batch_size = args.per_device_train_batch_size
        max_steps = args.max_steps
        output_dir = args.output_dir
        use_cpu, bf16 = False, args.bf16

    if args.learning_rate is not None:
        lr = args.learning_rate
    else:
        lr = 1e-4 if args.use_lora else 1e-5

    peft_config = None
    if args.use_lora:
        alpha = args.lora_alpha if args.lora_alpha is not None else 2 * args.lora_r
        peft_config = C.build_lora_config(r=args.lora_r, alpha=alpha, dropout=args.lora_dropout)

    rm_args = RewardConfig(
        output_dir=output_dir,
        max_length=max_length,
        center_rewards_coefficient=args.center_rewards_coefficient,
        learning_rate=lr,
        num_train_epochs=args.num_train_epochs,
        max_steps=max_steps,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        logging_steps=1,
        save_strategy="no" if args.dry_run else "steps",
        save_steps=200,
        report_to=[],
        bf16=bf16,
        use_cpu=use_cpu,
        seed=args.seed,
        lr_scheduler_type="cosine",
    )

    trainer = RewardTrainer(
        model=model,
        args=rm_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    result = trainer.train()
    print("[done] train_loss=%.4f runtime=%.1fs" % (result.training_loss, result.metrics.get("train_runtime", 0.0)))

    if not args.dry_run:
        trainer.save_model(output_dir)
        tokenizer.save_pretrained(output_dir)
        print("[save] 已保存到 %s" % output_dir)


if __name__ == "__main__":
    main()
