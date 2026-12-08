# -*- coding: utf-8 -*-
"""code/train_sft.py —— 指令微调（SFT）最小可运行脚本，基于 TRL SFTTrainer。

数据格式：会话式 prompt-completion，即每条样本为
    {"prompt": [{"role": "user", "content": "..."}],
     "completion": [{"role": "assistant", "content": "..."}]}
配合 ``completion_only_loss=True``，loss 只在回答部分计算（对应 03 篇「loss 只算回答部分」）。

用法：
    python code/train_sft.py --model_name_or_path Qwen/Qwen2.5-0.5B-Instruct \
        --output_dir out-sft --num_train_epochs 1
    python code/train_sft.py --dry_run        # 离线 CPU 冒烟，不下载任何权重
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
        description="TRL SFTTrainer 最小示例：会话式 prompt-completion + completion_only_loss",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model_name_or_path", default="Qwen/Qwen2.5-0.5B-Instruct", help="基座或 SFT 检查点")
    p.add_argument("--dataset_name", default=None, help="HF 数据集名；缺省用内置 toy 数据")
    p.add_argument("--dataset_split", default="train", help="数据集切分名")
    p.add_argument("--output_dir", default="out-sft", help="输出目录")
    p.add_argument("--max_length", type=int, default=1024, help="SFTConfig.max_length（截断长度）")
    p.add_argument("--learning_rate", type=float, default=None,
                   help="学习率；缺省时全参 2e-5、LoRA 2e-4（基准表第四节口径）")
    p.add_argument("--num_train_epochs", type=float, default=1.0, help="训练轮数，基准口径 1~3")
    p.add_argument("--max_steps", type=int, default=-1, help=">0 时覆盖 num_train_epochs")
    p.add_argument("--per_device_train_batch_size", type=int, default=4)
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p.add_argument("--use_lora", action="store_true", help="启用 peft LoRA（target 覆盖 attention+MLP 全部线性层）")
    p.add_argument("--lora_r", type=int, default=16, help="LoRA rank，基准口径 16~64")
    p.add_argument("--lora_alpha", type=int, default=None, help="缺省 = 2 * lora_r")
    p.add_argument("--lora_dropout", type=float, default=0.05, help="基准口径 0~0.05")
    p.add_argument("--bf16", action="store_true", help="启用 bf16 混合精度（需要支持的 GPU）")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry_run", action="store_true",
                   help="离线冒烟：现场构造极小随机模型 + 内置 toy 数据，CPU 跑 2 步")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    C.set_seed(args.seed)

    # 延迟导入：--help 在未装 trl 的机器上也能正常打印
    from trl import SFTConfig, SFTTrainer

    if args.dry_run:
        tokenizer = C.build_toy_tokenizer()
        model = C.build_tiny_causal_lm(tokenizer, hidden_size=64, num_layers=2)
        train_dataset = C.build_toy_sft_dataset()
        max_length = min(args.max_length, 128)
        batch_size = min(args.per_device_train_batch_size, 2)
        max_steps = 2 if args.max_steps <= 0 else args.max_steps
        output_dir = os.path.join(args.output_dir, "dry_run")
        use_cpu = True
        bf16 = False
        print("[dry_run] 使用现场构造的极小随机模型（不下载权重），CPU 跑 %d 步" % max_steps)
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
            print("[data] 未指定 --dataset_name，使用内置 toy 数据（12 条）")
            train_dataset = C.build_toy_sft_dataset()
        max_length = args.max_length
        batch_size = args.per_device_train_batch_size
        max_steps = args.max_steps
        output_dir = args.output_dir
        use_cpu = False
        bf16 = args.bf16

    if args.learning_rate is not None:
        lr = args.learning_rate
    else:
        lr = 2e-4 if args.use_lora else 2e-5

    peft_config = None
    if args.use_lora:
        alpha = args.lora_alpha if args.lora_alpha is not None else 2 * args.lora_r
        peft_config = C.build_lora_config(r=args.lora_r, alpha=alpha, dropout=args.lora_dropout)
        print("[lora] r=%d alpha=%d dropout=%.3f target=attention+MLP 全部线性层"
              % (args.lora_r, alpha, args.lora_dropout))

    # warmup_ratio 在 transformers v5.2 起废弃，改用绝对步数（按 3% 折算）
    if max_steps > 0:
        total_steps = max_steps
    else:
        steps_per_epoch = max(1, (len(train_dataset) + batch_size * args.gradient_accumulation_steps - 1)
                              // (batch_size * args.gradient_accumulation_steps))
        total_steps = max(1, int(steps_per_epoch * args.num_train_epochs))
    warmup_steps = max(1, int(0.03 * total_steps))

    sft_args = SFTConfig(
        output_dir=output_dir,
        max_length=max_length,
        completion_only_loss=True,          # 只对回答部分算 loss
        packing=False,                      # 教学默认不打包；packing 需要 FlashAttention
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
        warmup_steps=warmup_steps,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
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
