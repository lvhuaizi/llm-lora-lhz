# -*- coding: utf-8 -*-
"""code/train_dpo.py —— 直接偏好优化（DPO）最小可运行脚本，基于 TRL DPOTrainer。

损失（07 篇，sigmoid 形式）：
    L = -E[ log σ( β·(logπθ(y⁺|x) − logπref(y⁺|x)) − β·(logπθ(y⁻|x) − logπref(y⁻|x)) ) ]
β 越大越保守（官方 help 原文：Higher β means less deviation from the reference model）。
注意：**DPO 的 β 与 PPO 的 KL 系数 β 是两个不同超参**（18 篇符号表必须区分）。

数据格式：显式 prompt 的会话式偏好数据（prompt / chosen / rejected）。

用法：
    python code/train_dpo.py --model_name_or_path out-sft --output_dir out-dpo --beta 0.1
    python code/train_dpo.py --dry_run
"""

from __future__ import annotations

import argparse
import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common as C  # noqa: E402

C.ensure_utf8_stdout()  # 让 --help 与日志里的中文在 Windows 控制台也能正确显示

# TRL v1.19 DPOTrainer 实际支持的 loss_type（已对安装包源码核实）
DPO_LOSS_TYPES = [
    "sigmoid", "hinge", "ipo", "exo_pair", "nca_pair", "robust", "bco_pair",
    "sppo_hard", "aot", "aot_unpaired", "apo_zero", "apo_down", "discopop",
    "sft", "sigmoid_norm", "udpo",
]


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="TRL DPOTrainer 最小示例：beta 默认 0.1，loss_type 为列表",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model_name_or_path", default="Qwen/Qwen2.5-0.5B-Instruct", help="策略初始化权重（一般是 SFT 检查点）")
    p.add_argument("--ref_model_name_or_path", default=None,
                   help="参考模型；缺省时由 TRL 从 --model_name_or_path 复制一份冻结副本")
    p.add_argument("--dataset_name", default=None, help="HF 偏好数据集名；缺省用内置 toy 偏好数据")
    p.add_argument("--dataset_split", default="train", help="数据集切分名")
    p.add_argument("--output_dir", default="out-dpo", help="输出目录")
    p.add_argument("--beta", type=float, default=0.1, help="DPO β，基准口径默认 0.1（可扫 0.05/0.1/0.3）")
    p.add_argument("--loss_type", nargs="+", default=["sigmoid"], choices=DPO_LOSS_TYPES,
                   help="DPOConfig.loss_type 是列表；多个值会按 loss_weights 加权")
    p.add_argument("--loss_weights", nargs="+", type=float, default=None, help="与 --loss_type 一一对应")
    p.add_argument("--precompute_ref_log_probs", action="store_true",
                   help="预先算好参考模型 logp（固定数据集上的离线技巧；PPO 每步新序列，无法预缓存）")
    p.add_argument("--max_length", type=int, default=1024, help="DPOConfig.max_length")
    p.add_argument("--truncation_mode", default="keep_start", choices=["keep_start", "keep_end"],
                   help="截断策略，官方默认 keep_start")
    p.add_argument("--learning_rate", type=float, default=None,
                   help="学习率；缺省时全参 5e-7、LoRA 5e-5（基准表第四节口径）")
    p.add_argument("--num_train_epochs", type=float, default=1.0, help="基准口径 epoch 1，最多 2")
    p.add_argument("--max_steps", type=int, default=-1, help=">0 时覆盖 num_train_epochs")
    p.add_argument("--per_device_train_batch_size", type=int, default=4)
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p.add_argument("--use_lora", action="store_true",
                   help="启用 peft LoRA；此时 TRL 用「关闭 adapter 的基座」当参考模型，省一份显存")
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=None, help="缺省 = 2 * lora_r")
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry_run", action="store_true",
                   help="离线冒烟：现场构造极小随机模型 + 内置 toy 偏好数据，CPU 跑 2 步")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    C.set_seed(args.seed)

    from trl import DPOConfig, DPOTrainer

    if args.loss_weights is not None and len(args.loss_weights) != len(args.loss_type):
        raise ValueError("--loss_weights 的个数必须与 --loss_type 一致")

    ref_model = None
    if args.dry_run:
        tokenizer = C.build_toy_tokenizer()
        model = C.build_tiny_causal_lm(tokenizer, hidden_size=64, num_layers=2)
        train_dataset = C.build_toy_pref_dataset()
        max_length = min(args.max_length, 128)
        batch_size = min(args.per_device_train_batch_size, 2)
        max_steps = 2 if args.max_steps <= 0 else args.max_steps
        output_dir = os.path.join(args.output_dir, "dry_run")
        use_cpu, bf16 = True, False
        print("[dry_run] 使用现场构造的极小随机模型（不下载权重），CPU 跑 %d 步" % max_steps)
    else:
        from datasets import load_dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path)
        model.config.pad_token_id = tokenizer.pad_token_id
        if args.ref_model_name_or_path:
            ref_model = AutoModelForCausalLM.from_pretrained(args.ref_model_name_or_path)
            ref_model.config.pad_token_id = tokenizer.pad_token_id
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
        lr = 5e-5 if args.use_lora else 5e-7

    peft_config = None
    if args.use_lora:
        alpha = args.lora_alpha if args.lora_alpha is not None else 2 * args.lora_r
        peft_config = C.build_lora_config(r=args.lora_r, alpha=alpha, dropout=args.lora_dropout)

    # 参考模型：TRL 在「非 PEFT 且未预缓存 ref logp」时会用 model.config 里的 _name_or_path
    # 去 hub 重新加载一份。dry_run 的模型是 from_config 现场造的，没有 _name_or_path，
    # 所以这里显式给一份冻结副本，避免触发联网下载。
    if ref_model is None and not args.use_lora and not args.precompute_ref_log_probs:
        if args.dry_run:
            ref_model = copy.deepcopy(model)
            ref_model.eval()
            for p_ in ref_model.parameters():
                p_.requires_grad_(False)

    dpo_args = DPOConfig(
        output_dir=output_dir,
        beta=args.beta,
        loss_type=args.loss_type,                    # 列表，例如 ["sigmoid"]
        loss_weights=args.loss_weights,
        precompute_ref_log_probs=args.precompute_ref_log_probs,
        max_length=max_length,
        truncation_mode=args.truncation_mode,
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

    trainer = DPOTrainer(
        model=model,
        ref_model=ref_model,
        args=dpo_args,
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
