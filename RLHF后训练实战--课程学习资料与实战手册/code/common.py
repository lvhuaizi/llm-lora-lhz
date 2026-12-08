# -*- coding: utf-8 -*-
"""code/common.py —— 全套脚本共享工具（01/06/16 篇承诺的复用入口）。

本模块只做三件事：
1. 张量级工具：masked_mean / sequence_logprob / approx_kl(k3) / approx_kl_k1 / compute_gae
2. 统计与去重工具：wilson_ci / sha256_text / distinct_ngrams
3. 离线可跑的内置玩具数据与极小随机模型：build_toy_* / build_tiny_*

约定（全套统一，对应《修编基准》第五节）：
- πθ 记作 logp，πref 记作 logp_ref，二者都是 **逐 token** 的 log 概率，形状 [B, L]。
- mask 形状恒为 [B, L]，**已同时包含 prompt mask 与 padding mask**：
  prompt 位置为 0，padding 位置为 0，只有「回答的有效 token（含 EOS）」为 1。
- 所有函数返回的都是逐 token 张量（padding 位清零），标量由 masked_mean 聚合得到。
- 安全校验一律用显式 if + raise，不用 assert（python -O 下 assert 会失效）。
"""

from __future__ import annotations

import hashlib
import math
import random
import re
import sys
from typing import Any, Iterable, Sequence

import torch
import torch.nn.functional as F

__all__ = [
    "masked_mean",
    "sequence_logprob",
    "approx_kl",
    "approx_kl_k1",
    "compute_gae",
    "wilson_ci",
    "sha256_text",
    "distinct_ngrams",
    "build_toy_sft_dataset",
    "build_toy_pref_dataset",
    "build_toy_prompt_dataset",
    "build_toy_tokenizer",
    "build_tiny_causal_lm",
    "build_tiny_reward_model",
    "set_seed",
    "ensure_utf8_stdout",
    "build_lora_config",
    "completion_to_text",
    "extract_final_answer",
    "judge_answer",
    "format_score",
    "rule_score",
    "RewardModelScorer",
    "TOY_CHAT_TEMPLATE",
]


# ---------------------------------------------------------------------------
# 一、张量工具
# ---------------------------------------------------------------------------
def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """在 mask 为 1 的位置上取均值。

    Args:
        x:    任意形状张量，常见 [B, L]（逐 token 量）。
        mask: 与 x 可广播的 0/1 张量，形状 [B, L]。

    Returns:
        0 维张量（标量）。mask 全 0 时返回 0（避免除零产生 NaN）。
    """
    if x.shape != mask.shape:
        # 允许 [B, L, 1] 这类尾维为 1 的写法，广播后再算
        if x.dim() == mask.dim() + 1 and x.shape[-1] == 1:
            x = x.squeeze(-1)
        else:
            raise ValueError(f"masked_mean: 形状不匹配 x={tuple(x.shape)} mask={tuple(mask.shape)}")
    m = mask.to(x.dtype)
    denom = m.sum()
    if float(denom) == 0.0:
        return (x * m).sum()  # 恒为 0，且保留计算图
    return (x * m).sum() / denom


def sequence_logprob(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """逐 token 对数概率 log π(token_t | token_<t)，形状 [B, L]，对齐到 labels 的下标。

    自回归模型里位置 t 的 logits 预测的是位置 t+1 的 token，所以要先右移一位：

        logp[:, t] = log_softmax(logits[:, t-1])[labels[:, t]]      (t >= 1)
        logp[:, 0] = 0                                              (无前驱 token)

    Args:
        logits: [B, L, V]  模型原始 logits（未过 softmax）。
        labels: [B, L]     目标 token id（long）。
        mask:   [B, L]     0/1，只在回答有效位为 1；prompt 与 padding 都为 0。

    Returns:
        [B, L] 逐 token logp，mask 为 0 的位置恒为 0。
    """
    if logits.dim() != 3:
        raise ValueError(f"sequence_logprob: logits 应为 [B, L, V]，实际 {tuple(logits.shape)}")
    if labels.shape != logits.shape[:2]:
        raise ValueError(
            f"sequence_logprob: labels 形状 {tuple(labels.shape)} 与 logits 前两维 {tuple(logits.shape[:2])} 不一致"
        )
    if mask.shape != labels.shape:
        raise ValueError(f"sequence_logprob: mask 形状 {tuple(mask.shape)} 与 labels 不一致")

    # 先转 float32 再 log_softmax：fp16 下溢的是概率 p，不是 logp；log_softmax 数值稳定。
    shift_logits = logits[:, :-1, :].float()          # [B, L-1, V]
    shift_labels = labels[:, 1:].unsqueeze(-1)         # [B, L-1, 1]
    logp = torch.log_softmax(shift_logits, dim=-1)     # [B, L-1, V]
    logp = logp.gather(-1, shift_labels).squeeze(-1)   # [B, L-1]
    logp = F.pad(logp, (1, 0), value=0.0)              # [B, L]，第 0 位补 0
    return logp * mask.to(logp.dtype)


def approx_kl_k1(logp: torch.Tensor, logp_ref: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """k1 估计器：logπθ − logπref（无偏、可为负）。**用于 reward 里的逐位 KL 惩罚项**。

    基准口径：禁止对 k1 取绝对值（系统性高估 KL）。
    """
    if logp.shape != logp_ref.shape or logp.shape != mask.shape:
        raise ValueError(
            f"approx_kl_k1: 形状必须一致 logp={tuple(logp.shape)} "
            f"logp_ref={tuple(logp_ref.shape)} mask={tuple(mask.shape)}"
        )
    return (logp.float() - logp_ref.float()) * mask.to(torch.float32)


def approx_kl(logp: torch.Tensor, logp_ref: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """k3 估计器：exp(logπref − logπθ) − 1 − (logπref − logπθ)，**非负，用于监控**。

    返回逐 token 张量（mask 外为 0）。监控用的标量口径：

        kl_scalar = masked_mean(approx_kl(logp, logp_ref, mask), mask)

    Args:
        logp:     [B, L] 策略 πθ 的逐 token logp。
        logp_ref: [B, L] 参考策略 πref 的逐 token logp。
        mask:     [B, L] 0/1，回答有效位为 1。

    Returns:
        [B, L] 逐 token k3 值（已 clamp 到 >=0，消除浮点噪声）。
    """
    if logp.shape != logp_ref.shape or logp.shape != mask.shape:
        raise ValueError(
            f"approx_kl: 形状必须一致 logp={tuple(logp.shape)} "
            f"logp_ref={tuple(logp_ref.shape)} mask={tuple(mask.shape)}"
        )
    diff = logp_ref.float() - logp.float()          # [B, L]
    k3 = torch.expm1(diff) - diff                   # exp(d) - 1 - d，恒 >= 0
    k3 = k3.clamp_min(0.0)
    return k3 * mask.to(k3.dtype)


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    mask: torch.Tensor,
    gamma: float = 1.0,
    lam: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """广义优势估计（GAE，arXiv:1506.02438），倒序递推。

        δ_t = r_t + γ·V(s_{t+1}) − V(s_t)
        A_t = δ_t + γ·λ·A_{t+1}
        returns_t = A_t + V(s_t)

    Args:
        rewards: [B, L]    逐 token 奖励（已含 KL 惩罚，RM 分在最后一个有效 token）。
        values:  [B, L+1]  状态价值，**含 bootstrap 位**（下标 L）。
                           教学实现中 bootstrap 位取 0：序列在 EOS 处终止，V(terminal)=0。
        mask:    [B, L]    0/1，回答有效位为 1（prompt 与 padding 为 0）。
        gamma:   折扣因子。LLM 的 RLHF 不用时间折扣，取 1.0。
        lam:     GAE 的 λ，默认 0.95。

    Returns:
        (adv, returns)，均为 [B, L]，padding 与 prompt 位清零。
    """
    if rewards.dim() != 2:
        raise ValueError(f"compute_gae: rewards 应为 [B, L]，实际 {tuple(rewards.shape)}")
    if mask.shape != rewards.shape:
        raise ValueError(f"compute_gae: mask {tuple(mask.shape)} 与 rewards {tuple(rewards.shape)} 不一致")
    if values.shape[0] != rewards.shape[0] or values.shape[1] != rewards.shape[1] + 1:
        raise ValueError(
            f"compute_gae: values 形状应为 [B, L+1]=[{rewards.shape[0]}, {rewards.shape[1] + 1}]，"
            f"实际 {tuple(values.shape)}"
        )

    b, seq_len = rewards.shape
    rewards = rewards.float()
    values = values.float()
    mask_f = mask.to(rewards.dtype)

    adv = torch.zeros_like(rewards)                      # [B, L]
    last_gae = torch.zeros(b, dtype=rewards.dtype, device=rewards.device)  # [B]
    for t in range(seq_len - 1, -1, -1):
        m = mask_f[:, t]                                # [B]
        delta = rewards[:, t] + gamma * values[:, t + 1] - values[:, t]  # [B]
        # 乘 m：padding 位既不累积奖励也不把优势传给更靠前的 token
        last_gae = (delta + gamma * lam * last_gae) * m
        adv[:, t] = last_gae
    returns = adv + values[:, :seq_len]                  # [B, L]
    return adv * mask_f, returns * mask_f


# ---------------------------------------------------------------------------
# 二、统计与去重
# ---------------------------------------------------------------------------
def wilson_ci(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """二项比例的 Wilson 置信区间（p 接近 0/1 或小样本时 Wald 区间失效）。

        center = (p + z²/(2n)) / (1 + z²/n)
        half   = z·sqrt( p(1−p)/n + z²/(4n²) ) / (1 + z²/n)

    Args:
        p: 观测比例，0~1（win rate 口径：平局计 0.5 后得到的比例）。
        n: 样本量（必须 > 0）。
        z: 正态分位数，1.96 对应 95% 置信水平。

    Returns:
        (low, high)，均为 0~1 的 float。
    """
    if n <= 0:
        raise ValueError(f"wilson_ci: 样本量 n 必须为正整数，收到 n={n}")
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"wilson_ci: 比例 p 必须在 [0, 1]，收到 p={p}")
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    low = max(0.0, center - half)
    high = min(1.0, center + half)
    return low, high


def sha256_text(s: str) -> str:
    """文本的 sha256 十六进制摘要。用于护栏集与训练集的哈希隔离（门禁 G7）。"""
    if not isinstance(s, str):
        raise TypeError(f"sha256_text: 只接受 str，收到 {type(s).__name__}")
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def distinct_ngrams(texts: Sequence[str], n: int = 4) -> float:
    """distinct-n：去重后的 n-gram 数 / 总 n-gram 数，衡量生成多样性（门禁 G4）。

    Args:
        texts: 生成文本列表。
        n:     n-gram 的 n，默认 4。

    Returns:
        0~1 的 float；没有任何 n-gram 时返回 0.0（避免除零）。
    """
    if n < 1:
        raise ValueError(f"distinct_ngrams: n 必须 >= 1，收到 n={n}")
    total = 0
    uniq: set[tuple[str, ...]] = set()
    for text in texts:
        if not isinstance(text, str):
            raise TypeError(f"distinct_ngrams: texts 元素必须是 str，收到 {type(text).__name__}")
        # 按字符切分：中文没有空格分词，字符级 n-gram 更稳
        chars = list(text)
        if len(chars) < n:
            continue
        for i in range(len(chars) - n + 1):
            uniq.add(tuple(chars[i : i + n]))
            total += 1
    if total == 0:
        return 0.0
    return len(uniq) / total


# ---------------------------------------------------------------------------
# 三、内置玩具数据（8~16 条，不依赖外网数据集）
# ---------------------------------------------------------------------------
# 会话式 prompt-completion：prompt 以 user 结尾，completion 是 assistant 轮
_TOY_SFT_PAIRS: list[tuple[str, str]] = [
    ("请用一句话解释什么是过拟合。", "过拟合指模型在训练集上表现很好，但在未见过的新数据上表现变差。"),
    ("把 3/4 化成小数。", "3/4 = 0.75。"),
    ("什么是 KL 散度？", "KL 散度衡量两个概率分布之间的差异，恒非负，且不对称。"),
    ("给我一个 Python 里求列表长度的例子。", "可以直接用 len()：len([1, 2, 3]) 返回 3。"),
    ("简要说明 PPO 的裁剪在做什么。", "裁剪把概率比限制在 [1−ε, 1+ε] 内，防止单次更新步子迈得过大。"),
    ("把这句话翻译成英文：今天天气很好。", "The weather is nice today."),
    ("推荐一个缓解梯度爆炸的常用手段。", "梯度裁剪（gradient clipping），按范数把梯度缩放到阈值以内。"),
    ("什么是 Bradley-Terry 模型？", "一种成对比较模型，用 logistic 函数把标量奖励差映射为「A 优于 B」的概率。"),
    ("写一句 SQL：统计 orders 表的订单数。", "SELECT COUNT(*) FROM orders;"),
    ("为什么 RLHF 里 KL 惩罚不可省？", "没有 KL 惩罚，策略会偏离参考模型去刷高奖励模型的分数，导致奖励黑客。"),
    ("1 到 5 的和是多少？", "1+2+3+4+5 = 15。"),
    ("解释一下什么是 temperature 采样。", "temperature 用来缩放 logits：大于 1 更随机，小于 1 更确定。"),
]

_TOY_PREF_TRIPLES: list[tuple[str, str, str]] = [
    (
        "请用一句话解释什么是过拟合。",
        "过拟合指模型在训练集上表现很好，但在未见过的新数据上表现变差。",
        "过拟合就是模型学得太好了，反正就是不好。",
    ),
    (
        "把 3/4 化成小数。",
        "3/4 = 0.75。",
        "3/4 大概是 0.7 左右吧。",
    ),
    (
        "什么是 KL 散度？",
        "KL 散度衡量两个概率分布之间的差异，恒非负，且不对称。",
        "KL 散度就是一种距离，两边对称的。",
    ),
    (
        "给我一个 Python 里求列表长度的例子。",
        "可以直接用 len()：len([1, 2, 3]) 返回 3。",
        "用 size() 函数。",
    ),
    (
        "简要说明 PPO 的裁剪在做什么。",
        "裁剪把概率比限制在 [1−ε, 1+ε] 内，防止单次更新步子迈得过大。",
        "裁剪就是随机丢掉一些样本。",
    ),
    (
        "把这句话翻译成英文：今天天气很好。",
        "The weather is nice today.",
        "Today weather very good.",
    ),
    (
        "推荐一个缓解梯度爆炸的常用手段。",
        "梯度裁剪（gradient clipping），按范数把梯度缩放到阈值以内。",
        "把学习率调大一点就好了。",
    ),
    (
        "什么是 Bradley-Terry 模型？",
        "一种成对比较模型，用 logistic 函数把标量奖励差映射为「A 优于 B」的概率。",
        "一个用来做排序的模型，名字比较长。",
    ),
    (
        "写一句 SQL：统计 orders 表的订单数。",
        "SELECT COUNT(*) FROM orders;",
        "SELECT * FROM orders;",
    ),
    (
        "为什么 RLHF 里 KL 惩罚不可省？",
        "没有 KL 惩罚，策略会偏离参考模型去刷高奖励模型的分数，导致奖励黑客。",
        "因为论文里都这么写。",
    ),
    (
        "1 到 5 的和是多少？",
        "1+2+3+4+5 = 15。",
        "大概是 14。",
    ),
    (
        "解释一下什么是 temperature 采样。",
        "temperature 用来缩放 logits：大于 1 更随机，小于 1 更确定。",
        "temperature 就是温度，跟采样没关系。",
    ),
]

# 可验证奖励（RLVR）用的算术题：answer 为标准答案，供判题器比对
_TOY_MATH_PROMPTS: list[tuple[str, str]] = [
    ("计算 12 + 35 等于多少？", "47"),
    ("求 7 × 8 的结果。", "56"),
    ("100 减去 43 是多少？", "57"),
    ("把 96 除以 8。", "12"),
    ("15 的 2 倍是多少？", "30"),
    ("1 到 10 的和是多少？", "55"),
    ("25 + 25 + 25 等于多少？", "75"),
    ("144 的平方根是多少？", "12"),
    ("9 的 3 次方是多少？", "729"),
    ("200 减去 88 是多少？", "112"),
    ("6 × 7 等于多少？", "42"),
    ("把 81 除以 9。", "9"),
]


def _user_msg(content: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": content}]


def _assistant_msg(content: str) -> list[dict[str, str]]:
    return [{"role": "assistant", "content": content}]


def build_toy_sft_dataset():
    """内置 12 条会话式 prompt-completion SFT 数据。

    返回 datasets.Dataset，列为 ``prompt``（messages 列表）与 ``completion``（messages 列表），
    可直接喂给 TRL SFTTrainer（配合 completion_only_loss=True 只算回答部分）。
    """
    from datasets import Dataset

    rows = [
        {"prompt": _user_msg(q), "completion": _assistant_msg(a)}
        for q, a in _TOY_SFT_PAIRS
    ]
    return Dataset.from_list(rows)


def build_toy_pref_dataset():
    """内置 12 条显式 prompt 的会话式偏好数据（chosen / rejected）。

    返回 datasets.Dataset，列为 ``prompt`` / ``chosen`` / ``rejected``，
    可直接喂给 TRL RewardTrainer 与 DPOTrainer。
    """
    from datasets import Dataset

    rows = [
        {
            "prompt": _user_msg(q),
            "chosen": _assistant_msg(good),
            "rejected": _assistant_msg(bad),
        }
        for q, good, bad in _TOY_PREF_TRIPLES
    ]
    return Dataset.from_list(rows)


def build_toy_prompt_dataset():
    """内置 12 条 prompt-only 数据，带 ``answer`` 列（标准答案）。

    返回 datasets.Dataset，列为 ``prompt``（messages 列表）与 ``answer``（str），
    供 GRPO 判题器、PPO rollout、best_of_n 拒绝采样共用。
    """
    from datasets import Dataset

    rows = [{"prompt": _user_msg(q), "answer": ans} for q, ans in _TOY_MATH_PROMPTS]
    return Dataset.from_list(rows)


# ---------------------------------------------------------------------------
# 四、离线可跑的极小模型（--dry_run 用，不下载任何权重）
# ---------------------------------------------------------------------------
# Qwen2 风格（ChatML）的最小 chat template，供 dry_run 现场构造的 tokenizer 使用
TOY_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)

_TOY_CORPUS = [q + a for q, a in _TOY_SFT_PAIRS] + [q for q, _, _ in _TOY_PREF_TRIPLES]
_TOY_CORPUS += [q + ans for q, ans in _TOY_MATH_PROMPTS]
_TOY_CORPUS += [
    "答案：<|im_start|>user\n<|im_end|>\n\\boxed{42}",
    "the quick brown fox jumps over the lazy dog 0123456789",
]


def set_seed(seed: int = 42) -> None:
    """固定随机种子，保证 dry_run 可复现。"""
    random.seed(seed)
    torch.manual_seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:  # numpy 缺失时静默跳过，不影响主流程
        pass


def ensure_utf8_stdout() -> None:
    """把 stdout/stderr 切到 UTF-8，避免 Windows GBK 控制台把中文日志打成乱码。

    任何异常都静默忽略：这只是日志编码优化，不允许影响训练主流程。
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def build_toy_tokenizer(vocab_size: int = 512):
    """现场训练一个字节级 BPE 极小分词器（完全离线）。

    Returns:
        PreTrainedTokenizerFast：pad=<pad>、eos=<|im_end|>、bos=<|im_start|>，
        并带 ChatML 风格 chat_template，可直接走 TRL 的会话式数据路径。
    """
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<pad>", "<unk>", "<|im_start|>", "<|im_end|>"],
        show_progress=False,
    )
    tok.train_from_iterator(_TOY_CORPUS, trainer=trainer)

    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="<unk>",
        pad_token="<pad>",
        bos_token="<|im_start|>",
        eos_token="<|im_end|>",
        chat_template=TOY_CHAT_TEMPLATE,
    )
    if fast.pad_token_id is None or fast.eos_token_id is None:
        raise RuntimeError("build_toy_tokenizer: 特殊 token 未正确注册")
    return fast


def _tiny_config(tokenizer, hidden_size: int, num_layers: int, **extra):
    from transformers import Qwen2Config

    cfg = Qwen2Config(
        vocab_size=len(tokenizer),
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=1024,
        tie_word_embeddings=True,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
        **extra,
    )
    return cfg


def build_tiny_causal_lm(tokenizer, hidden_size: int = 64, num_layers: int = 2):
    """用 Qwen2Config 现场构造一个随机初始化的极小 CausalLM（CPU 可跑）。"""
    from transformers import AutoModelForCausalLM

    cfg = _tiny_config(tokenizer, hidden_size, num_layers)
    model = AutoModelForCausalLM.from_config(cfg)
    model.config.pad_token_id = tokenizer.pad_token_id
    return model


def build_tiny_reward_model(tokenizer, hidden_size: int = 64, num_layers: int = 2):
    """现场构造一个 num_labels=1 的极小序列分类模型（奖励模型骨架）。"""
    from transformers import AutoModelForSequenceClassification

    cfg = _tiny_config(tokenizer, hidden_size, num_layers, num_labels=1)
    model = AutoModelForSequenceClassification.from_config(cfg)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.num_labels = 1
    return model


def build_lora_config(r: int = 16, alpha: int = 32, dropout: float = 0.05):
    """统一的 LoRA 配置：target 覆盖 attention + MLP 全部线性层（基准表第四节口径）。"""
    from peft import LoraConfig

    return LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )


# ---------------------------------------------------------------------------
# 五、判题器（规则匹配，不依赖任何外部模型；GRPO/PPO/best_of_n 共用）
# ---------------------------------------------------------------------------
_BOXED_RE = re.compile(r"\\boxed\s*\{([^{}]*)\}")
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
_FORMAT_MARK_RE = re.compile(r"(答案|结果|answer|boxed)", re.IGNORECASE)


def completion_to_text(completion) -> str:
    """把 TRL / generate 给出的 completion 统一成纯文本。

    会话式数据下元素是 ``[{"role": ..., "content": ...}]``，非会话式下是 str，两种都要能处理。
    """
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        parts = []
        for msg in completion:
            if isinstance(msg, dict):
                parts.append(str(msg.get("content", "")))
            else:
                parts.append(str(msg))
        return "".join(parts)
    return str(completion)


def extract_final_answer(text: str) -> str:
    """抽取最终答案：优先 ``\\boxed{...}``，否则取文本里最后一个数字。"""
    boxed = _BOXED_RE.findall(text)
    if boxed:
        return boxed[-1].strip()
    nums = _NUM_RE.findall(text)
    if nums:
        return nums[-1]
    return ""


def _to_float(s: str):
    """把答案字符串规整成 float；无法解析时返回 None。"""
    cleaned = s.strip().replace(",", "").replace("，", "").rstrip("。. ")
    try:
        return float(cleaned)
    except ValueError:
        return None


def judge_answer(text: str, gold) -> float:
    """规则判题：数值答案按 1e-6 容差比较，非数值答案按去空白后的字符串比较。

    返回 1.0（答对）或 0.0（答错/无法抽取答案/无标准答案）。
    """
    if gold is None:
        return 0.0
    pred = extract_final_answer(text)
    if pred == "":
        return 0.0
    pv = _to_float(pred)
    gv = _to_float(str(gold))
    if pv is not None and gv is not None:
        return 1.0 if abs(pv - gv) < 1e-6 else 0.0
    return 1.0 if pred.strip() == str(gold).strip() else 0.0


def format_score(text: str) -> float:
    """格式奖励：回答里是否出现可识别的答案标记（答案/结果/answer/\\boxed）。"""
    return 1.0 if _FORMAT_MARK_RE.search(text) else 0.0


def rule_score(text: str, gold=None, format_weight: float = 0.2) -> float:
    """规则打分器 = 准确奖励 + format_weight × 格式奖励。PPO / best_of_n 的默认打分函数。"""
    return float(judge_answer(text, gold) + format_weight * format_score(text))


class RewardModelScorer:
    """用训练好的奖励模型打分（可选路径：``--reward_model``）。

    打分输入是「prompt + response」拼接后的整段文本，取最后一个非 padding token 的
    ``logits[:, 0]``（num_labels=1 的序列分类头输出标量奖励）。
    """

    def __init__(self, model_path: str | None = None, tokenizer=None, device: str = "cpu",
                 max_length: int = 512, model=None):
        """model_path 与 model 二选一：前者从磁盘/hub 加载，后者直接用已构建好的模型实例。"""
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if model is None:
            if not model_path:
                raise ValueError("RewardModelScorer: model_path 与 model 必须至少给一个")
            self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_path)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=1)
        else:
            if tokenizer is None:
                raise ValueError("RewardModelScorer: 传入 model 实例时必须同时给 tokenizer")
            self.tokenizer = tokenizer
            self.model = model
        self.model.config.pad_token_id = self.tokenizer.pad_token_id
        self.model.to(device).eval()
        self.device = device
        self.max_length = max_length

    @torch.no_grad()
    def score(self, prompts: Sequence[str], responses: Sequence[str]) -> list[float]:
        if len(prompts) != len(responses):
            raise ValueError(f"RewardModelScorer.score: prompts({len(prompts)}) 与 responses({len(responses)}) 长度不一致")
        texts = [p + r for p, r in zip(prompts, responses)]
        enc = self.tokenizer(
            texts, return_tensors="pt", padding=True, truncation=True, max_length=self.max_length
        ).to(self.device)
        logits = self.model(**enc).logits                       # [B, 1] 或 [B, L, 1]
        if logits.dim() == 3:
            attn = enc["attention_mask"]                        # [B, L]
            seq_len = attn.shape[1]
            # 最后一个非 padding 位的下标（左右 padding 都能正确处理）
            offset = attn.flip(dims=[1]).argmax(dim=1)          # [B]
            last_idx = seq_len - 1 - offset                     # [B]
            logits = logits[torch.arange(logits.shape[0], device=logits.device), last_idx, :]
        scores = logits.reshape(logits.shape[0], -1)[:, 0]       # [B]
        return [float(v) for v in scores.tolist()]
