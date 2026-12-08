# -*- coding: utf-8 -*-
"""code/train_ppo.py —— transformers 手写最小 PPO 循环（教学实现，对应手册 06 篇公式步骤）。

**为什么不用 TRL**：现行 TRL 已移除 PPOTrainer / PPOConfig（见 _API核实.md 第 0 节）。
经典四模型 PPO 的工程实现走 veRL；本文件是不依赖任何 RL 框架的最小教学实现，
用来把 06 篇的公式一步步落到代码上。

四件套：
    policy（πθ，CausalLM + value head）  /  ref（πref，冻结）  /  reward（RM 或打分函数）  /  value（Vψ）

单步流程（注释里的 STEP 编号与 06 篇一一对应）：
    STEP 1 rollout   —— 用 πθ 采样回答，冻结图，拿到 old_logp 与 ref_logp
    STEP 2 打分      —— RM 分放在**最后一个有效 token（EOS 位）**，逐位减 β·k1 KL
    STEP 3 GAE       —— δt = rt + γV(s_{t+1}) − V(s_t)，倒序递推，values 形状 [B, L+1]
    STEP 4 clip      —— 概率比 ρt 裁剪到 [1−ε, 1+ε]，优势在 mask 内归一化
    STEP 5 更新      —— policy loss + vf_coef·value loss − ent_coef·entropy，backward + step
    STEP 6 KL 早停   —— k3 估计器监控 KL；滑动平均超阈值 → 动态 β×1.5 或早停

张量形状约定：
    seq        [B, L]     L = P(左 padding 的 prompt) + R(生成的回答)
    attn       [B, L]     真实 token 为 1
    mask       [B, L]     prompt 位与 padding 位为 0，回答有效位（含 EOS）为 1
    logp       [B, L]     逐 token log π(token_t | token_<t)，由 common.sequence_logprob 给出
    values     [B, L+1]   下标 L 为 bootstrap 位（序列在 EOS 终止，V(terminal)=0）
"""

from __future__ import annotations

import argparse
import collections
import copy
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common as C  # noqa: E402

C.ensure_utf8_stdout()  # 让 --help 与日志里的中文在 Windows 控制台也能正确显示

KL_WINDOW = 5        # 滑动平均 KL 的窗口长度
BETA_MAX = 0.5       # 动态 β 的上限，防止 β 无限膨胀
VALUE_CLIP = 0.2     # value loss 的裁剪幅度（模块常量，避免再开一个 CLI 参数）


# ---------------------------------------------------------------------------
# policy + value head
# ---------------------------------------------------------------------------
class PolicyWithValueHead(nn.Module):
    """πθ 与 Vψ 共享骨干：value head 是挂在最后一层隐状态上的 nn.Linear。

    forward 返回 (logits, values)：
        logits [B, L, V]
        values [B, L]   values[:, t] = V(「产生 token t 的那个状态」) = value_head(hidden[:, t-1])
                        之所以右移一位，是因为位置 t-1 的隐状态才是「预测 token t 之前」的状态。
    """

    def __init__(self, base):
        super().__init__()
        self.base = base
        hidden = base.config.hidden_size
        self.value_head = nn.Linear(hidden, 1, bias=False)
        nn.init.normal_(self.value_head.weight, std=hidden ** -0.5)

    def forward(self, input_ids, attention_mask, position_ids=None):
        out = self.base(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            output_hidden_states=True,
            use_cache=False,
        )
        logits = out.logits                                  # [B, L, V]
        hidden = out.hidden_states[-1]                       # [B, L, H]
        raw = self.value_head(hidden).squeeze(-1)            # [B, L]
        values = F.pad(raw[:, :-1], (1, 0), value=0.0)       # [B, L]，右移一位
        return logits, values

    def generate(self, **kwargs):
        """生成走基座（value head 不参与采样）。"""
        return self.base.generate(**kwargs)


# ---------------------------------------------------------------------------
# STEP 1 rollout
# ---------------------------------------------------------------------------
@torch.no_grad()
def rollout(policy, ref_model, tokenizer, prompt_texts, args, device):
    """采样回答并算出 old_logp / ref_logp / 回答长度。

    Returns:
        seq        [B, L]     prompt(左 padding) + response
        attn       [B, L]     真实 token 为 1
        mask       [B, L]     仅回答有效位（含 EOS）为 1
        pos_ids    [B, L]     由 attn 累加得到，和 generate 内部的位置编码保持一致
        old_logp   [B, L]     πθ 的逐 token logp
        ref_logp   [B, L]     πref 的逐 token logp
        resp_lens  [B]        每条回答的有效 token 数（含 EOS）
        responses  list[str]  解码后的回答文本（打分器用）
    """
    policy.eval()
    bsz = len(prompt_texts)
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"           # 生成必须左 padding，否则新 token 会接在 pad 之后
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

    gen = policy.generate(
        input_ids=prompt_ids,
        attention_mask=prompt_attn,
        do_sample=True,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )                                                # [B, P+R]
    resp_len_max = gen.shape[1] - prompt_len
    resp_ids = gen[:, prompt_len:]                   # [B, R]

    # 回答有效长度：第一个 EOS 之前（含 EOS）；没有 EOS 就整段算有效
    eos_id = tokenizer.eos_token_id
    is_eos = (resp_ids == eos_id)                                   # [B, R]
    has_eos = is_eos.any(dim=1)                                     # [B]
    first_eos = is_eos.float().argmax(dim=1)                        # [B]
    resp_lens = torch.where(
        has_eos, first_eos + 1, torch.full_like(first_eos, resp_len_max)
    )                                                              # [B]
    pos = torch.arange(resp_len_max, device=device).unsqueeze(0)    # [1, R]
    resp_mask = (pos < resp_lens.unsqueeze(1)).long()               # [B, R]

    seq = gen                                                        # [B, L]
    attn = torch.cat([prompt_attn, resp_mask], dim=1)                # [B, L]
    mask = torch.cat(
        [torch.zeros(bsz, prompt_len, dtype=torch.long, device=device), resp_mask], dim=1
    )                                                                # [B, L]：prompt 位清零
    pos_ids = (attn.long().cumsum(-1) - 1).clamp_min(0)              # [B, L]

    logits, _ = policy(seq, attn, pos_ids)
    old_logp = C.sequence_logprob(logits, seq, mask)                 # [B, L]

    ref_out = ref_model(input_ids=seq, attention_mask=attn, position_ids=pos_ids, use_cache=False)
    ref_logp = C.sequence_logprob(ref_out.logits, seq, mask)         # [B, L]

    responses = []
    for i in range(bsz):
        ids = resp_ids[i, : int(resp_lens[i])].tolist()
        responses.append(tokenizer.decode(ids, skip_special_tokens=True))

    policy.train()
    return seq, attn, mask, pos_ids, old_logp, ref_logp, resp_lens, responses


# ---------------------------------------------------------------------------
# STEP 2 打分 + 逐 token 奖励构造
# ---------------------------------------------------------------------------
def build_rewards(mask, old_logp, ref_logp, scores, beta):
    """逐 token 奖励：r_t = −β·(logπθ − logπref) 逐位，RM 分加在**最后一个有效 token**。

    注意：RM 分放在「最后一个有效 token（EOS 位）」，不是张量末位——padding 场景下末位是 pad。

    Args:
        mask:      [B, L]
        old_logp:  [B, L]  πθ 的逐 token logp
        ref_logp:  [B, L]  πref 的逐 token logp
        scores:    [B]     序列级 RM 分（float）
        beta:      KL 惩罚系数

    Returns:
        rewards [B, L]，mask 外恒为 0。
    """
    mask_f = mask.to(old_logp.dtype)
    k1 = C.approx_kl_k1(old_logp, ref_logp, mask)          # [B, L]，无偏、可为负
    rewards = (-beta * k1) * mask_f                        # 逐位 KL 惩罚

    lens = mask.sum(dim=1)                                  # [B]
    last_idx = lens - 1                                    # 最后一个有效 token 的下标
    if int(lens.min()) <= 0:
        raise ValueError("build_rewards: 存在空回答（mask 全 0），无法放置 RM 分")
    scores_t = torch.as_tensor(scores, dtype=rewards.dtype, device=rewards.device)  # [B]
    rewards.scatter_add_(1, last_idx.unsqueeze(1), scores_t.unsqueeze(1))
    return rewards * mask_f


# ---------------------------------------------------------------------------
# STEP 3 + 4 + 5：GAE、优势归一化、clip loss、更新
# ---------------------------------------------------------------------------
def aggregate(per_token: torch.Tensor, mask_f: torch.Tensor, aggregation: str) -> torch.Tensor:
    """损失聚合方式（基准表第四节）：

    - ``sequence``：每条序列先按自身长度归一化，再对 batch 求均值。客服/摘要类用。
    - ``token``   ：在全部有效 token 上求全局均值。长 CoT / 推理类用。
    """
    if aggregation == "sequence":
        seq_len = mask_f.sum(dim=1).clamp_min(1.0)                  # [B]
        return ((per_token * mask_f).sum(dim=1) / seq_len).mean()
    if aggregation == "token":
        return C.masked_mean(per_token, mask_f)
    raise ValueError(f"aggregate: 未知的聚合方式 {aggregation!r}，只支持 sequence / token")


def ppo_update(policy, optimizer, batch, args):
    """对同一批 rollout 做 n_epoch 轮更新，返回监控指标。"""
    seq, attn, mask, pos_ids = batch["seq"], batch["attn"], batch["mask"], batch["pos_ids"]
    old_logp, ref_logp = batch["old_logp"], batch["ref_logp"]
    adv, returns, old_values = batch["adv"], batch["returns"], batch["old_values"]
    mask_f = mask.to(torch.float32)

    stats = {}
    for _ in range(args.n_epoch):
        logits, values = policy(seq, attn, pos_ids)                  # [B,L,V], [B,L]
        new_logp = C.sequence_logprob(logits, seq, mask)             # [B, L]

        ratio = torch.exp((new_logp - old_logp) * mask_f)            # [B, L] ρt
        unclipped = ratio * adv
        clipped = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv
        pg_obj = torch.min(unclipped, clipped)                        # [B, L]
        pg_loss = -aggregate(pg_obj, mask_f, args.aggregation)

        # value loss：与 returns 对齐，mask 外不计入；带裁剪（模块常量 VALUE_CLIP）
        v_clipped = old_values + torch.clamp(values - old_values, -VALUE_CLIP, VALUE_CLIP)
        v_err = torch.max((values - returns) ** 2, (v_clipped - returns) ** 2)
        v_loss = 0.5 * aggregate(v_err, mask_f, args.aggregation)

        # entropy：与 logp 同一对齐——logits[:, t-1] 才是产生 token t 的分布
        shift_logits = logits[:, :-1, :].float()                      # [B, L-1, V]
        ent = torch.distributions.Categorical(logits=shift_logits).entropy()  # [B, L-1]
        entropy = C.masked_mean(ent, mask_f[:, 1:])

        loss = pg_loss + args.vf_coef * v_loss - args.ent_coef * entropy

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), args.max_grad_norm)
        optimizer.step()

        with torch.no_grad():
            clip_fraction = float(C.masked_mean(((ratio.detach() - 1.0).abs() > args.clip_eps).float(), mask_f))
            kl_k3 = float(C.masked_mean(C.approx_kl(new_logp.detach(), ref_logp, mask), mask_f))
        stats = {
            "loss": float(loss.detach()),
            "pg_loss": float(pg_loss.detach()),
            "v_loss": float(v_loss.detach()),
            "entropy": float(entropy.detach()),
            "clip_fraction": clip_fraction,
            "kl_k3": kl_k3,
        }
    return stats


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="transformers 手写最小 PPO 循环（教学实现，对应手册 06 篇公式）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model_name_or_path", default="Qwen/Qwen2.5-0.5B-Instruct", help="策略初始化权重（一般是 SFT 检查点）")
    p.add_argument("--ref_model_name_or_path", default=None, help="参考模型 πref；缺省与策略同权重")
    p.add_argument("--reward_model", default=None,
                   help="奖励模型路径（AutoModelForSequenceClassification num_labels=1）；缺省用内置规则打分器")
    p.add_argument("--dataset_name", default=None, help="HF 数据集名（需含 prompt 与 answer 列）；缺省用内置 toy 算术题")
    p.add_argument("--dataset_split", default="train")
    p.add_argument("--output_dir", default="out-ppo")
    p.add_argument("--num_steps", type=int, default=20, help="PPO 外层步数（每步一次 rollout + n_epoch 轮更新）")
    p.add_argument("--batch_size", type=int, default=4, help="每个 rollout 的 prompt 数")
    p.add_argument("--max_prompt_length", type=int, default=256)
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--learning_rate", type=float, default=None,
                   help="缺省时全参 1e-6、LoRA 2e-5（基准表第四节口径）")
    p.add_argument("--beta", type=float, default=0.02, help="KL 惩罚系数 β，基准口径默认 0.02，区间 0.01~0.05")
    p.add_argument("--clip_eps", type=float, default=0.2, help="PPO ε，课堂/小模型 0.2，企业 0.1")
    p.add_argument("--gamma", type=float, default=1.0, help="LLM 不用时间折扣")
    p.add_argument("--lam", type=float, default=0.95, help="GAE 的 λ")
    p.add_argument("--vf_coef", type=float, default=0.1)
    p.add_argument("--ent_coef", type=float, default=0.0, help="基准口径 0~0.01")
    p.add_argument("--n_epoch", type=int, default=2, help="同一批 rollout 的更新轮数，基准口径 2~4")
    p.add_argument("--aggregation", default="sequence", choices=["sequence", "token"],
                   help="sequence=客服/摘要；token=长 CoT/推理")
    p.add_argument("--kl_threshold", type=float, default=0.05, help="KL 门禁（G3 放量门禁 0.05），用 k3 监控")
    p.add_argument("--beta_adapt", action="store_true",
                   help="动态 β：滑动平均 k3 KL 超阈值则 β×1.5（不是每步都调）")
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry_run", action="store_true",
                   help="离线冒烟：现场构造极小随机模型 + 内置 toy 算术题，CPU 跑 2 步")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    C.set_seed(args.seed)
    device = torch.device("cpu" if args.dry_run else ("cuda" if torch.cuda.is_available() else "cpu"))

    # ---------------- 模型与数据 ----------------
    if args.dry_run:
        tokenizer = C.build_toy_tokenizer()
        base = C.build_tiny_causal_lm(tokenizer, hidden_size=64, num_layers=2)
        # πref 必须是策略的冻结副本（真实训练里二者同源于 SFT 检查点），否则第 0 步 KL 就不是 0
        ref_base = copy.deepcopy(base)
        dataset = C.build_toy_prompt_dataset()
        args.batch_size = min(args.batch_size, 2)
        args.max_new_tokens = min(args.max_new_tokens, 16)
        args.num_steps = min(args.num_steps, 3)
        output_dir = os.path.join(args.output_dir, "dry_run")
        print("[dry_run] 现场构造极小随机模型（不下载权重），CPU 跑 %d 步" % args.num_steps)
    else:
        from datasets import load_dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        base = AutoModelForCausalLM.from_pretrained(args.model_name_or_path)
        base.config.pad_token_id = tokenizer.pad_token_id
        ref_base = AutoModelForCausalLM.from_pretrained(args.ref_model_name_or_path or args.model_name_or_path)
        ref_base.config.pad_token_id = tokenizer.pad_token_id
        if args.dataset_name:
            dataset = load_dataset(args.dataset_name, split=args.dataset_split)
        else:
            print("[data] 未指定 --dataset_name，使用内置 toy 算术题（12 条，含 answer 列）")
            dataset = C.build_toy_prompt_dataset()
        output_dir = args.output_dir

    policy = PolicyWithValueHead(base).to(device)
    ref_model = ref_base.to(device).eval()
    for p_ in ref_model.parameters():
        p_.requires_grad_(False)

    lr = args.learning_rate
    if lr is None:
        # 真实 0.5B~7B 预训练权重用 1e-6 量级；dry_run 的极小随机模型不是预训练权重，
        # 用更大的 lr 才能在冒烟里真正看到策略移动（KL / clip_fraction 不再恒为 0）。
        lr = 1e-4 if args.dry_run else 1e-6
    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr)

    scorer = None
    if args.dry_run:
        # dry_run 用现场构造的极小随机 RM 当打分器，这样四件套（policy/ref/reward/value）
        # 全部走通，且奖励有方差、优势非零，policy 梯度路径才真的被验证到。
        tiny_rm = C.build_tiny_reward_model(tokenizer, hidden_size=64, num_layers=2)
        scorer = C.RewardModelScorer(None, tokenizer=tokenizer, device=str(device), model=tiny_rm)
        print("[dry_run] 打分器 = 现场构造的极小随机奖励模型（num_labels=1）")
    elif args.reward_model:
        scorer = C.RewardModelScorer(args.reward_model, device=str(device))
    else:
        print("[reward] 未指定 --reward_model，使用内置规则打分器（准确奖励 + 0.2×格式奖励）")

    beta = args.beta
    kl_window = collections.deque(maxlen=KL_WINDOW)
    n_rows = len(dataset)
    print("[cfg] device=%s beta=%.3f clip_eps=%.2f gamma=%.2f lam=%.2f n_epoch=%d aggregation=%s"
          % (device, beta, args.clip_eps, args.gamma, args.lam, args.n_epoch, args.aggregation))

    early_stop = False
    for step in range(args.num_steps):
        # ---------------- STEP 1 rollout ----------------
        idx = [(step * args.batch_size + i) % n_rows for i in range(args.batch_size)]
        rows = [dataset[i] for i in idx]
        prompt_msgs = [r["prompt"] for r in rows]
        golds = [r.get("answer") for r in rows]
        prompt_texts = [
            tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for m in prompt_msgs
        ]
        seq, attn, mask, pos_ids, old_logp, ref_logp, resp_lens, responses = rollout(
            policy, ref_model, tokenizer, prompt_texts, args, device
        )

        # ---------------- STEP 2 打分 ----------------
        if scorer is not None:
            scores = scorer.score(prompt_texts, responses)
        else:
            scores = [C.rule_score(txt, gold) for txt, gold in zip(responses, golds)]
        rewards = build_rewards(mask, old_logp, ref_logp, scores, beta)

        # ---------------- STEP 3 GAE ----------------
        with torch.no_grad():
            _, old_values = policy(seq, attn, pos_ids)
            old_values = old_values * mask.to(old_values.dtype)      # 非有效位清零
            values_gae = torch.cat(
                [old_values, torch.zeros(old_values.shape[0], 1, device=device, dtype=old_values.dtype)], dim=1
            )                                                       # [B, L+1]，bootstrap 位 = 0
            adv, returns = C.compute_gae(rewards, values_gae, mask, gamma=args.gamma, lam=args.lam)
            # 优势在 mask 内归一化
            mask_f = mask.to(adv.dtype)
            mean = C.masked_mean(adv, mask_f)
            var = C.masked_mean((adv - mean) ** 2, mask_f)
            adv = ((adv - mean) / (var.sqrt() + 1e-8)) * mask_f

        # ---------------- STEP 4 + 5 clip loss 与更新 ----------------
        batch = {
            "seq": seq, "attn": attn, "mask": mask, "pos_ids": pos_ids,
            "old_logp": old_logp, "ref_logp": ref_logp,
            "adv": adv, "returns": returns, "old_values": old_values,
        }
        stats = ppo_update(policy, optimizer, batch, args)

        # ---------------- STEP 6 KL 监控 / 动态 β / 早停 ----------------
        kl_window.append(stats["kl_k3"])
        kl_ema = sum(kl_window) / len(kl_window)
        lens = resp_lens.float()
        len_p50 = float(torch.quantile(lens, 0.50))
        len_p95 = float(torch.quantile(lens, 0.95))
        reward_mean = float(rewards.sum(dim=1).mean())

        print(
            "[step %d/%d] loss=%.4f pg=%.4f v=%.4f ent=%.3f | kl_k3=%.5f kl_ema=%.5f beta=%.4f | "
            "clip_frac=%.3f | reward=%.3f | len P50=%.1f P95=%.1f"
            % (step + 1, args.num_steps, stats["loss"], stats["pg_loss"], stats["v_loss"], stats["entropy"],
               stats["kl_k3"], kl_ema, beta, stats["clip_fraction"], reward_mean, len_p50, len_p95)
        )

        if kl_ema > args.kl_threshold:
            if args.beta_adapt and beta < BETA_MAX:
                beta = min(beta * 1.5, BETA_MAX)
                print("    [beta_adapt] 滑动平均 KL %.5f > 阈值 %.5f，β ×1.5 → %.4f"
                      % (kl_ema, args.kl_threshold, beta))
            elif args.beta_adapt and beta >= BETA_MAX:
                print("    [early_stop] β 已达上限 %.2f 且 KL 仍超阈值，停止训练" % BETA_MAX)
                early_stop = True
            else:
                print("    [early_stop] 滑动平均 KL %.5f > 阈值 %.5f，停止训练" % (kl_ema, args.kl_threshold))
                early_stop = True
        if early_stop:
            break

    if not args.dry_run:
        os.makedirs(output_dir, exist_ok=True)
        policy.base.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        print("[save] 策略已保存到 %s" % output_dir)


if __name__ == "__main__":
    main()
