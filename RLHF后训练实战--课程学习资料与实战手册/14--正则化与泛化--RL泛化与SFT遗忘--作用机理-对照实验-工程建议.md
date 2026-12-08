# 正则化与泛化：为什么 RL 更抗遗忘，SFT 更容易过拟合

> 本篇解决一个工程与面试都高频的问题：同样是后训练，为什么 RL 阶段往往让模型在多个领域都保持可用，而 SFT 多训几轮就容易变僵、通用能力下滑。本篇给出作用机理、可复现的对照实验框架与工程建议。承接第 03 篇的 SFT 过拟合、第 06 篇的 PPO 目标、第 08 篇的过优化防线，为第 15 篇的配方选型提供判据。

---

## 1. 学习目标与产出

| 目标 | 可验证动作 |
| --- | --- |
| 说清机理 | 能从数据分布、更新粒度、KL 锚点三点解释 RL 的隐式正则作用，并给出文献锚点 |
| 设计对照实验 | 能搭出「继续 SFT / SFT + 回放 / PPO」三组在域内、跨域、通用护栏三类评测集上的对比，且控制变量完整 |
| 配得齐正则手段 | 能列出七类正则手段，说明各自加在哪个阶段、代价是什么 |
| 判得清遗忘 | 能用通用能力护栏集量化遗忘，给出带置信区间的判定与修复顺序 |

**产出**：一份对照实验报告 `regularization.md`（三组 × 三类评测集 × 四条曲线 + 控制变量说明 + 护栏 delta 与 CI）。第 15 篇在配方选型时引用本篇的**实验框架与判据**；报告中的一切数值必须来自各自项目的评测结果，不得沿用本篇示例。

---

## 2. 核心概念与术语表

| 术语 | 定义 | 加在哪 |
| --- | --- | --- |
| 显式正则 | 写进损失或训练循环的约束：KL 惩罚、weight decay、dropout、entropy bonus、early stop | 各阶段 loss / 训练循环 |
| 隐式正则 | 不额外加项、但天然限制参数移动的性质：on-policy 采样、逐 token 小步更新、极小 lr | RL 阶段自带 |
| 灾难性遗忘 | 微调后通用能力（代码、数学、常识、指令遵循）相对基线下降 | SFT 多 epoch、窄数据 |
| 分布收窄 | 训练数据只覆盖少数意图，输出趋同、多样性指标下降 | 数据层 |
| 回放（Replay） | 在训练损失中**混入**一定比例的通用/首轮 SFT 数据的交叉熵 | SFT 与 RL 都可加 |
| KL 锚点 | 用冻结参考策略 $\pi_{ref}$ 限制策略偏离 | PPO / DPO / GRPO |
| 暴露偏差 | 训练时见到的前缀分布（teacher forcing）与推理时自回归分布不同 | SFT |
| 通用能力护栏 | 与训练集哈希隔离（sha256）的一组通用任务，用于监测遗忘 | 评测层 |

**一句话抓住**：SFT 是在固定答案上做记忆，RL 是在模型自己生成的数据上做修正；后者每一步纠正的都是「模型真会犯的错」，分布覆盖更宽，天然带正则。这不是拍脑袋的直觉，下面给文献锚点与反例边界。

---

## 3. 作用机理

### 3.1 机理图

```mermaid
flowchart TD
    A["SFT：固定标准答案<br/>teacher forcing"] --> B["只见过标准前缀<br/>状态分布窄"]
    B --> C["多 epoch 后记忆化<br/>通用能力下降"]
    D["RL：on-policy 自采样"] --> E["覆盖模型真实错误状态<br/>状态分布宽"]
    E --> F["逐 token 小步更新<br/>隐式正则"]
    D --> G["KL 锚在 π_ref<br/>显式限制偏离"]
    G --> F
    F --> H["跨域表现更稳"]
```

### 3.2 三个解释轴

**（一）数据分布**。SFT 的输入前缀全部来自标注答案，模型只在自己从没生成过的轨迹上被监督；推理时模型走的是自己的轨迹，一旦偏离标注前缀就进入训练未覆盖的状态。RL 的采样来自当前策略 $\pi_\theta$ 本身，状态分布与推理时同源，暴露偏差被大幅削弱。

**（二）更新粒度**。PPO 用极小学习率（全参 5e-7~2e-6，LoRA 1e-5~5e-5）、每步只用一批 on-policy 样本，梯度按逐 token 优势加权；相比在固定数据上反复做交叉熵，它更接近「在当前分布附近做小步修正」。

**（三）KL 锚点**。前向 KL 惩罚把策略限制在 $\pi_{ref}$ 附近：

$$r_t = r^{\text{RM}}_t - \beta\left(\log \pi_\theta(a_t \mid s_t) - \log \pi_{ref}(a_t \mid s_t)\right)$$

其中 $\beta$ 是 KL 系数本身，**越大越保守**。监控用非负的 k3 估计器：

$$\hat{D}_{k3} = \exp\left(\log \pi_{ref} - \log \pi_\theta\right) - 1 - \left(\log \pi_{ref} - \log \pi_\theta\right)$$

k1 = $\log \pi_\theta - \log \pi_{ref}$ 无偏但可正可负，用于损失/奖励项；k3 非负，用于监控。二者不可混用，也不允许对 k1 取绝对值（会系统性高估）。第 02 篇讨论过前向 KL 的 mode-seeking 性质：它允许策略缩到参考分布的单个峰，因此**单靠 KL 惩罚并不能防止模式坍塌**，还需 G4 的多样性门禁配合。

### 3.3 文献锚点

「SFT 记忆、RL 泛化」有明确的实证来源，但结论有适用边界，引用时必须带上条件：

- Chu 等人在 GeneralPoints（算术推理卡牌）与 V-IRL（视觉导航）两个可控环境上做对照，发现 SFT 倾向记忆训练数据、在未见变体（改牌值规则、改牌面颜色、换城市布局）上显著掉点，而使用**基于结果的奖励**训练的 RL 能泛化到新变体；论文同时指出 SFT 稳定输出格式对后续 RL 仍然必要。见 *SFT Memorizes, RL Generalizes: A Comparative Study of Foundation Model Post-training*（arXiv:2501.17161）。
- Shenfeld 等人从遗忘角度给出解释：在新任务上达到同等性能时，RL 比 SFT 保留更多旧能力，并提出可操作的经验律——遗忘量可由微调后策略与基座策略在**新任务分布上估计的 KL 散度**预测；on-policy 采样使 RL 天然偏向「KL 最小解」（论文称之为 RL's Razor）。见 *RL's Razor: Why Online Reinforcement Learning Forgets Less*（arXiv:2509.04259）。KL 的具体方向、拟合系数与实验设置以原文为准，本篇不复述数值。

**边界条件（重要）**：上述二分法并非定论。若 SFT 侧使用多来源混合数据、且生成轨迹总量与 RL 侧预算对齐，两者的泛化差距会明显缩小，部分设置下 SFT 反超。因此任何「SFT 一定不如 RL」的断言，都必须先说明两侧的数据预算是否可比。

**因此「RL 一定不遗忘」是错的**：若 RM 存在长度偏置、回放为 0、KL 门禁放松，PPO 同样会把模型训窄。第 08 篇列出的防线在这里全部适用。

### 3.4 对照实验设计图

```mermaid
flowchart LR
    X["同一 SFT 起点<br/>同一随机种子"] --> G1["组1：继续 SFT 3 epoch"]
    X --> G2["组2：SFT + 10% 回放损失"]
    X --> G3["组3：PPO（β=0.02，KL≤0.05）"]
    G1 --> E["域内集 1000 条<br/>跨域集 500 条<br/>通用护栏集 500 条"]
    G2 --> E
    G3 --> E
    E --> R["对比：域内提升<br/>跨域不掉<br/>护栏下降 ≤1pp"]
```

**控制变量**：三组必须共用同一 SFT 起点、同一评测集、同一随机种子、同一解码配置，只变训练方式；否则「PPO 更好」的结论无法归因。护栏集与训练集需做 sha256 哈希隔离，避免污染。

---

## 4. 正则手段与伪代码

### 4.1 七类正则手段

| 手段 | 做法 / 公式 | 阶段 | 代价 |
| --- | --- | --- | --- |
| KL 惩罚 | 逐 token 惩罚，系数 $\beta$ | RL | 限制域内优化上限 |
| Entropy bonus | $\mathcal{L} \mathrel{-}= c_e\,H(\pi_\theta)$，$c_e$ 取 0~0.01 | RL | 过大则输出发散、格式合规率下降 |
| Weight decay | AdamW 解耦衰减（`weight_decay`） | 全部 | 几乎无 |
| Early stop | 由验证集 win rate、KL、护栏 delta 触发 | 全部 | 需额外验证集 |
| SFT 回放 | 在损失中**混入** SFT/预训练交叉熵，占比 5%~15% | SFT / RL | 略降域内上限 |
| LoRA | 只训练低秩 adapter，r 16~64、alpha=2r、dropout 0~0.05 | 全部 | 表达能力受限 |
| 梯度裁剪 | `clip_grad_norm_(params, 1.0)` | 全部 | 几乎无 |

关于回放口径：**是混入损失（PPO-ptx 式），不是只把 SFT 的 prompt 混进 RL 的 prompt 池**。后者只改变采样分布，不提供任何梯度上的锚定作用，抗遗忘效果弱得多。第 08 篇与本篇统一此口径。

### 4.2 带正则项的策略更新

以下为教学实现，`sequence_logprob`、`masked_mean`、`approx_kl`、`wilson_ci` 在 `code/common.py` 中有对应实现；完整训练循环见 `code/train_ppo.py`。

```python
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_


def sequence_logprob(logits, input_ids):
    """逐 token logprob。
    logits    : [B, L, V]  位置 i 的 logits 预测 input_ids[i+1]
    input_ids : [B, L]
    返回      : [B, L]    第 i 位为 log π(input_ids[i] | 前缀)，末位补 0（无后继）
    """
    logp = torch.log_softmax(logits[:, :-1, :].float(), dim=-1)          # [B, L-1, V]
    tgt = input_ids[:, 1:].unsqueeze(-1)                                 # [B, L-1, 1]
    tok_logp = logp.gather(-1, tgt).squeeze(-1)                          # [B, L-1]
    return torch.cat([tok_logp, torch.zeros_like(tok_logp[:, :1])], dim=1)  # [B, L]


def masked_mean(x, mask):
    """x: [B, L]；mask: [B, L]，1=有效，0=pad/不计入。返回标量。"""
    mask = mask.to(x.dtype)
    denom = mask.sum().clamp(min=1.0)
    return (x * mask).sum() / denom


def entropy_from_logits(logits, mask):
    """按有效位求平均 token 熵。logits: [B, L, V]；mask: [B, L]。"""
    logp = torch.log_softmax(logits.float(), dim=-1)                     # [B, L, V]
    ent = -(logp.exp() * logp).sum(-1)                                   # [B, L]
    return masked_mean(ent, mask)


def sft_replay_loss(policy, replay_batch):
    """SFT 回放损失（PPO-ptx 式）：混入 SFT/预训练数据的交叉熵。
    replay_batch : dict
      input_ids : [B_r, L_r]
      labels    : [B_r, L_r]  非回答位置与 pad 位置置 -100
    """
    out = policy(input_ids=replay_batch["input_ids"])                     # logits [B_r, L_r, V]
    logits = out.logits[:, :-1, :]                                       # [B_r, L_r-1, V]
    labels = replay_batch["labels"][:, 1:]                               # [B_r, L_r-1]
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)).float(),
        labels.reshape(-1),
        ignore_index=-100,
    )


def regularized_rl_step(policy, value_net, batch, replay_batch, cfg, optimizer):
    """一次带正则项的 PPO 更新（示意接口，完整实现见 code/train_ppo.py）。

    batch : dict（全部为采样阶段产物，除 input_ids / attn_mask 外均已 detach）
      input_ids  : [B, L]   prompt + response 拼接后的 token
      attn_mask  : [B, L]   1=有效，0=pad
      resp_mask  : [B, L]   1=response 有效位，0=prompt 与 pad
      old_logp   : [B, L]   采样策略 π_old 的逐 token logprob
      ref_logp   : [B, L]   参考策略 π_ref 的逐 token logprob
      advantages : [B, L]   GAE 优势，已在 response 位上标准化
      returns    : [B, L]   returns = advantages + values_old
      values_old : [B, L]   采样时 value 网络输出
    replay_batch : dict 或 None，见 sft_replay_loss；None 表示本步不做回放
    cfg : 见下方超参表
    optimizer : 覆盖 policy 与 value_net 的全部可训练参数
    """
    out = policy(input_ids=batch["input_ids"], attention_mask=batch["attn_mask"])
    logits = out.logits                                                  # [B, L, V]
    logp = sequence_logprob(logits, batch["input_ids"])                  # [B, L]
    resp_mask = batch["resp_mask"]                                       # [B, L]

    # ---- PPO clip 目标（逐 token）----
    ratio = torch.exp(logp - batch["old_logp"])                          # [B, L]，ρ_t
    adv = batch["advantages"]                                            # [B, L]
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - cfg.eps, 1.0 + cfg.eps) * adv
    policy_loss = -masked_mean(torch.min(surr1, surr2), resp_mask)

    # ---- value loss（clip 版）----
    values = value_net(input_ids=batch["input_ids"], attention_mask=batch["attn_mask"])  # [B, L]
    v_clip = batch["values_old"] + torch.clamp(
        values - batch["values_old"], -cfg.eps, cfg.eps)
    value_loss = 0.5 * masked_mean(
        torch.max((values - batch["returns"]) ** 2, (v_clip - batch["returns"]) ** 2),
        resp_mask,
    )

    # ---- KL 惩罚：k1（无偏、可负）----
    kl_k1 = masked_mean(logp - batch["ref_logp"], resp_mask)

    # ---- entropy bonus ----
    ent = entropy_from_logits(logits, resp_mask)

    # ---- SFT 回放：混入损失，占比 cfg.replay_coef ----
    if replay_batch is not None:
        loss_ptx = sft_replay_loss(policy, replay_batch)
    else:
        loss_ptx = torch.zeros((), device=logits.device)

    loss = (policy_loss
            + cfg.vf_coef * value_loss
            + cfg.beta * kl_k1
            - cfg.ent_coef * ent
            + cfg.replay_coef * loss_ptx)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = clip_grad_norm_(
        list(policy.parameters()) + list(value_net.parameters()), cfg.max_grad_norm)
    optimizer.step()

    return {
        "loss": loss.detach(),
        "policy_loss": policy_loss.detach(),
        "value_loss": value_loss.detach(),
        "kl_k1": kl_k1.detach(),
        "entropy": ent.detach(),
        "grad_norm": grad_norm,
    }
```

**cfg 超参表**（教学项目默认值，换数据集或模型需重新标定）

| 字段 | 含义 | 默认值 |
| --- | --- | --- |
| `beta` | KL 系数，越大越保守 | 0.02，区间 0.01~0.05 动态；KL 进预警带 0.05~0.1 时 β×1.5（按滑动平均触发，非每步） |
| `eps` | clip 幅度 | 0.1（企业口径）；小模型教学口径 0.2，模型越大越收 |
| `vf_coef` | value loss 权重 | 0.1 |
| `ent_coef` | entropy bonus 权重 | 0~0.01 |
| `replay_coef` | SFT 回放损失权重 | 0.05~0.15 |
| `max_grad_norm` | 梯度裁剪阈值 | 1.0 |

**一处实现口径说明**：本篇把 KL 惩罚显式加进损失，属于序列级平均，便于与监控口径对齐；第 06、08 篇采用 InstructGPT 式做法，把 $-\beta(\log \pi_\theta - \log \pi_{ref})$ 逐 token 折进奖励 $r_t$，RM 分放在**最后一个有效 token（EOS 位）**而非张量末位。两种写法在梯度上不等价，实验里只能用一种并写明，混用会让 β 的标定结果不可比。

---

## 5. 遗忘的量化与修复顺序

### 5.1 量化

护栏集判定必须带置信区间。win rate 用 Wilson 区间（`code/common.py` 的 `wilson_ci`）；护栏集是同一批题目的配对比较，用配对 bootstrap 更合适：

```python
def forgetting_report(correct_base, correct_tuned, tol_pp=1.0, n_boot=2000, seed=0):
    """配对 bootstrap 量化通用能力遗忘。
    correct_base / correct_tuned : [N] 的 0/1 张量，同一护栏集、同一顺序
    tol_pp : 允许下降的百分点（默认 1.0，对应门禁 G7）
    """
    d = correct_tuned.float() - correct_base.float()          # [N] 逐题差值
    delta = d.mean().item()
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, d.numel(), (n_boot, d.numel()), generator=g)
    boot = d[idx].mean(dim=1)                                 # [n_boot]
    lo, hi = torch.quantile(boot, torch.tensor([0.025, 0.975])).tolist()
    return {
        "delta_pp": delta * 100.0,
        "ci_pp": (lo * 100.0, hi * 100.0),
        "pass": delta * 100.0 >= -tol_pp,                     # G7：下降 ≤1pp
    }
```

门禁口径：通用能力护栏下降 ≤1pp 且附 CI；护栏集与训练集哈希隔离。阈值 1pp 是教学项目默认值，需按护栏集规模与噪声水平重新标定。

### 5.2 修复顺序（从便宜到贵）

```mermaid
flowchart TD
    A["护栏 delta 超标"] --> B{"epoch 与 lr<br/>是否偏高"}
    B -->|"是"| C["降 epoch 至 ≤3<br/>降 lr，加早停"]
    B -->|"否"| D{"回放损失<br/>是否 <5%"}
    C --> D
    D -->|"是"| E["加 5%~15% 回放损失<br/>扫 5/10/15%"]
    D -->|"否"| F{"KL 是否<br/>进预警带"}
    E --> F
    F -->|"是"| G["增大 β<br/>按滑动平均 ×1.5"]
    F -->|"否"| H["扩数据分布<br/>补长尾意图"]
    G --> H
    H --> I["仍超标：换 LoRA<br/>或冻结底层"]
    I --> J["最后手段：重做<br/>SFT 数据质检"]
```

注意第 3 步的方向：**要更保守就增大 β**，不是「收紧 KL 阈值与 β」这种歧义表述。β 越大惩罚越重；第 08 篇的动态 β 逻辑即「KL 进预警带 → β×1.5」。

---

## 6. 业务实战：三组对照实验

【教学模拟案例】以下数字为示例口径，用于演示方法，非真实实测。表格结构、差值算法与判据可直接复用；数值必须替换为各自项目的评测输出。

| 组 | 域内正确率 | Δ域内 | 跨域正确率 | Δ跨域 | 通用护栏 | Δ护栏 | distinct-4 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 训练前基线（同一 SFT 起点） | 88.0% | — | 81.0% | — | 71.0% | — | 0.50 |
| 组1：继续 SFT 3 epoch | 92.4% | +4.4pp | 78.1% | −2.9pp | 67.8% | −3.2pp | 0.41 |
| 组2：SFT + 10% 回放损失 | 91.8% | +3.8pp | 82.6% | +1.6pp | 70.2% | −0.8pp | 0.47 |
| 组3：PPO（β=0.02，KL≤0.05） | 93.1% | +5.1pp | 86.4% | +5.4pp | 70.6% | −0.4pp | 0.55 |

所有 Δ 均相对「训练前基线」行，可直接复算：例如组3 跨域 86.4% − 81.0% = +5.4pp；组1 通用护栏 67.8% − 71.0% = −3.2pp。

**从表里读出的结论**：

1. 组3（PPO）在四项上同时最好——域内 93.1% 最高、跨域 86.4% 最高、通用护栏下降 −0.4pp 最小、distinct-4 0.55 最高。域内最优并非纯 SFT 组。
2. 组1 的代价是可量化且成对的：域内 +4.4pp 的同时，跨域 −2.9pp、护栏 −3.2pp，即用跨域与通用能力换域内分数；护栏 −3.2pp 已超出 G7 的 ≤1pp 门禁，组1 应被阻断。
3. 组2 说明回放的作用位置：域内比组1 略低（−0.6pp），但跨域从 −2.9pp 回到 +1.6pp，护栏回到 −0.8pp（门禁内）。回放不是白拿的，它确实占容量。
4. 三组的 distinct-4 相对基线 0.50 的保留率分别为 82%、94%、110%，均满足 G4「≥基线 70%」，但组1 已接近「模式变窄」的形态。

**工程建议**：把域内指标、跨域指标、通用护栏 delta 三者同时写进 gate。只报域内分数会让「多训几轮 SFT」看起来永远是最优解。上表数值仅用于演示该判据的读法。

【教学模拟案例】bad case：某客服助手上线两周后，用户问「帮我写个 Python 脚本整理工单表格」，模型回「抱歉，我只能回答订单相关问题」。以下为示例口径，用于演示定位与处置路径，非真实项目记录。

- 定位：SFT 数据 100% 为客服意图；system 里写了「只回答订单问题」；训练损失中无通用回放项。
- 处置：system 改为「优先处理业务问题，其他合理请求正常协助」；损失中混入 10% 通用回放；护栏集加入每轮评测并接门禁。
- 结论：角色边界不要用「禁止其他能力」来实现。第 12 篇的边界应只约束权限与合规；边界提示不单独承载安全职责，需与 SFT 数据、偏好否决项构成三重冗余。

---

## 7. 常见坑与排障

| # | 现象 | 根因 | 处置 |
| --- | --- | --- | --- |
| 1 | SFT 多 epoch 后回答僵化 | 记忆化、状态分布窄 | epoch 降到 ≤3、加回放损失、验证集早停 |
| 2 | 通用能力明显下降 | 无回放项、system 写死能力禁令 | 混入 5%~15% 回放损失、修 system、护栏集接门禁 |
| 3 | PPO 后跨域同样退化 | RM 长度偏置 + KL 放松 | 增大 β、修 RM（G2 四项）、加对抗评测 |
| 4 | entropy bonus 过大导致输出发散 | 探索过强 | `ent_coef` 降到 0~0.01，或只在训练前期开启 |
| 5 | 回放比例越高域内越差 | 容量被回放占用 | 扫 5%/10%/15%，取护栏不掉的最小值 |
| 6 | 回放做了但遗忘依旧 | 只把 SFT prompt 混进 RL prompt 池 | 改为混入损失（PPO-ptx 式），占比 5%~15% |
| 7 | 对照实验结论不可信 | 三组起点、种子、评测集不一致 | 固定起点、种子、评测集、解码配置，只变训练方式 |
| 8 | LoRA 后能力上不去 | rank 太小、目标模块不全 | r 提到 16~64，target 覆盖 q/k/v/o/gate/up/down 全部线性层 |
| 9 | 护栏 delta 在 ±1pp 内抖动 | 护栏集太小、噪声大 | 扩护栏集规模，用配对 bootstrap 报 CI，不看单点 |
| 10 | 引用「SFT 记忆、RL 泛化」被质疑 | 两侧数据预算不可比 | 先对齐生成轨迹总量与数据来源，再下结论 |

---

## 8. 实战任务与验收

| 级别 | 任务 | 验收标准 |
| --- | --- | --- |
| 必做 | 搭三组对照实验，输出含基线行的七列结果表 | 控制变量说明完整；所有 Δ 可由表内数字复算；含护栏 delta 与 CI |
| 必做 | 实现 `forgetting_report` 并接入评测链 | 护栏下降 >1pp 自动阻断，报告附 95% CI |
| 进阶 | 扫回放占比 5%/10%/15% 并画出「域内—护栏」权衡曲线 | 给出推荐值与选择依据（护栏不掉的最小值） |
| 挑战 | 复现一次「system 能力禁令导致通用能力收缩」并修复 | 提交修复前后护栏集、跨域集与 distinct-4 对比 |

**可用的脚本与工具**：`code/train_sft.py`（组1、组2）、`code/train_ppo.py`（组3）、`code/common.py`（`sequence_logprob`/`masked_mean`/`approx_kl`/`wilson_ci`）、`code/eval_winrate.py`（双向盲评 + 平局计 0.5 + Wilson CI）、`code/best_of_n.py`（拒绝采样合成数据）。护栏集需单独构建并做 sha256 隔离，不进任何训练集。

**交付物**：`regularization.md` 对照实验报告，结构与判据对齐本篇第 6 节。

---

## 9. 小结与自检题

**小结**

1. SFT 在固定答案上记忆、状态分布窄；RL 在自己生成的数据上小步修正、状态分布宽，自带隐式正则。该机理有文献支撑（arXiv:2501.17161、arXiv:2509.04259），但结论依赖两侧数据预算可比。
2. 显式正则七件套：KL 惩罚、entropy bonus、weight decay、early stop、回放损失、LoRA、梯度裁剪；各有代价，KL 惩罚的代价是域内上限。
3. 回放是**混入损失**（PPO-ptx 式，占比 5%~15%），不是只混 prompt 池；比例用护栏集扫出来，取护栏不掉的最小值。
4. 要更保守就**增大 β**；β 是 KL 系数本身，越大越保守。
5. 对照实验必须控制起点、种子、评测集、解码配置，只变训练方式；结果表必须含基线行，Δ 可复算。
6. 角色边界只约束权限与合规，不写成「禁止其他能力」。

**自检题**

1. 从数据分布角度解释 RL 为什么比多 epoch SFT 更抗遗忘。
   > 要点：on-policy 采样覆盖模型真实状态与错误，SFT 只覆盖标注答案的前缀；前者状态分布更宽、暴露偏差更小、更新步长更小。
2. 「SFT 记忆、RL 泛化」可以无条件引用吗？
   > 要点：不能。需说明两侧数据预算、生成轨迹总量是否可比；该二分法有反例研究挑战。
3. 回放比例如何确定？把 SFT prompt 混进 RL prompt 池算不算回放？
   > 要点：用护栏集扫 5%/10%/15%，取护栏不掉且域内不显著下降的最小值。只混 prompt 池不提供梯度锚定，不等同于本篇口径的回放损失。
4. 护栏 delta 掉 3pp，按什么顺序修？
   > 要点：降 epoch/lr → 加回放损失 → 增大 β → 扩数据分布 → LoRA 或冻结底层 → 重做数据质检。
5. entropy bonus 过大会怎样？
   > 要点：探索过强、输出发散、格式合规率下降（G1）；一般设 0~0.01 或仅训练前期使用。
6. 「只回答订单相关问题」写进 system 有什么隐患？
   > 要点：把角色边界误解为能力禁令，导致通用能力收缩；边界应只管权限与合规，并与其他防线冗余。

---

## 10. 参考资料

- [SFT Memorizes, RL Generalizes: A Comparative Study of Foundation Model Post-training](https://arxiv.org/abs/2501.17161) — SFT 与 RL 在记忆/泛化上的对照实证，含 GeneralPoints 与 V-IRL 两个可控环境。
- [RL's Razor: Why Online Reinforcement Learning Forgets Less](https://arxiv.org/abs/2509.04259) — 遗忘经验律与 on-policy 采样偏向 KL 最小解的解释。
- [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) — InstructGPT，PPO-ptx 式预训练梯度混入（即本篇回放损失）的出处。
- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) — PPO clip 目标与 KL 惩罚项。
- [Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760) — 过度优化与 KL 约束强度的定量关系，第 08 篇引用。
- [The RLHF Book（Nathan Lambert，rlhf-book）](https://github.com/natolambert/rlhf-book) — 核对 PPO、正则化与评估口径的技术事实，仅作技术参考。
- [TRL 文档](https://huggingface.co/docs/trl) — 训练框架 API 参考，工程落地见第 16 篇与 `code/` 目录脚本。
