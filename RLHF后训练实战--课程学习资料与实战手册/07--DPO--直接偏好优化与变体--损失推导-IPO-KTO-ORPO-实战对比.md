# DPO 与变体：不训奖励模型，直接把偏好对变成梯度

> 本篇与第 06 篇构成两条对齐主线的对照：同样一份偏好数据，跳过奖励模型、跳过在线采样、跳过 value model，只用一个分类式损失完成对齐。学完要能独立推完整个公式，并说清它什么时候会输给 PPO。

---

## 1. 学习目标与产出

| 目标 | 可验证动作 |
| --- | --- |
| 推得动公式 | 从带 KL 约束的 RLHF 目标推出最优策略 $\pi^*$ 的闭式解，反解出隐式奖励，代入 Bradley-Terry 得到 DPO 损失 |
| 写得出代码 | 实现 `dpo_loss`，正确取 chosen/rejected 的序列 logratio 并处理长度与掩码 |
| 选得对变体 | 说清 IPO / KTO / ORPO / SimPO 各自改了什么、需要什么数据、公式长什么样 |
| 判得清边界 | 解释 DPO 对数据分布敏感、易过拟合的原因，给出与 PPO 的选型依据 |

**产出物**：`code/train_dpo.py` 的运行记录，以及一份 `DPO-PPO对比报告.md`（同一份偏好数据、同一评测集），作为第 15 篇配方选型的依据。

---

## 2. 核心概念与术语表

| 术语 | 定义 | 工程含义 |
| --- | --- | --- |
| 隐式奖励 | $r(x,y)=\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{ref}(y\mid x)}+c(x)$ | DPO 不需要单独的 RM，奖励由策略与参考模型的比值表达 |
| logratio | $\log\pi_\theta-\log\pi_{ref}$，按回答部分逐 token 求和 | 训练时 chosen / rejected 各算一次 |
| $\beta$ | **KL 惩罚系数本身，越大越保守** | 默认 0.1，扫 0.05 / 0.1 / 0.3 |
| 离线偏好 | 训练数据来自旧策略，训练中不再采样 | 分布不匹配是 DPO 的主要风险 |
| IPO | 用平方损失替代 logistic，抗过拟合 | 标注噪声大时更稳 |
| KTO | 只需「好/坏」单条标签，不需要成对 | 有好评/差评日志就能训 |
| ORPO | SFT 损失 + 偏好惩罚合并，单阶段完成 | 省掉单独 SFT 阶段 |
| SimPO | 长度归一化平均 logprob + 目标 margin，且不需要参考模型 | 缓解长度偏置并省显存 |

**关于 $\beta$ 的定义必须钉死**：$\beta$ 是 KL 惩罚系数**本身**，越大越保守（策略被拉得离 $\pi_{ref}$ 越近）。在闭式解 $\pi^*(y\mid x)=\frac{1}{Z(x)}\pi_{ref}(y\mid x)\exp\big(\frac{r(x,y)}{\beta}\big)$ 里，$\beta$ 确实出现在指数的分母上——那只是「同一份奖励、$\beta$ 越大则策略变化越小」的另一种写法，**不改变「$\beta$ 越大越保守」的语义**。把 $\beta$ 说成「KL 约束强度的倒数」是常见错误。TRL 的官方 help 原文也是：「Higher β means less deviation from the reference model」。

注意：**PPO 的 $\beta$（KL 系数，默认 0.02，区间 0.01~0.05）与 DPO 的 $\beta$（默认 0.1）是两个不同量级的超参**，不要互相套用，第 18 篇符号表把它们分列两行。

**一句话抓住区别**：PPO 是「先学评分表，再按分数练」；DPO 是「直接告诉模型：这条比那条好」。省掉评分表，也就省掉了在线采样与四个模型，代价是对数据分布更敏感。

---

## 3. 数据流与路线对比

```mermaid
flowchart LR
    A["偏好对<br/>(x, y_c, y_r)"] --> B["π_θ 前向<br/>算两条序列 logprob"]
    A --> C["π_ref 前向（冻结）"]
    B --> D["logratio_c / logratio_r"]
    C --> D
    D --> E["-log σ(β(logratio_c - logratio_r))"]
    E --> F["更新 π_θ"]
```

```mermaid
flowchart TD
    subgraph PPO["PPO 路线"]
        P1["偏好对"] --> P2["训 RM"] --> P3["在线 rollout"] --> P4["4 模型 PPO"] --> P5["对齐模型"]
    end
    subgraph DPO["DPO 路线"]
        D1["偏好对"] --> D2["π_ref logprob 可预缓存"] --> D3["单损失微调"] --> D4["对齐模型"]
    end
    P1 -.-> D1
```

**工程上的实际差别**：PPO 每步要生成新回答、跑 RM 与 value model；DPO 的数据集是**固定的**，因此可以把 $\pi_{ref}$ 的 logprob 提前算好存成静态字段，训练时只过一个模型。单卡 24GB 跑 7B LoRA-DPO 可行，PPO 则通常要 LoRA + offload 或多卡。

**预缓存的适用边界必须说清**：这只在 DPO 这类「数据集固定、训练期间不再采样」的场景成立。on-policy PPO 每个 step 的 rollout 都是新序列，$\pi_{ref}$ 的 logprob 只能在 rollout 之后在线前向计算，无法预缓存。第 18 篇家用显卡小节同样按此口径。

---

## 4. 推导与伪代码

### 4.1 从 KL 约束目标到闭式解

RLHF 的标准目标（对每个 $x$）：

$$\max_{\pi_\theta}\ \mathbb{E}_{y\sim\pi_\theta}\big[r(x,y)\big]-\beta\,KL\big(\pi_\theta(\cdot\mid x)\Vert\pi_{ref}(\cdot\mid x)\big)$$

对 $\pi_\theta$ 求变分并归一化，得到最优策略：

$$\pi^*(y\mid x)=\frac{1}{Z(x)}\pi_{ref}(y\mid x)\exp\Big(\frac{r(x,y)}{\beta}\Big),\qquad Z(x)=\sum_{y}\pi_{ref}(y\mid x)\exp\Big(\frac{r(x,y)}{\beta}\Big)$$

反解出奖励（$Z(x)$ 只与 $x$ 有关，会在差值里消掉）：

$$r(x,y)=\beta\log\frac{\pi^*(y\mid x)}{\pi_{ref}(y\mid x)}+\beta\log Z(x)$$

把它代入第 04 篇的 Bradley-Terry 模型 $P(y_c\succ y_r)=\sigma(r_c-r_r)$。由于 chosen 与 rejected 共享同一个 $x$，$\beta\log Z(x)$ 在做差时抵消：

$$\mathcal{L}_{DPO}=-\mathbb{E}_{(x,y_c,y_r)}\Big[\log\sigma\Big(\beta\big[\log\tfrac{\pi_\theta(y_c\mid x)}{\pi_{ref}(y_c\mid x)}-\log\tfrac{\pi_\theta(y_r\mid x)}{\pi_{ref}(y_r\mid x)}\big]\Big)\Big]$$

**为什么不需要估计 $Z(x)$**：配分函数在 BT 模型的差值里恒等相消，这正是 DPO 不需要显式奖励模型的根本原因。

### 4.2 梯度形式与自适应权重

记 $u=\big(\log\pi_\theta(y_c\mid x)-\log\pi_{ref}(y_c\mid x)\big)-\big(\log\pi_\theta(y_r\mid x)-\log\pi_{ref}(y_r\mid x)\big)$，则

$$\nabla_\theta\mathcal{L}_{DPO}=-\beta\,\mathbb{E}\big[\sigma(-\beta u)\cdot\big(\nabla\log\pi_\theta(y_c\mid x)-\nabla\log\pi_\theta(y_r\mid x)\big)\big]$$

**梯度方向一句话**：推高 chosen、压低 rejected；且模型越有把握（$u$ 越大）权重 $\sigma(-\beta u)$ 越小，天然带自适应衰减。

### 4.3 实现要点

```python
import torch
import torch.nn.functional as F

def dpo_loss(policy_lp_c, policy_lp_r, ref_lp_c, ref_lp_r, beta=0.1,
             label_smoothing=0.0, sft_weight=0.0):
    """全部输入均为 [B] 的序列对数概率（已按回答部分掩码求和）。
    policy_lp_* : 策略模型输出，可导
    ref_lp_*    : 参考模型输出，no_grad 或预缓存的静态字段
    beta        : KL 惩罚系数，默认 0.1
    返回        : (loss 标量, metrics 字典)
    """
    logits = beta * ((policy_lp_c - ref_lp_c) - (policy_lp_r - ref_lp_r))   # [B]
    if label_smoothing > 0:      # cDPO：软标签，抗标注噪声
        losses = (-F.logsigmoid(logits) * (1 - label_smoothing)
                  - F.logsigmoid(-logits) * label_smoothing)
    else:
        losses = -F.logsigmoid(logits)
    loss = losses.mean()

    if sft_weight > 0:           # 可选 SFT 辅助项，防止 chosen 概率被一起压低
        loss = loss + sft_weight * (-policy_lp_c.mean())

    with torch.no_grad():
        chosen_reward = beta * (policy_lp_c - ref_lp_c)
        rejected_reward = beta * (policy_lp_r - ref_lp_r)
        metrics = {
            "chosen_reward": chosen_reward.mean().item(),
            "rejected_reward": rejected_reward.mean().item(),
            "margin": (chosen_reward - rejected_reward).mean().item(),
            "accuracy": (chosen_reward > rejected_reward).float().mean().item(),
            "chosen_logp": policy_lp_c.mean().item(),      # 必须与 win rate 一起看
        }
    return loss, metrics
```

序列对数概率由 `code/common.py` 的 `sequence_logprob(logits, labels, mask, average)` 给出：自回归移位后只对**回答部分**求和（`average=True` 时改为长度归一化）。

**四个必须注意**：

1. logprob 一律**只算回答部分**并 mask 掉 prompt 与 padding；把 prompt 算进去会让 logratio 被 prompt 长度污染。
2. $\pi_{ref}$ 用 `no_grad` 或预缓存，绝不能进优化器；检查 `optimizer.param_groups` 里没有 ref 参数。
3. **序列求和引入长度偏置**：长回答的 logratio 绝对值天然更大，模型容易「越长越占优」。缓解手段是长度归一化（SimPO 思路）或加 SFT 辅助项。
4. `chosen_logp` 必须单独监控——它持续下降说明模型学会「不说话」，此时 win rate 可能还在涨。

### 4.4 变体对照与公式

| 方法 | 改了什么 | 需要的数据 | 什么时候用 |
| --- | --- | --- | --- |
| DPO | logistic 排序损失 | 成对偏好 | 默认起点 |
| IPO | 换成平方损失，目标 margin 固定 | 成对偏好 | 标注噪声大、DPO 过拟合 |
| KTO | 单条「好/坏」标签 + 前景理论损失 | 无需配对 | 只有好评/差评日志 |
| ORPO | SFT 损失 + odds ratio 惩罚，单阶段 | 成对偏好 | 想省掉独立 SFT 阶段 |
| SimPO | 长度归一化 logprob + 目标 margin，无参考模型 | 成对偏好 | 长度偏置明显、显存紧张 |

记 $u$ 为 4.2 定义的 logratio 差。

**IPO**（arXiv:2310.12036）——把「最大化 margin」改成「达到目标 margin」，避免在噪声样本上无限拉大 gap：

$$\mathcal{L}_{IPO}=\mathbb{E}\Big[\Big(u-\frac{1}{2\beta}\Big)^2\Big]$$

TRL 中 `loss_type="ipo"` 时，`beta` 参数即论文里的 $\tau$。

**KTO**（arXiv:2402.01306）——只需单条标签，损失基于前景理论（对损失与收益的敏感度不对称）：

$$\mathcal{L}_{KTO}=\mathbb{E}\Big[\lambda_y\big(1-\sigma(\beta\,u_y-z_{ref})\big)\Big],\qquad u_y=\log\frac{\pi_\theta(y\mid x)}{\pi_{ref}(y\mid x)}$$

其中 $y$ 为 desirable 时 $\lambda_y=\lambda_U$，否则 $\lambda_y=\lambda_D$；$z_{ref}$ 是 KL 项的参考点（实现上常用 batch 内 KL 估计的滑动均值）。

**ORPO**（arXiv:2403.07691）——把 SFT 与偏好对齐合成一个阶段，不需要参考模型：

$$\mathcal{L}_{ORPO}=\mathcal{L}_{SFT}(y_c\mid x)-\lambda\cdot\log\sigma\Big(\log\frac{\mathrm{odds}_\theta(y_c\mid x)}{\mathrm{odds}_\theta(y_r\mid x)}\Big),\qquad \mathrm{odds}_\theta(y\mid x)=\frac{p_\theta(y\mid x)}{1-p_\theta(y\mid x)}$$

实现上 $p_\theta$ 用**逐 token 平均**对数概率的指数，$\log(1-p)$ 用数值稳定的 `log1mexp` 计算。

**SimPO**（arXiv:2405.14734）——用长度归一化的平均 logprob 作为奖励，并加入目标 margin $\gamma$，同时去掉参考模型：

$$\mathcal{L}_{SimPO}=-\mathbb{E}\Big[\log\sigma\Big(\frac{\beta}{|y_c|}\log\pi_\theta(y_c\mid x)-\frac{\beta}{|y_r|}\log\pi_\theta(y_r\mid x)-\gamma\Big)\Big]$$

论文常用 $\beta\in[2.0,2.5]$、$\gamma=0.5$（部分实现把 $\gamma$ 写成 $\gamma/\beta$ 的比值形式，需与所用代码核对）。TRL 提供 `loss_type="sigmoid_norm"` 实现长度归一化那一半；目标 margin 需要在自定义损失中补上。

> **一个够用的类比**：PPO 像请了质检员（RM）天天给产品打分，工人按分改进；DPO 像把「合格品 / 返工品」摆在一起让工人自己对比。后者省了质检员，但一旦摆出来的样品不能代表真实订单，工人就会练偏。

### 4.5 TRL 现行配置

以下参数名以 `_API核实.md` 第 3 节为准（核实日期 2026-12-07），换版本前请重新核对：

```python
from datasets import load_dataset
from trl import DPOConfig, DPOTrainer

args = DPOConfig(
    output_dir="out-dpo",
    loss_type=["sigmoid"],            # 是列表，默认即 ["sigmoid"]
    beta=0.1,                         # 默认 0.1
    learning_rate=1e-6,
    max_length=1024,
    truncation_mode="keep_start",
    label_smoothing=0.0,
    f_divergence_type="reverse_kl",
    precompute_ref_log_probs=True,    # 数据集固定时预缓存参考模型 logprob，省一份常驻显存
    per_device_train_batch_size=8,
)
trainer = DPOTrainer(model="Qwen/Qwen2.5-1.5B-Instruct", args=args,
                     train_dataset=load_dataset("trl-lib/ultrafeedback_binarized", split="train"))
trainer.train()
```

`loss_type` 可选值包含 `sigmoid` / `ipo` / `hinge` / `robust` / `sigmoid_norm` 等，多损失组合时配 `loss_weights`（列表，与 `loss_type` 一一对应）。**旧教程里常见的两个 DPO 参数（RPO 混合权重、logits 裁剪开关）在现行 `DPOConfig` 源码中检索不到，不要照抄旧配置**；参数名以 `_API核实.md` 第 3 节与所装版本为准。ORPO / CPO 在 TRL 中位于 `trl.experimental`，API 不稳定，生产使用前需锁定版本。

---

## 5. 业务实战：单卡轻量对齐

【教学模拟案例】以下数字为示例口径，用于演示方法，非真实实测。

| 项 | 配置 |
| --- | --- |
| 基座 | 第 03 篇 SFT 权重（1.5B / 7B-LoRA） |
| 数据 | 第 04 篇 8000 对偏好数据，同一份给 PPO 组做对照 |
| $\beta$ | 0.1（扫 0.05 / 0.1 / 0.3，按验证集 win rate 选） |
| lr / epoch | 全参 5e-7~5e-6，LoRA 1e-5~5e-5；epoch 1，最多 2 |
| 辅助项 | SFT 损失权重 0.1，防 chosen 概率下降 |
| 显存 | 单卡 24GB（7B-LoRA），无需 RM / value model |
| gate | win rate ≥55% 且 95% CI 下界 >50%（n≥500）；$KL(\pi_\theta\Vert\pi_{ref})\le0.05$；坏例 100% 不复发；`chosen_logp` 不下降 |

### 5.1 DPO 与 PPO 的定性对比

| 维度 | DPO | PPO |
| --- | --- | --- |
| 需要的模型 | 策略 + 冻结参考（可预缓存） | 策略 + 参考 + 奖励 + 价值，共四个 |
| 是否在线采样 | 否，数据固定 | 是，每步重新 rollout |
| 计算与显存成本 | 相对低，单卡可跑 | 相对高，通常需多卡或 offload |
| 细粒度风格控制 | 弱，要改数据 | 强，改 RM 或 $\beta$ 即可 |
| 长期迭代 | 需重新标数据 | 可迭代 RM、形成数据飞轮 |
| 主要风险 | 离线分布不匹配、过拟合偏好噪声 | 奖励黑客、KL 失控、工程复杂度 |

### 5.2 如何自己测（而不是抄别人的数字）

耗时、显存、win rate 这类数字与模型规模、数据集、硬件强相关，**不要直接引用他人的结论**。可复现的测法：

1. **耗时**：固定同一份数据与同一评测集，用 `time` 记录端到端墙钟时间与 GPU 卡时（`nvidia-smi dmon` 或框架日志），两组用同一台机器同一并发配置。
2. **显存**：`torch.cuda.max_memory_allocated()` 在训练结束后读取峰值，rollout 与 backward 分开记。
3. **win rate**：`code/eval_winrate.py` 做双向盲评（交换位置重测一次）、平局计 0.5、不一致样本计平局或复评，n ≥ 500 对，报 Wilson 置信区间；win rate ≥ 55% 且 CI 下界 > 50% 才算通过。
4. **分布护栏**：长度 P95 ≤ 基线 +10%、distinct-n ≥ 基线 70%、通用能力护栏集下降 ≤ 1pp。
5. **可解释性检查**：同时报 `chosen_logp` 与 `rejected_logp` 的曲线，二者同时下降即「学会不说话」。

### 5.3 一个典型 bad case

【教学模拟案例】以下数字为示例口径，用于演示方法，非真实实测。

| 现象 | 根因 | 处置 |
| --- | --- | --- |
| DPO 训完后 chosen 与 rejected 的 logprob **同时下降**，模型整体变得不敢说话 | 数据里 rejected 与 chosen 差异太小，梯度主要作用在「压低」一侧 | 加 SFT 辅助项（权重 0.1）、筛掉 margin 过小的对子、把 $\beta$ 从 0.3 降到 0.1，并在验证集持续监控 `chosen_logp`——**这个指标必须和 win rate 一起看** |

---

## 6. 常见坑与排障清单

| # | 现象 | 根因 | 处置 |
| --- | --- | --- | --- |
| 1 | chosen/rejected 概率一起掉 | 缺少 SFT 锚、对子差异小 | 加 SFT 辅助项、筛低 margin 样本、降 $\beta$ |
| 2 | 训 2 epoch 后回答变死板 | 离线偏好过拟合 | epoch=1、加 `label_smoothing` 或换 `loss_type="ipo"` |
| 3 | 长回答越来越占优 | 序列 logprob 求和的长度偏置 | 长度归一化（SimPO 思路 / `sigmoid_norm`）或加长度惩罚 |
| 4 | 线上表现不如离线 | 偏好对来自旧策略，分布不匹配 | 用当前 SFT 模型重新采候选再标，或做一轮迭代 DPO |
| 5 | KL 悄悄超标 | 没有显式 KL 刹车 | 用 k3 估计器监控 $\log\pi_\theta-\log\pi_{ref}$，设 0.05 门禁 |
| 6 | $\pi_{ref}$ 也在更新 | 没冻结 / 没 detach | `no_grad` + 预缓存 logprob，检查参数组 |
| 7 | 换数据集后 $\beta$ 失效 | $\beta$ 与数据尺度耦合 | 每个数据集都扫一次 $\beta$，别直接复用 |
| 8 | prompt 被算进 logprob | 掩码没按回答部分切分 | 构造 mask 时只保留 completion 段 |
| 9 | 预缓存后换了 tokenizer 或模板 | 缓存与当前输入不一致 | 缓存与数据预处理绑定版本号，模板变更后重算 |

---

## 7. 实战任务与验收标准

| 级别 | 任务 | 验收标准 |
| --- | --- | --- |
| 必做 | 独立推完 DPO 公式，说明 $Z(x)$ 为什么消掉 | 推导写全，能解释梯度里 $\sigma(-\beta u)$ 的自适应作用 |
| 必做 | 实现 `dpo_loss` 并跑通单卡 LoRA 1 epoch | 输出 win rate、KL、`chosen_logp` 三类数值；`chosen_logp` 不下降 |
| 进阶 | 扫 $\beta\in\{0.05,0.1,0.3\}$，按验证集 win rate 选 | 给出三组曲线与选择理由 |
| 进阶 | 同一份数据跑 DPO 与 PPO，出对比报告 | 至少含耗时、峰值显存、win rate（带 CI）、可控性四维 |
| 挑战 | 复现「概率同时下降」并用三种手段修复 | 提交修复前后曲线与 `chosen_logp` 对比 |

**交付物**：`code/train_dpo.py` 运行记录、`DPO-PPO对比报告.md`，纳入第 15 篇配方选型依据。

---

## 8. 小结与自检题

**小结**

1. DPO 的关键一步是反解隐式奖励 $r=\beta\log(\pi_\theta/\pi_{ref})+c(x)$，从而把 RL 问题变成分类问题。
2. 梯度推高 chosen、压低 rejected，且越有把握梯度越小；$\beta$ 是 KL 惩罚系数本身，越大越保守。
3. 工程上只需策略 + 冻结参考模型；参考 logprob 可预缓存，但**仅在 DPO 这类固定数据集场景成立**。
4. 代价是离线数据分布敏感、易过拟合、风格调整只能改数据；长期迭代仍是 PPO 更强。
5. 必须同时监控 win rate 与 `chosen_logp`，后者掉了就是「学会不说话」。
6. 变体各解决一个问题：IPO 抗噪声、KTO 免配对、ORPO 单阶段、SimPO 长度归一化 + 无参考模型。

**自检题**

1. 写出 DPO 损失并说明 $\beta$ 变大时策略会怎样。
   > 要点：$\beta$ 大 = KL 惩罚强 = 更贴近 $\pi_{ref}$，更新保守；过小则易跑偏、过拟合偏好噪声。
2. 为什么 $Z(x)$ 能在 BT 模型里消掉？
   > 要点：同一 prompt 下 chosen 与 rejected 的 $Z(x)$ 相同，做差时抵消，所以不需要估计配分函数。
3. chosen 与 rejected 的 logprob 同时下降，怎么修？
   > 要点：加 SFT 辅助项、筛掉低 margin 样本、降 $\beta$、监控 `chosen_logp`。
4. 只有用户好评/差评日志，没有成对偏好，选哪个方法？
   > 要点：KTO（单条好/坏标签）；或先按同一问题聚类构造近似对子再走 DPO。
5. 什么情况下 DPO 会明显输给 PPO？
   > 要点：需要细粒度风格控制、要长期迭代 RM、偏好数据分布与当前策略差距大、且算力充足时。
6. 为什么「预缓存参考模型 logprob」不能用在 PPO 上？
   > 要点：PPO 是 on-policy，每个 step 的 rollout 都是新序列，参考 logprob 只能在 rollout 后在线前向；该技巧只适用于 DPO 这类数据集固定的场景。

---

## 9. 参考资料

- [Direct Preference Optimization: Your Language Model is Secretly a Reward Model (Rafailov et al., 2023)](https://arxiv.org/abs/2305.18290) — DPO 损失、闭式解与隐式奖励的原始推导。
- [A General Theoretical Paradigm to Understand Learning from Human Preferences (Azar et al., 2023)](https://arxiv.org/abs/2310.12036) — IPO：平方损失与固定目标 margin。
- [KTO: Model Alignment as Prospect Theoretic Optimization (Ethayarajh et al., 2024)](https://arxiv.org/abs/2402.01306) — KTO：单条好/坏标签与前景理论损失。
- [ORPO: Monolithic Preference Optimization without Reference Model (Hong et al., 2024)](https://arxiv.org/abs/2403.07691) — ORPO：SFT 与 odds ratio 惩罚的单阶段合并。
- [SimPO: Simple Preference Optimization with a Reference-Free Reward (Meng et al., 2024)](https://arxiv.org/abs/2405.14734) — SimPO：长度归一化奖励与目标 margin。
- [TRL DPOTrainer 文档](https://huggingface.co/docs/trl/dpo_trainer) — `DPOConfig` 现行参数、`loss_type` 取值与多损失组合。
