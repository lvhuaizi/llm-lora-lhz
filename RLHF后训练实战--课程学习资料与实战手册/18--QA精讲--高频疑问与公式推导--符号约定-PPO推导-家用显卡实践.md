# 高频疑问与公式推导精讲：符号约定、公式增量与家用显卡实践

> 本篇是第 06 篇（PPO）与第 07 篇（DPO）的查漏补缺篇。完整推导不在此重复，只保留三样东西：一张不混淆的符号总表、每条公式最容易写错的那一处、以及消费级显卡上到底能跑到哪一步。推导本身请回到第 06 篇 4.1~4.10 与第 07 篇 4.1~4.2。

---

## 1. 学习目标与产出

| 目标 | 可验证动作 |
| --- | --- |
| 统一符号 | 画出符号关系图，指出 $R$ / $r$ / $V$ / $Q$ / $A$ / $\rho$ 各自是序列级还是 token 级，并区分两个同名不同义的 $\beta$ |
| 说出推导的关键一步 | 对四条核心公式，各用一句话说出「最容易写错的是哪里」，而不是重推一遍 |
| 破得掉混淆 | 解释「目标函数 vs 损失函数」「目标 vs 损失聚合」「$\gamma$ vs $\lambda$」「PPO $\beta$ vs DPO $\beta$」四组经典混淆 |
| 配得出家用环境 | 给出 8 / 12 / 24GB 三档显卡的可行方案、取舍与真实配置参数名 |

**产出物**：`公式速推卡.md`（一页纸白板版）、家用显卡实验记录（配置、显存峰值、一条评测结果）。

---

## 2. 符号约定总表

| 符号 | 读法 | 级别 | 在 LLM 里的实体 | 最易混的点 |
| --- | --- | --- | --- | --- |
| $x$ | prompt | 序列 | 用户问题 | 与 $s_t$ 区分 |
| $s_t$ | 状态 | token | prompt + 前 $t-1$ 个 token | 不是「第 $t$ 个 token」 |
| $a_t$ | 动作 | token | 第 $t$ 个 token | — |
| $\tau$ | 轨迹 | 序列 | 一次完整回答 | 常与 $R$ 一起出现 |
| $r_\varphi(x,y)$ | 奖励模型分数 | 序列 | RM 输出标量 | 与逐 token $r_t$ 不同 |
| $r_t$ | 逐 token 奖励 | token | 最后有效 token 加 $r_\varphi$，每位减 KL | 广播写法会重复计罚 |
| $R_t$ | 回报 | token | 从第 $t$ 位起累计奖励 | $\gamma=1$ 时就是剩余总和 |
| $V_\psi(s_t)$ | 状态价值 | token | value model 预测 | 不是「这个 token 的分数」；张量形状 `[B, L+1]` |
| $Q(s_t,a_t)$ | 动作价值 | token | 选了该 token 后的期望回报 | — |
| $A_t=Q-V$ | 优势 | token | 相对好坏，可正可负 | 必须减基线才有意义 |
| $\rho_t$ | 概率比 | token | $\pi_\theta/\pi_{old}$ | 分母是**采样时**策略，不是 $\pi_{ref}$ |
| $\gamma$ / $\lambda$ | 折扣 / GAE 系数 | 标量 | $\gamma=1$，$\lambda=0.95$ | 一个管时间，一个管偏差—方差 |
| $\beta_{\text{PPO}}$ | PPO 的 KL 系数 | 标量 | 默认 0.02，区间 0.01~0.05（动态） | 进**逐 token 奖励**，是奖励尺度的一部分 |
| $\beta_{\text{DPO}}$ | DPO 的 KL 惩罚系数 | 标量 | 默认 0.1，扫 0.05 / 0.1 / 0.3 | 乘在 **logratio 差**上，不是奖励项 |
| $\varepsilon$ | clip 幅度 | 标量 | 教学小模型 0.2，企业级 0.1 | 与 `clip_fraction` 必须成对看 |

**两个 $\beta$ 必须分列**：它们名字相同、量级不同、作用位置不同。$\beta_{\text{PPO}}$ 出现在奖励构造里（$r_t \mathrel{-}= \beta\cdot\widehat{KL}_t$），改它会改变**奖励本身的尺度**；$\beta_{\text{DPO}}$ 出现在损失里（乘在 logratio 差上），改它只改变**梯度大小**。两者都是「越大越保守」，但不能互相套用数值。第 06 篇与第 07 篇各自的超参表以此为准。

```mermaid
flowchart TD
    X["x prompt"] --> S["s_t 状态"]
    S --> A["a_t 动作"]
    A --> PI["π_θ / π_old → ρ_t"]
    S --> V["V(s_t)"]
    A --> Q["Q(s_t,a_t)"]
    Q --> ADV["A_t = Q - V"]
    V --> ADV
    ADV --> L["L_CLIP = min(ρA, clip(ρ)A)"]
    PI --> L
    RM["r_φ(x,y) 序列分"] --> RT["r_t 逐 token 奖励"]
    RT --> DELTA["δ_t = r_t + γV(s_{t+1}) - V(s_t)"]
    DELTA --> ADV
```

---

## 3. 四条公式：只写增量与易错点

### Q1：策略梯度为什么带 $\nabla\log\pi$？

推导见第 06 篇 4.1（log-derivative trick $\nabla P=P\nabla\log P$，配合 $\log P(\tau\mid\theta)=\sum_t\log\pi_\theta(a_t\mid s_t)$）。

**本篇要补的两点**：

- **易错点**：把 $R(\tau)$ 也对 $\theta$ 求导。奖励来自 RM 或判题器，与策略参数无关，梯度里必须视为常数（实现上 `detach` 或放进 `no_grad`）。
- **符号**：目标函数 $J$ 要**最大化**，框架里的 `loss` 是它的相反数；`loss` 为负不代表训练出错。

### Q2：减基线为什么不引入偏差？那 GRPO 的组内归一化呢？

无偏性证明见第 06 篇 4.2：$b(s)$ 只依赖状态时，$\mathbb{E}_{a\sim\pi}[\nabla\log\pi(a\mid s)b(s)]=b(s)\nabla 1=0$。

**本篇要补的区分**：

- **减基线是安全的**：只降方差，不改梯度期望。$b(s_t)=V_\psi(s_t)$ 是可选的方差缩减手段，不是数学前提。
- **除以 std 不安全**：GRPO 的 $A_i=(r_i-\mathrm{mean})/\mathrm{std}$ 里，std 携带题目难度信息，简单题（全对/全错）std 极小，优势被放大到极端值——这是**引入**难度偏置而不是消除它。Dr. GRPO（arXiv:2503.20783）的修正就是只减均值、不除 std，并把长度归一化改为除以常数。第 06 篇 4.10 与第 09 篇展开。
- 因此「均值基线有偏」的说法是错的；有偏的是 std 归一化与长度归一化。

### Q3：GAE 递推为什么必须倒序？实现怎么自检？

公式见第 06 篇 4.3：$\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$，$A_t=\delta_t+\gamma\lambda A_{t+1}$。

**本篇要补的实现约定**：

- `values` 的形状是 **`[B, L+1]`**，最后一位是 bootstrap 项 $V(s_L)$；按 `[B, L]` 实现会在取 `values[:, t+1]` 时越界，`returns` 也会与 `adv` 形状不匹配。`returns = adv + values[:, :L]`。
- **自检动作**：断言最后一个**有效** token 位上 `adv == delta`（递推起点没有后续项）。有 padding 时不能直接取 `adv[:, -1]`——那是填充位，必须按掩码取最后有效位置，例如 `mask.long().cumsum(1).argmax(1)`。
- 归一化同理：`adv[mask.bool()].std()`，不要用整张量的 `adv.std()`。

### Q4：DPO 的 $Z(x)$ 为什么能消掉？

推导见第 07 篇 4.1：由 $\pi^*(y\mid x)=\frac{1}{Z(x)}\pi_{ref}(y\mid x)\exp\big(\frac{r(x,y)}{\beta}\big)$ 反解得 $r(x,y)=\beta\log\frac{\pi^*(y\mid x)}{\pi_{ref}(y\mid x)}+\beta\log Z(x)$，代入 Bradley-Terry 后同一 prompt 的两个回答共享 $Z(x)$，做差即抵消，因此无需估计配分函数。

**本篇要补的两点**：

- **$\beta$ 的语义**：$\beta$ 是 KL 惩罚系数本身，越大越保守。它出现在 $\exp(r/\beta)$ 的分母上，只是「同一份奖励、$\beta$ 越大策略变化越小」的另一种写法，**不改变「越大越保守」**。把 $\beta$ 定义成「KL 约束强度的倒数」是错的。
- **$\pi_{old}$ 与 $\pi_{ref}$ 的分工**：前者是采样时的策略快照，撑起重要性采样（$\rho_t$ 的分母）；后者是冻结的 SFT 模型，提供 KL 锚点与回滚基线。把两者混用会让 clip 与 KL 两套约束同时失效。

### Q5：四组经典混淆

| 混淆 | 澄清 |
| --- | --- |
| 目标函数 vs 损失函数 | $J$ 要最大化，框架里 `loss = -J`；loss 为负不代表训练错 |
| 目标 vs 损失聚合 | 同一个 `policy_loss` 张量，token-level 与 sequence-level 平均带来不同长度偏置（第 06 篇 4.9） |
| $\gamma$ vs $\lambda$ | $\gamma$ 是时间折扣，语言模型取 1；$\lambda$ 是 GAE 的偏差—方差旋钮，取 0.95 |
| PPO $\beta$ vs DPO $\beta$ | 前者进奖励（0.01~0.05），后者进损失（0.1）；都是越大越保守，但量级与作用位置不同 |

---

## 4. 家用显卡能跑到哪一步

| 显存 | 可行方案 | 关键配置 | 不建议 |
| --- | --- | --- | --- |
| 8GB | 1.5B 级 QLoRA（4bit）SFT / DPO | `max_length=512`、batch=1、梯度累积 | 任何在线 RL |
| 12GB | 1.5B~3B LoRA SFT / DPO / 拒绝采样微调 | bf16、offload、梯度检查点 | 7B 全参 |
| 24GB | 7B QLoRA（4bit）SFT / DPO；1.5B LoRA-PPO | ref/reward CPU offload、$K=2$ | 7B 全参 PPO |
| 4×80GB | 7B 全参 PPO / GRPO | FSDP / ZeRO-3 | — |

注意 24GB 那一行是 **QLoRA（4bit 量化底座 + LoRA adapter）**，不是纯 LoRA：一旦打开 `load_in_4bit`，底座权重就被量化了，显存与速度口径都要按 QLoRA 算。

```python
# 24GB 跑 7B QLoRA-DPO 的最小配置
# 参数名以 _API核实.md 与实际安装版本为准，升级 TRL/transformers 后需重新核对
from transformers import BitsAndBytesConfig
from peft import LoraConfig
from trl import DPOConfig

bnb = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype="bfloat16", bnb_4bit_use_double_quant=True,
)
peft_cfg = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],   # attention + MLP 全部线性层
)
args = DPOConfig(
    output_dir="out-dpo-qlora", loss_type=["sigmoid"], beta=0.1,
    learning_rate=1e-5, max_length=768,
    per_device_train_batch_size=1, gradient_accumulation_steps=8,
    precompute_ref_log_probs=True,   # 仅 DPO 等固定数据集场景成立
    optim="paged_adamw_8bit", gradient_checkpointing=True, bf16=True,
)
```

**三条实践结论**：

1. 家用环境优先做 SFT / DPO / 拒绝采样微调。这三步覆盖了大部分可离线完成的对齐工作；在线 RL 的收益取决于奖励信号质量与算力预算，不是「必做的一步」。
2. PPO 的瓶颈是四模型常驻而非算法本身（显存口径见第 06 篇 3.1）。家用卡上现实的选择是 1.5B + LoRA，并把 ref / reward offload 到 CPU。
3. **把 $\pi_{ref}$ 的 logprob 预计算成数据字段，只在 DPO 这类数据集固定的场景成立**。on-policy PPO 每个 step 的 rollout 都是新序列，参考 logprob 无法提前算好，必须在 rollout 之后在线前向；此时省显存要靠 offload、量化或直接换 GRPO 系算法，而不是预缓存。TRL 侧对应的真实参数是 `DPOConfig(precompute_ref_log_probs=True)`，它属于 DPO，不属于 PPO。

---

## 5. 面试高频追问速答

| 追问 | 30 秒答法 |
| --- | --- |
| PPO 为什么用 clip 而不是直接约束 KL？ | clip 在概率比上直接截断梯度，实现简单且只惩罚「朝有利方向走太远」；KL 仍保留作全局监控与早停，两者互补 |
| RLHF 和 RLVR 数学上一样吗？ | 策略梯度部分完全一样，差别只在奖励来源：学出来的 RM vs 写出来的判题器；后者无偏好噪声但只覆盖可判定任务 |
| 为什么 $\gamma=1$ 却还要 $\lambda$？ | $\gamma$ 管时间折扣，语言模型没有「越往后越不重要」；$\lambda$ 管 GAE 的偏差—方差权衡，与时间无关 |
| DPO 会输给 PPO 的场景？ | 需要细粒度风格控制、要长期迭代 RM、偏好数据与当前策略分布差距大，且算力充足 |
| SFT 忘得快还是 RL 忘得快？ | 多 epoch SFT 在固定窄数据上记忆化，通用能力掉得快；RL 在 on-policy 分布上小步更新 + KL 锚点，隐式正则更强 |
| reward 涨了模型却变差，怎么查？ | 按 KL → 长度 → 对抗集 → 多样性 → 人工评测的顺序查，先查便宜的；多数是 RM 长度偏置或越权被绕开 |
| 为什么监控 KL 要用 k3 而不是 k1？ | k1 $=\log\pi_\theta-\log\pi_{ref}$ 无偏但可正可负；k3 $=\exp(d)-1-d$（$d=\log\pi_{ref}-\log\pi_\theta$）恒非负、方差小。对 k1 取绝对值会系统性高估 |

---

## 6. 常见坑与排障清单

| # | 现象 | 根因 | 处置 |
| --- | --- | --- | --- |
| 1 | 推导里对 $R(\tau)$ 求了导 | 误以为奖励依赖参数 | RM/环境给分与 $\theta$ 无关，只有 $P(\tau\mid\theta)$ 可导 |
| 2 | 减基线后梯度方向变了 | 写成 $A=V-Q$ | 检查符号：$A=Q-V$，正优势要推高 $\log\pi$ |
| 3 | GAE 优势全错 | 正序递推；或 `values` 按 `[B, L]` 实现 | 倒序，并断言最后有效 token 位 `adv == delta` |
| 4 | $r_t$ 广播后又逐位惩罚 | 序列分数与 KL 重复计 | 最后有效 token 加 $r_\varphi$，每位只减一次 KL |
| 5 | 家用卡 OOM | 常驻两个 7B | DPO 用 `precompute_ref_log_probs=True`；PPO 只能 offload / 量化 / 换小模型 |
| 6 | $\beta$ 换个数据集就失效 | 与 RM 输出尺度或数据尺度耦合 | 归一化 RM 分数；每个数据集重扫 $\beta$ |
| 7 | 把 $\pi_{old}$ 当成 $\pi_{ref}$ | 两个锚点混淆 | 前者管数据来源，后者管对齐距离（见第 02 篇） |
| 8 | 用 k1 监控 KL，值偏小甚至为负 | 估计器选错 | 监控一律用 k3，k1 只进奖励项 |

---

## 7. 实战任务与验收标准

| 级别 | 任务 | 验收标准 |
| --- | --- | --- |
| 必做 | 白板默写四条公式的关键一步（不必重推全文） | 说出 log-derivative、减基线无偏性、GAE 倒序与形状约定、DPO 的 $Z(x)$ 相消；能答 Q5 四组混淆 |
| 必做 | 在自有显卡上跑通一档可行方案 | 提交配置、显存峰值与一条评测结果 |
| 进阶 | 在 DPO 上实现预缓存参考 logprob 并对比显存 | 显存下降可量化，输出与不预缓存时一致 |
| 挑战 | 抽一道面试追问做 3 分钟讲解并回看 | 含结论、公式依据、一个自己项目里的数字 |

**交付物**：`公式速推卡.md`、家用显卡实验记录。

---

## 8. 小结与自检题

**小结**

1. 符号先分「序列级 / token 级」，多数推导错误源于混用；两个 $\beta$ 必须分列。
2. 四条公式的关键一步：log-derivative（$R$ 不求导）、减基线无偏（但 std 归一化有偏）、GAE 倒序 + `[B, L+1]`、$Z(x)$ 相消。
3. 四组混淆：目标 vs 损失、目标 vs 损失聚合、$\gamma$ vs $\lambda$、PPO $\beta$ vs DPO $\beta$。
4. 家用显卡优先 SFT / DPO / 拒绝采样；预缓存参考 logprob 只适用于 DPO，PPO 只能在线前向。
5. 面试答法要「结论 + 公式依据 + 自己项目里的实证数字」三件套。

**自检题**

1. 证明减基线不改变梯度期望，并说明 GRPO 的组内归一化为什么不同。
   > 要点：$b(s)\sum_a\nabla\pi=b(s)\nabla 1=0$，只降方差不引入偏差；除以 std 会把难度信息放大，属于引入偏置（Dr. GRPO 去 std）。
2. 为什么 GAE 末位 $A_T=\delta_T$ 可作为实现自检？有 padding 时怎么取？
   > 要点：递推从末位起、无后续项；不等说明写成了正序或漏了 bootstrap 项。必须按掩码取最后有效 token 位，不能取 `[:, -1]`。
3. DPO 为什么不需要估计 $Z(x)$？$\beta$ 变大策略会怎样？
   > 要点：同一 prompt 的 chosen/rejected 共享 $Z(x)$，BT 做差时相消；$\beta$ 是 KL 惩罚系数本身，越大越贴近 $\pi_{ref}$。
4. 24GB 卡想做对齐，最现实的路线是什么？
   > 要点：7B 4bit QLoRA-DPO（可开 `precompute_ref_log_probs`），或 1.5B LoRA-PPO + ref/reward offload；不做 7B 全参 PPO。
5. $\pi_{old}$ 与 $\pi_{ref}$ 各管什么？能否把后者的 logprob 预缓存给 PPO 用？
   > 要点：$\pi_{old}$ 是采样时策略快照，撑起重要性采样；$\pi_{ref}$ 是冻结 SFT 模型，提供 KL 锚点与回滚基线。PPO 每步 rollout 都是新序列，参考 logprob 无法预缓存。

---

## 9. 参考资料

- [Proximal Policy Optimization Algorithms (Schulman et al., 2017)](https://arxiv.org/abs/1707.06347) — CLIP 目标与截断概率比。
- [High-Dimensional Continuous Control Using Generalized Advantage Estimation (Schulman et al., 2015)](https://arxiv.org/abs/1506.02438) — $\delta_t$ 与 GAE 递推的原始定义。
- [Direct Preference Optimization: Your Language Model is Secretly a Reward Model (Rafailov et al., 2023)](https://arxiv.org/abs/2305.18290) — 闭式解、$Z(x)$ 相消与 $\beta$ 的语义。
- [Understanding R1-Zero-Like Training: A Critical Perspective (Liu et al., 2025)](https://arxiv.org/abs/2503.20783) — std 归一化与长度归一化引入的偏置，用于区分「减基线无偏」与「除 std 有偏」。
- [TRL DPOTrainer 文档](https://huggingface.co/docs/trl/dpo_trainer) — `precompute_ref_log_probs`、`loss_type`、`beta` 等现行参数名。
- [bitsandbytes 文档](https://huggingface.co/docs/bitsandbytes) — `load_in_4bit`、`paged_adamw_8bit` 等量化与优化器选项。
- [PEFT 文档](https://huggingface.co/docs/peft) — `LoraConfig` 的 `target_modules`、`r`、`lora_alpha` 约定。
