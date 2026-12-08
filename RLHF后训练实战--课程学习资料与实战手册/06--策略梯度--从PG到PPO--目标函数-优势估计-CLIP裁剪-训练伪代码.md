# 从策略梯度到 PPO：目标函数、优势估计、CLIP 裁剪与训练伪代码

> 本篇解决一个问题：奖励模型只给一条回答的**一个标量分数**，如何变成每个 token 上可反向传播的梯度，并被约束在「不跑偏」的范围内。前置见第 02 篇（KL、优势）与第 04 篇（奖励模型）；第 07 篇给不依赖奖励模型的路线，第 09 篇给去掉 value model 的 GRPO。

---

## 1. 学习目标与产出

| 目标 | 可验证动作 |
| --- | --- |
| 说清数据流 | 画出一次 PPO 更新中四个模型各被调用几次、每步张量形状 |
| 推得动公式 | 从 $J(\theta)=\mathbb{E}[R(\tau)]$ 独立推出 REINFORCE 梯度，解释负号、baseline、GAE 各自解决什么 |
| 改得动代码、排得了故障 | 读懂并修改 rollout、逐 token 奖励、GAE、clip loss、loss 聚合五段代码；看到 reward 涨但回答变短、KL 爆炸、clip fraction 归零，能定位到超参或数据环节 |

**产出物**：可复现的 PPO 最小工程，对应 `code/train_ppo.py`（transformers 手写的最小 PPO 循环，含 `--aggregation`、`--kl_threshold`、`--beta_adapt`）与 `code/common.py`（`sequence_logprob`、`masked_mean`、`approx_kl`、`compute_gae`、`wilson_ci`）。经典 PPO 框架侧用 **veRL**（`verl.trainer.main_ppo`，`algorithm.adv_estimator=gae`）或 OpenRLHF，第 16 篇给完整命令。

**前置依赖**：完成第 03 篇 SFT 与第 04 篇奖励模型；了解 KL 散度。

---

## 2. 核心概念与符号约定

batch 为 $B$，回答 token 数为 $L$，词表为 $V$。

| RL 概念 | 在 LLM 里是什么 | 形状 |
| --- | --- | --- |
| 状态 $s_t$ | prompt + 已生成的 $t-1$ 个 token | `[B, t]` |
| 动作 $a_t$ | 第 $t$ 个要生成的 token | `[B]` |
| 策略 $\pi_\theta(a_t\mid s_t)$ | 被训练的模型本体 | logits `[B, L, V]` |
| 参考策略 $\pi_{ref}$ | 冻结的 SFT 模型，算 KL 用 | 同上，`no_grad` |
| 采样策略 $\pi_{old}$ | 上一 step 末 $\pi_\theta$ 的快照，rollout 由它产生 | 与 $\pi_\theta$ 同构 |
| 轨迹 $\tau$ | 一次完整回答 | `[B, L]` |
| 奖励 $r_\varphi(x,y)$ | RM 对整条回答的分数，**序列级标量** | `[B]` |
| 逐 token 奖励 $r_t$ | 最后有效 token 加 $r_\varphi$，每位减 KL 惩罚 | `[B, L]` |
| 回报 $R_t$ | 从第 $t$ 位往后的累计奖励，$\gamma=1$ | `[B, L]` |
| 价值 $V_\psi(s_t)$ | value model 预测的后续期望得分 | `[B, L+1]`（含 bootstrap 位） |
| 优势 $A_t=Q-V$ | 该 token 相对当前状态平均水平的优劣 | `[B, L]` |
| 概率比 $\rho_t$ | $\pi_\theta/\pi_{old}$ | `[B, L]` |

**三个易混点**：① **目标函数 ≠ 损失函数**——$J(\theta)$ 要最大化，框架里的 `loss` 是其相反数，为负不代表出错；② **RLHF 与 RLVR 数学几乎一样**，差别只在奖励来自学出来的 RM 还是写出来的判题器（第 09 篇展开）；③ **$\gamma$ 在语言模型里取 1**，GAE 的 $\lambda$ 必须保留，它管偏差—方差权衡。

---

## 3. 两条必须记住的流程图

### 3.1 三阶段与四模型显存布局

```mermaid
flowchart LR
    A["标注数据<br/>指令对 + 偏好对"] --> B["阶段1 SFT<br/>得到 π_SFT"]
    B --> C["阶段2 奖励模型<br/>r_φ(x,y)"]
    B --> D["阶段3 PPO<br/>π_θ 初始化自 π_SFT"]
    C --> D
    B -.冻结作为参考.-> E["π_ref"]
    E -.逐 token KL.-> D
    C -.序列打分.-> D
    D --> F["对齐后模型<br/>上线评测"]
    subgraph MEM["PPO 单步常驻显存"]
        D
        E
        C
        G["value model V_ψ"]
    end
```

**显存估算口径**（bf16 + AdamW，参数量 $P$，单位字节）：

$$\text{可训练模型} \approx \underbrace{2P}_{\text{bf16 权重}} + \underbrace{4P}_{\text{fp32 主权重}} + \underbrace{8P}_{m,v} + \underbrace{2P}_{\text{梯度}} = 16P,\qquad \text{纯推理模型} \approx 2P$$

7B 全参单个可训练模型约 112GB；policy 与 value 各带优化器状态，再加 ref 与 reward 两个推理模型，常驻约 $16P\times2+2P\times2=36P$，远超单卡。因此只有三条路：多卡 FSDP/ZeRO-3 分片、LoRA（优化器状态按 adapter 计）、ref/reward offload。GRPO 受欢迎的**第一动机**就是砍掉 value model。

### 3.2 单个 PPO step 的数据流

```mermaid
flowchart TD
    P["采样 B 条 prompt"] --> R["用 π_old 生成 K 条回答<br/>on-policy rollout<br/>记录 logπ_old"]
    R --> S["奖励模型打分 r_φ(x,y)<br/>得到 [B] 标量"]
    R --> K["π_ref 计算 logπ_ref<br/>逐 token KL 惩罚"]
    S --> T["构造逐 token 奖励 r_t<br/>最后有效 token 加 r_φ<br/>每位减 β·KL"]
    K --> T
    T --> G["value model 出 V(s_t)<br/>形状 [B, L+1]<br/>倒序递推 GAE 得 A_t 与 returns"]
    G --> N["batch 内优势归一化<br/>只统计有效 token"]
    N --> C["ρ = exp(logπ_θ - logπ_old)<br/>clip 到 [1-ε, 1+ε]<br/>算 policy loss"]
    G --> V["value loss = MSE(V[:, :L], returns)"]
    C --> L["total = policy + c_v·value - c_e·entropy"]
    V --> L
    L --> U["minibatch × n_epoch 更新 π_θ, V_ψ"]
    U -->|"下一 step：π_old ← π_θ"| R
```

**为什么必须 on-policy**：$\rho_t$ 的分母是采样时的 $\pi_{old}$；拿旧数据反复训，$\rho_t$ 远离 1，重要性采样前提失效。PPO 允许同一批 rollout 复用 `n_epoch` 次（2~4），正因 clip 把偏离锁在 $\varepsilon$ 内。

---

## 4. 推导与伪代码

### 4.1 从目标函数到 REINFORCE

$$J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta}\big[R(\tau)\big]=\sum_\tau P(\tau\mid\theta)\,R(\tau)$$

$R(\tau)$ 与 $\theta$ 无关，只有 $P(\tau\mid\theta)$ 可导。用 **log-derivative trick** $\nabla P = P\,\nabla\log P$，并代入 $\log P(\tau\mid\theta)=\sum_t\log\pi_\theta(a_t\mid s_t)$：

$$\nabla J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta}\Big[\sum_{t=1}^{T}\nabla_\theta\log\pi_\theta(a_t\mid s_t)\,R(\tau)\Big]$$

写成可反向传播的 `loss`（注意负号）：

$$\mathcal{L}_{\text{REINFORCE}}=-\frac{1}{B}\sum_{i=1}^{B}\sum_{t=1}^{T_i} \log\pi_\theta(a_t^i\mid s_t^i)\cdot R(\tau^i)$$

**$\log\pi$ 是「该 token 被选中的对数概率」，$R$ 是它的权重**：整条回答得分高，其中所有 token 的对数概率都被推高。**常见错误**是把 $R(\tau)$ 也对 $\theta$ 求导——它必须视为常数。

### 4.2 为什么一定要减 baseline

用整条序列的 $R(\tau)$ 加权每个 token 方差极大：同批分数集中在高分段，所有 token 都被往上推，模型学不到「哪个 token 才关键」。减去只依赖状态的基线 $b(s_t)$：

$$\nabla J=\mathbb{E}\Big[\sum_t \nabla\log\pi_\theta(a_t\mid s_t)\cdot\big(R_t-b(s_t)\big)\Big]$$

**无偏性证明**：

$$\mathbb{E}_{a\sim\pi_\theta}\big[\nabla\log\pi_\theta(a\mid s)\,b(s)\big]
=b(s)\sum_a\nabla\pi_\theta(a\mid s)=b(s)\,\nabla 1=0$$

所以减基线不改变梯度期望，只把权重从「绝对分数」变成「相对好坏」$A_t=Q(s_t,a_t)-V(s_t)$，方差大幅下降；工程上取 $b(s_t)=V_\psi(s_t)$。直觉：平均 8 分、这次 8.2 分，$A=+0.2$ 温和推高；不减基线是 $+8.2$，梯度放大 40 倍。

### 4.3 GAE：把偏差和方差调成一个旋钮

$$\delta_t=r_t+\gamma V(s_{t+1})-V(s_t),\qquad
A_t^{\text{GAE}(\gamma,\lambda)}=\sum_{l=0}^{T-t}(\gamma\lambda)^l\,\delta_{t+l}
\ \Longleftrightarrow\ A_t=\delta_t+\gamma\lambda A_{t+1}$$

必须**倒序**算，因为 $A_t$ 依赖 $A_{t+1}$。$\lambda\to0$ 偏向单步 TD（低方差高偏差），$\lambda\to1$ 接近蒙特卡洛回报（高方差低偏差），工程取 0.95。两个必须钉死的形状约定：`values` 是 **`[B, L+1]`**（前 $L$ 位为 $V(s_0)\dots V(s_{L-1})$，第 $L$ 位是 bootstrap 项 $V(s_L)$，循环里取 `values[:, t+1]` 才不越界）；`returns = adv + values[:, :L]`，形状 `[B, L]`。

```python
import torch

def compute_gae(rewards, values, mask, gamma=1.0, lam=0.95):
    """rewards [B, L]；values [B, L+1]（末位为 bootstrap）；mask [B, L]。返回 adv、returns，均 [B, L]。"""
    B, L = rewards.shape
    if values.shape != (B, L + 1):
        raise ValueError(f"values 应为 [B, L+1]，实际 {tuple(values.shape)}")
    adv = torch.zeros_like(rewards)
    last = torch.zeros(B, device=rewards.device, dtype=rewards.dtype)
    for t in reversed(range(L)):                                    # 倒序，别写成正序
        delta = rewards[:, t] + gamma * values[:, t + 1] - values[:, t]
        last = delta + gamma * lam * last * mask[:, t]              # padding 位不向后传播
        adv[:, t] = last
    adv = adv * mask
    returns = adv + values[:, :L]                                   # 与 adv 同形
    return adv, returns
```

**自检动作**：断言最后一个**有效** token 位上 `adv == delta`（递推起点无后续项）；须按掩码取最后有效位，直接取 `[:, -1]` 会拿到填充位。

### 4.4 PPO 的 clip：不用 KL 也能约束步长

概率比**在 log 空间算**，先 exp 再除会在 fp16 下溢出：

$$\rho_t(\theta)=\exp\big(\log\pi_\theta-\log\pi_{old}\big),\qquad
L^{\text{CLIP}}=\mathbb{E}\Big[\min\big(\rho_t A_t,\ \mathrm{clip}(\rho_t,1-\varepsilon,1+\varepsilon)\,A_t\big)\Big]$$

| 情况 | $\min$ 选到哪一项 | 效果 |
| --- | --- | --- |
| $A_t>0$ 且 $\rho_t>1+\varepsilon$ | 被截断项 | 好动作已推得够多，不再给梯度 |
| $A_t<0$ 且 $\rho_t<1-\varepsilon$ | 被截断项 | 坏动作已压得够低，不再给梯度 |
| $A_t>0$ 且 $\rho_t<1$ | 未截断项 | 继续推高，允许追赶 |
| $A_t<0$ 且 $\rho_t>1$ | 未截断项 | 继续压低，允许纠错 |

即 **clip 只惩罚「朝有利方向走得太远」，不阻碍往回纠错**。$\varepsilon$ 取 0.1~0.2；`clip_fraction` 健康区间 0.1~0.3，>0.5 说明学习率过大，≈0 说明更新太保守。

### 4.5 KL 估计器：k1 进奖励，k3 进监控

奖励项与监控指标用**不同估计器**（统一签名 `approx_kl(logp, logp_ref, mask)`，`estimator` 为可选关键字）：**k1** $=\log\pi_\theta-\log\pi_{ref}$ 无偏但单样本可正可负，适合进奖励；**k3** $=\exp(\log\pi_{ref}-\log\pi_\theta)-1-(\log\pi_{ref}-\log\pi_\theta)$ 恒非负、方差小，适合监控与门禁。**禁止**对 k1 取绝对值「保证非负」——那会系统性高估 KL。

```python
def approx_kl(logp, logp_ref, mask, estimator="k3"):
    """logp / logp_ref / mask 均 [B, L]，返回 [B, L]（padding 位为 0）。"""
    if estimator == "k1":
        kl = logp - logp_ref                       # 无偏，可正可负
    elif estimator == "k3":
        d = logp_ref - logp
        kl = torch.expm1(d) - d                    # exp(d)-1-d ≥ 0，数值稳定
    else:
        raise ValueError(f"未知的 KL 估计器: {estimator}")
    return kl * mask
```

`masked_mean(x, mask)` 与 `sequence_logprob(logits, labels, mask, average)` 放在 `code/common.py`：前者只对有效 token 求均值，后者在移位后对回答部分求和（`average=True` 时长度归一化）。

### 4.6 逐 token 奖励构造：RM 分放最后一个有效 token

规则：**KL 惩罚逐位**，**RM 分数只加在最后一个有效 token（EOS 位）**。写 `r_t[:, -1] = rm_score` 是错的——padding 时张量末位是填充位。

```python
def build_token_rewards(rm_score, logp, logp_ref, mask, beta):
    """rm_score [B]；logp / logp_ref / mask [B, L]；beta 默认 0.02（区间 0.01~0.05）。返回 [B, L]。"""
    r = -beta * approx_kl(logp, logp_ref, mask, estimator="k1")     # 逐位 KL 惩罚
    # 最后有效 token 下标：掩码为 0/1 且自某位起连续为 1（右 padding 天然满足）
    last_idx = mask.long().cumsum(dim=1).argmax(dim=1)              # [B]
    r = r.scatter_add(1, last_idx.unsqueeze(1), rm_score.to(r.dtype).unsqueeze(1))
    return r * mask
```

### 4.7 完整的 loss 组合

```python
# logits [B, L, V]；logp_new / logp_old / adv / returns / mask [B, L]；values [B, L+1]
rho = torch.exp(logp_new - logp_old)                        # log 空间相减
unclipped = rho * adv
clipped = torch.clamp(rho, 1.0 - eps, 1.0 + eps) * adv
policy_loss = -torch.min(unclipped, clipped)                # 最大化 J ⇒ 最小化 -J
value_loss = (values[:, :L] - returns).pow(2)               # [B, L]，与 returns 同形
entropy = torch.distributions.Categorical(logits=logits).entropy()   # [B, L]

loss = (masked_mean(policy_loss, mask)
        + vf_coef * masked_mean(value_loss, mask)
        - ent_coef * masked_mean(entropy, mask))

optimizer.zero_grad(set_to_none=True)
loss.backward()
torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
optimizer.step()                                            # 逐参数更新；不要把 loss 直接传给 step()
```

`Categorical(logits=...)` 在 `[B, L, V]` 上算熵很占显存；OOM 时只对 minibatch 子集算熵，或设 `ent_coef=0`。

### 4.8 完整训练循环
```python
for step in range(max_steps):
    prompts = sampler.next_batch(B)                                  # ① 取题
    with torch.no_grad():
        seq, logp_old, mask = rollout(policy_old, prompts, K)        # ② on-policy 采样
        rm_score = reward_model.score(prompts, seq)                   # ③ 序列级打分 [B]
        logp_ref = ref_model.logprobs(seq)                           # ④ 参考策略 [B, L]
        values = value_model(seq)                                    # ⑤ 价值估计 [B, L+1]

    r_t = build_token_rewards(rm_score, logp_old, logp_ref, mask, beta)   # ⑥
    adv, returns = compute_gae(r_t, values, mask)                        # ⑦ 倒序 GAE

    valid = mask.bool()                                               # 归一化只统计有效 token
    adv = (adv - adv[valid].mean()) / (adv[valid].std() + 1e-8) * mask

    for epoch in range(n_epoch):                                      # ⑧ 同一批 rollout 复用 2~4 次
        for mb in minibatches(B * K, micro_batch_size):
            logp_new = policy_logprob(policy, seq[mb], mask[mb])      # 可导前向
            loss = ppo_loss(logp_new, logp_old[mb], adv[mb],
                            returns[mb], values[mb], mask[mb])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()                                          # ⑨ 同时更新 π_θ 与 V_ψ

    kl_mean = masked_mean(approx_kl(logp_new, logp_ref, mask, "k3"), mask).item()
    if kl_mean > kl_threshold:        # 放量门禁 0.05，预警带 0.05~0.1；按滑动平均触发，非每步
        beta = min(beta * 1.5, beta_max)
    policy_old.load_state_dict(policy.state_dict())                   # ⑩ 同步 π_old
```

`code/train_ppo.py` 是上述循环的可运行版：`--aggregation {token,sequence,fixed}`、`--kl_threshold`、`--beta_adapt`。

### 4.9 loss 聚合：一个能悄悄毁掉模型的细节

| 聚合方式 | 做法 | 隐含偏置 | 适用 |
| --- | --- | --- | --- |
| token-level mean | 所有有效 token 一起平均 | 长回答权重大，模型倾向越写越长 | 长思维链 / 推理任务，奖励与长度正相关 |
| sequence-level mean | 序列内部先平均，再对 batch 平均 | 长短回答等权 | 客服、摘要等要求简洁的对齐任务 |
| 固定长度归一化 | 除以常数 $L_{\max}$ 而非实际长度 | 保留长度信号但不放大 | 需要稳定 loss 尺度的对比实验 |

这是「公式全对、训出来却越来越啰嗦」的常见根因。教学项目默认 sequence-level。

### 4.10 GRPO 及其修正：std 归一化不是免费的

对同一 prompt 采样 $K$ 条回答，用**组内统计量**替代 $V(s_t)$ 作基线，四模型降为三模型（policy / ref / reward）：

$$A_i=\frac{r_i-\mathrm{mean}(\mathbf r)}{\mathrm{std}(\mathbf r)+\epsilon},\qquad i=1\dots K$$

**「除以 std 天然去掉难度偏置」是错误断言。** Dr. GRPO（arXiv:2503.20783）指出：组内 std 携带难度信息——简单题全对或全错时 std 很小，除以它会把优势放大到极端值；难题 std 大，优势被压缩。结果是**难度偏置被引入而非消除**；按 token 数的长度归一化还会带来长度偏置，模型倾向把错答案写得更长来稀释损失。

| 修正 | 做法 | 解决的问题 |
| --- | --- | --- |
| Dr. GRPO | 只减均值不除 std；长度归一化改为除以常数 | 难度偏置、长度偏置 |
| DAPO：clip-higher | 上界 $\varepsilon_{\text{high}}$ 调大（如 0.28），下界不变 | 熵坍塌，低概率 token 得不到探索 |
| DAPO：动态采样 | 过滤组内全对/全错的 prompt，只留有梯度的样本 | 有效样本率下降、梯度方差变大 |
| DAPO：token-level loss + 超长整形 | 按全局 batch 活跃 token 数归一化；截断回答给惩罚而非丢弃 | 序列级平均的长度偏置、截断样本被误罚 |

**选型判断**：奖励可程序化验证 → 优先 GRPO 系；奖励来自人类偏好 → 保留 value model 的 PPO 更稳妥（第 09 篇给完整配方）。

---

## 5. 业务实战：智能客服「更专业、不啰嗦」的偏好对齐

### 5.1 从业务指标倒推技术目标

【教学模拟案例】数字为示例口径，用于演示方法，非真实实测。

| 业务指标 | 现状 | 上线目标 | 对应到 RL 的什么 |
| --- | --- | --- | --- |
| 一次解决率 | 71% | ≥ 74% | 奖励模型「正确性」维度 |
| 平均回复字数 | 320 字 | 下降 20% 且解决率不降 | 抑制长度偏置、sequence-level 聚合 |
| 话术合规率 | 93% | ≥ 99% | 「合规」一票否决项进奖励 |

### 5.2 数据从哪来、怎么标

1. 历史工单抽 2 万条真实问题，脱敏后按意图分 8 类。
2. 专家改写 3000 条高质量回答做 SFT——**SFT 没做稳就上 PPO，必然跑偏**。
3. 同一问题生成两条候选，按第 04 篇四维（正确性 / 简洁度 / 合规 / 泄露）打分选优，形成 8000 对偏好数据；RM 验证集 pairwise accuracy ≥ 0.75 才可进入 PPO。

### 5.3 训练配置（教学小模型 / 企业级两套）

以下阈值为教学项目默认值，换数据集需重新标定。

| 超参 | 教学小模型 1×24GB（LoRA, 1.5B） | 企业级 4×80GB（全参, 7B） | 调它的依据 |
| --- | --- | --- | --- |
| 学习率 | 1e-5 ~ 5e-5 | 5e-7 ~ 2e-6 | `clip_fraction` 是否落在 0.1~0.3 |
| $\varepsilon$（clip） | 0.2 | 0.1 | 模型越大步长越要收 |
| $\beta$（KL 系数） | 0.02，区间 0.01~0.05 动态 | 同 | KL 曲线；超预警带时 $\beta\times1.5$（滑动平均触发） |
| $\gamma$ / $\lambda$ | 1.0 / 0.95 | 同 | 语言模型不用时间折扣 |
| $K$（每 prompt 采样数） | 2~4 | 4~8 | 显存与基线稳定性权衡 |
| batch / minibatch | 16 / 4 | 128 / 32 | 优势归一化需要足够样本 |
| `n_epoch` | 2 | 2~4 | 超过 4 退化为离线策略 |
| `max_new_tokens` | 256 | 512~1024 | 覆盖 95% 分位的真实回答长度 |
| `vf_coef` / `ent_coef` | 0.1 / 0~0.01 | 同 | value loss 是否收敛、是否需要探索 |
| loss 聚合 | sequence-level | 客服 sequence-level；长 CoT 用 token-level | 长度偏置方向 |

### 5.4 上线前验收

统一门禁（八项合取，口径见第 19 篇）在本场景的落地：**G3** $KL(\pi_\theta\Vert\pi_{ref})\le0.05$（k3 监控），预警带 0.05~0.1；**G4** 长度 P95 ≤ 基线 +10%、distinct-n ≥ 基线 70%；**G5** 坏例回归集 100% 不复发；**G6** win rate ≥ 55% 且 95% CI 下界 > 50%，n ≥ 500 对，双向盲评、平局计 0.5；**G7** 护栏集下降 ≤ 1pp，与训练集哈希隔离；**G8** 保留 SFT 权重一键回滚。灰度 5% 流量跑满 7 天，一次解决率不显著下降即放量。

### 5.5 一个典型 bad case

【教学模拟案例】数字为示例口径，非真实实测。

| 现象 | 定位 | 处置 |
| --- | --- | --- |
| step 30 后 reward 从 6.1 冲到 8.7，但回答普遍只剩「好的，已为您处理」 | P50 长度从 210 掉到 12；奖励模型把「短」当成「简洁」 | ① 奖励打分加长度分层对照；② 换 sequence-level 聚合；③ $\beta$ 从 0.02 提到 0.04，并按第 14 篇混入 5%~15% SFT 损失 |

注意方向：这里长度是**骤降**（短套话坍塌）而非变长；两种方向见第 08 篇。

---

## 6. 常见坑与排障清单

| # | 现象 | 根因 | 定位动作 | 处置 |
| --- | --- | --- | --- | --- |
| 1 | `loss` 一直是负数 | 把 $-L^{\text{CLIP}}$ 当成要下降的量 | 看 reward / KL 是否同向改善 | 正常，检查曲线而非符号 |
| 2 | 优势全为 0；或 RM 分落到填充位 | 奖励只加末位却把 padding 纳入归一化；或写了 `r_t[:, -1] = rm_score` | `print(adv[mask.bool()].std())`；打印 `last_idx` | 只 mask 有效 token；用 `cumsum().argmax()` 定位最后有效 token |
| 3 | KL 突然爆炸；或监控值偏低甚至为负 | 学习率过大 / `n_epoch` 过多 / $\beta$ 太小；用 k1 做监控 | 看 k3 曲线与 `clip_fraction`；对比 k1 与 k3 | 降 lr、`n_epoch=1`、`β×1.5` 早停；监控一律用 k3 |
| 4 | OOM | 四模型常驻 + 全参 AdamW 状态 | `nvidia-smi` 看峰值在 rollout 还是 backward | ref/reward offload、LoRA、缩短 `max_new_tokens`、梯度检查点 |
| 5 | `clip_fraction` 长期 > 0.5；或 ≈ 0 且 reward 不动 | 策略每步都想走很远；或更新幅度过小、白跑 rollout | 逐 step 记录截断比例 | 降 lr、检查优势归一化；或升 lr、放宽 $\varepsilon$ |
| 6 | value loss 不降 | 只训 policy，漏了 $V_\psi$ | 检查 `optimizer.param_groups` | 加入 value 参数组；`vf_coef` 调到 0.1~1.0 |
| 7 | 回答越来越长；换 batch 顺序结果差异大 | token-level 聚合 / 奖励长度偏置；优势在过小 minibatch 内归一化 | 画长度 P50/P95；对比 `micro_batch_size` | sequence-level 聚合 + 长度惩罚；用整个 rollout batch 归一化 |
| 8 | 复用上一 step 数据继续训，很快崩 | 违反 on-policy 假设，$\rho$ 失效 | 打印 $\rho$ 均值与最大值 | 每步重新 rollout，`π_old ← π_θ` 别漏 |
| 9 | `values` 形状报错 | 按 `[B, L]` 造张量却取 `[:, t+1]` | 打印 `values.shape` | 统一 `[B, L+1]`，`returns = adv + values[:, :L]` |

---

## 7. 实战任务与验收标准

| 级别 | 任务 | 验收标准 |
| --- | --- | --- |
| 必做 | 1×24GB 上用 LoRA + 1.5B 跑通 200 步 PPO，记录 reward / KL(k3) / clip_fraction / 长度四条曲线 | 四条曲线齐全；KL 全程 ≤ 0.05；无 OOM；能解释每个张量形状 |
| 必做 | 手推 log-derivative trick 与负号来源；实现 GAE 并自检最后有效 token 位 `adv == delta` | 推到 $\nabla J=\mathbb{E}[\sum\nabla\log\pi\cdot A]$；断言通过并说明为何 `values` 是 `[B, L+1]` |
| 进阶 | token-level 改 sequence-level 各跑 100 步；人为制造「KL 爆炸」并按第 6 节清单修复 | 提交长度分布图、故障前后曲线与所用处置项 |
| 挑战 | 去掉 value model 改 GRPO 组内基线，对比显存峰值与收敛速度 | 显存峰值可量化下降；给出「何时仍应选 PPO」及是否去 std |

**交付物**：`code/train_ppo.py` 运行记录、训练曲线、`评测报告.md`（win rate + Wilson CI / KL / 长度分布 / 坏例回归）。

---

## 8. 小结与自检题

**小结**

1. 策略梯度本质：用整条回答的分数给每个 token 的对数概率加权；减 baseline 只降方差，不改变梯度期望。
2. GAE 的 $\lambda$ 是偏差—方差旋钮，$\gamma=1$；倒序递推，`values` 为 `[B, L+1]`，`returns = adv + values[:, :L]`。
3. clip 只限制「朝有利方向走太远」，$\varepsilon$ 与 `clip_fraction` 必须一起看。
4. 逐 token 奖励里 RM 分放**最后一个有效 token**，KL 惩罚逐位；k1 进奖励、k3 进监控。
5. 一个 step 四个模型、两套 loss、一份 KL 刹车；显存不够就 LoRA / offload / GRPO。
6. GRPO 的 std 归一化**引入**难度偏置；Dr. GRPO 去 std，DAPO 做 clip-higher、动态采样与 token-level 归一化。
7. reward 涨不等于成功，要同时看 KL、长度分布、坏例回归与线上指标。

**自检题**

1. 写出 $L^{\text{CLIP}}$，解释 $A_t>0,\ \rho_t=1.5,\ \varepsilon=0.2$ 时梯度是多少、为什么。
   > 要点：$\min$ 选到截断项 $1.2A_t$，该项对 $\rho$ 的导数为 0，梯度被切断。
2. 为什么 `values` 是 `[B, L+1]`？把 `adv` 归一化写成不带 mask 的 `adv.std()` 会怎样？
   > 要点：$\delta_t$ 需要 $V(s_{t+1})$，$t=L-1$ 时需 bootstrap 位；不带 mask 时 padding 参与统计，标准差失真。
3. 为什么 k1 进奖励、k3 做监控？
   > 要点：k1 无偏但可正可负，进奖励不引入系统偏置；k3 恒非负、方差小，适合门禁。
4. 线上要求「回答变短但一次解决率不降」，改哪三处？同一批 rollout 最多复用几个 epoch、为什么？
   > 要点：奖励模型长度偏置、sequence-level 聚合、$\beta$ 或长度惩罚项，用 A/B + 坏例回归验收；复用 2~4 个 epoch，因为 $\rho_t$ 的分母是采样时的 $\pi_{old}$，复用过多使策略偏离采样分布。
5. 什么条件下把 PPO 换成 GRPO？切换时要注意什么？
   > 要点：奖励可程序化验证、显存或工程复杂度受限；奖励来自主观偏好时保留 value model。切换后显式决定是否去掉 std 与长度归一化。

---

## 9. 参考资料

- [Proximal Policy Optimization Algorithms (Schulman et al., 2017)](https://arxiv.org/abs/1707.06347) — CLIP 目标函数与截断概率比的原始定义。
- [High-Dimensional Continuous Control Using Generalized Advantage Estimation (Schulman et al., 2015)](https://arxiv.org/abs/1506.02438) — GAE 的 $\lambda$ 偏差—方差权衡与递推形式。
- [Training language models to follow instructions with human feedback (Ouyang et al., 2022)](https://arxiv.org/abs/2203.02155) — InstructGPT：四模型 PPO 流水线与 KL 惩罚。
- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (Shao et al., 2024)](https://arxiv.org/abs/2402.03300) — GRPO 的原始定义与组内基线。
- [DAPO: An Open-Source LLM Reinforcement Learning System at Scale (Yu et al., 2025)](https://arxiv.org/abs/2503.14476) — clip-higher、动态采样、token-level 损失与超长奖励整形。
- [Understanding R1-Zero-Like Training: A Critical Perspective (Liu et al., 2025)](https://arxiv.org/abs/2503.20783) — Dr. GRPO：std 归一化与长度归一化引入的偏置分析。
