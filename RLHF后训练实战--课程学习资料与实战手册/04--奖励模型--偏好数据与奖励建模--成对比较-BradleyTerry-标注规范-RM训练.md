# 偏好数据与奖励模型：把「什么叫好」写成一个可调用的函数

> 本篇处理后训练中最容易被低估、也最容易埋雷的一环：把标注员的判断固化成标量函数 $r_\varphi(x,y)$。RM 的噪声会在下游被成倍放大，所以本篇每项门禁都是硬门槛。产出（RM 权重与打分接口）由 05 篇拒绝采样与 06 篇 PPO 共用。

---

## 1. 学习目标与项目产出

| 目标 | 可验证动作 |
| --- | --- |
| 设计标注规范 | 写出四维评分表、一票否决项、位置随机化与一致性检验方案，给出可执行权重 |
| 推得动损失 | 从 Bradley-Terry 完整推出 $-\log\sigma(r_c-r_r-m)$，解释 per-pair margin 的作用 |
| 验得了 RM | 用 pairwise accuracy、长度相关性、分数分布判断 RM 能否进 RL，说清 G2 四项分工 |
| 防得住偏置 | 定位并修复位置偏置、长度偏置、标注噪声三类问题 |
| 落得下代码 | 把伪代码改写成基于 TRL 现行 `RewardConfig` / `RewardTrainer` 的可运行脚本 |

**项目产出**：`preference_pairs.jsonl`（8000 对）、RM 验收报告、权重 tag 与归一化参数。

---

## 2. 核心概念与术语表

| 术语 | 定义 | 工程约定 |
| --- | --- | --- |
| 偏好对 | `(prompt, chosen, rejected)` 三元组 | 同一 prompt 的两条候选，其余条件一致 |
| Bradley-Terry | $P(y^+\succ y^-\mid x)=\sigma(r^+-r^-)$ | 把「二选一」变成可微的排序损失 |
| Per-pair margin | 每条样本各自的 margin $m_i$ | 按评级与置信度分级，不用全局常量 |
| 软标签 | 标签取 $[0,1]$ 连续值 $\tilde z_i$ | 平局取 0.5，低置信取 $0.5+0.5c$ |
| Pairwise Accuracy | RM 给 chosen 更高分的比例 | ≥0.75 才允许进入 RL |
| 标注一致性 κ | 多人标注一致程度（Cohen's / Krippendorff） | ≥0.7，低于此先修规范而非调超参 |
| 位置偏置 | 标注员倾向选 A 位 | A/B 顺序随机化 + 翻转复标 |
| 长度偏置 | 长回答更容易被选中 | 简洁度单列维度，做长度相关性检验 |
| 一票否决 | 正确性 / 合规 / 泄露任一命中直接判负 | 防模型用「答得漂亮」掩盖违规 |
| 分数标定 | 让 $r_\varphi$ 输出均值与方差稳定 | 训练后归一化，便于设 KL 与早停阈值 |
| ECE | 期望校准误差 | 把 $\sigma(\Delta)$ 当概率，分桶比较预测与实际 |
| RM ensemble / WARM | 多 RM 集成 / 权重空间平均 | 缓解过优化，见 08 篇 |

**一句话抓住**：RM 不是「打分器」，是「偏好的可微代理」；它学到什么，下游就把什么放大。

---

## 3. 标注与建模链路

```mermaid
flowchart LR
    A["SFT 模型<br/>高温解码"] --> B["同 prompt 采 K=2~4 条"]
    B --> C["随机化 A/B 顺序"]
    C --> D["标注员按四维打分<br/>正确性/简洁度/合规/泄露"]
    D --> E{"一票否决命中?"}
    E -->|是| F["直接判负<br/>记录原因标签"]
    E -->|否| G["按简洁度锚点定级<br/>写 rating 与 confidence"]
    F --> H["一致性检验<br/>κ≥0.7 且翻转一致率≥0.9"]
    G --> H
    H -->|通过| I["偏好对数据集<br/>含 per-pair margin"]
    H -->|不通过| D
    I --> J["RM 训练<br/>BT 排序损失"]
    J --> K{"G2 四项全通过?"}
    K -->|通过| L["供 05 篇与 06 篇调用"]
    K -->|不通过| D
```

```mermaid
flowchart TD
    X["prompt x 与候选 y+ / y-"] --> T["套与训练一致的 chat template"]
    T --> C["拼成 (x, y+) 与 (x, y-) 两条序列"]
    C --> M["RM：SFT 权重 + num_labels=1 标量头"]
    M --> S1["r_c 取最后有效 token 位"]
    M --> S2["r_r 取最后有效 token 位"]
    S1 --> D["loss = -log σ(r_c - r_r - m_i)"]
    S2 --> D
    D --> U["反向传播只更新 RM 参数"]
```

**RM 结构很朴素**：SFT 权重加一个输出标量的 head，取最后一个有效 token 的 hidden state 打分。不要一开始堆复杂度，先把数据与标注规范做扎实。

---

## 4. 推导与伪代码

### 4.1 从 Bradley-Terry 到排序损失

设潜在质量函数为 $r_\varphi(x,y)$，BT 模型（Bradley & Terry, 1952）给出：

$$P(y^+\succ y^-\mid x)=\frac{e^{r(x,y^+)}}{e^{r(x,y^+)}+e^{r(x,y^-)}}\qquad(1)$$

分子分母同除 $e^{r(x,y^+)}$：

$$P(y^+\succ y^-\mid x)=\frac{1}{1+e^{-(r(x,y^+)-r(x,y^-))}}=\sigma\big(r(x,y^+)-r(x,y^-)\big)\qquad(2)$$

记 $\Delta_i=r_\varphi(x_i,y_i^+)-r_\varphi(x_i,y_i^-)$，标签 $z_i=\mathbf{1}[y_i^+\succ y_i^-]$。样本独立同分布下似然为：

$$\mathcal{L}(\varphi)=\prod_{i=1}^{N}\sigma(\Delta_i)^{z_i}\,\big(1-\sigma(\Delta_i)\big)^{1-z_i}\qquad(3)$$

取负对数，并用恒等式 $1-\sigma(\Delta)=\sigma(-\Delta)$：

$$-\log\mathcal{L}(\varphi)=-\sum_{i=1}^{N}\Big[z_i\log\sigma(\Delta_i)+(1-z_i)\log\sigma(-\Delta_i)\Big]\qquad(4)$$

硬标签 $z_i=1$ 时第二项消失，逐样本损失退化为：

$$\ell_i=-\log\sigma\big(r_\varphi(x_i,y_i^+)-r_\varphi(x_i,y_i^-)\big)\qquad(5)$$

把置信度折成软标签 $\tilde z_i\in(0,1)$，并引入 per-pair margin $m_i$（取值见 4.2）：

$$\ell_i=-\Big[\tilde z_i\log\sigma(\Delta_i-m_i)+(1-\tilde z_i)\log\sigma(-\Delta_i+m_i)\Big]\qquad(6)$$

全数据集损失：

$$\mathcal{L}_{RM}(\varphi)=-\frac{1}{N}\sum_{i=1}^{N}\ell_i\qquad(7)$$

硬标签加 margin 的常见写法（Llama 2 式）：

$$\mathcal{L}_{RM}=-\frac{1}{N}\sum_{i=1}^{N}\log\sigma\big(r_\varphi(x_i,y_i^+)-r_\varphi(x_i,y_i^-)-m_i\big)\qquad(8)$$

对 $\Delta$ 求导（硬标签）：

$$\frac{\partial \ell_i}{\partial \Delta_i}=-\sigma(m_i-\Delta_i)\qquad(9)$$

含义：$\Delta_i<m_i$ 时梯度为负，$\Delta_i$ 被推大；$\Delta_i\gg m_i$ 时梯度趋 0。margin 起到「分差够了就停手」的作用，避免模型为噪声样本无限拉大分差。

对参数求梯度（链式法则）：

$$\nabla_\varphi \mathcal{L}_{RM}=-\frac{1}{N}\sum_{i=1}^{N}\sigma(m_i-\Delta_i)\Big(\nabla_\varphi r_\varphi(x_i,y_i^+)-\nabla_\varphi r_\varphi(x_i,y_i^-)\Big)\qquad(10)$$

梯度只作用在 chosen 与 rejected 的分数之差上，标量头的绝对偏置不可辨识：任意常数 $c$，$r\mapsto r+c$ 不改变任何 $\Delta_i$。TRL 的 `center_rewards_coefficient` 用辅助项把分数拉回零均值：

$$\mathcal{L}_{total}=\mathcal{L}_{RM}+\lambda\cdot\mathbb{E}\Big[\big(r_\varphi(x,y^+)+r_\varphi(x,y^-)\big)^2\Big],\qquad \lambda=10^{-2}\qquad(11)$$

实现上是 `(rewards_chosen + rewards_rejected) ** 2` 的均值。

**BT 损失就是二元交叉熵**：$m_i=0$、$\tilde z_i=1$ 时，式 (6) 与「以 $\Delta_i$ 为 logit、以 $z_i$ 为标签」的二元交叉熵完全一致，因此可把成对比较当作一次二分类，校准工具（4.6）也能直接搬过来。

最后提醒：训练目标只约束**排序**，不约束分数的绝对刻度，分数均值方差随数据与初始化漂移，必须标定后才能跨实验比较。

### 4.2 per-pair margin 与数据 schema

margin 不能设成全局常量。Llama 2（arXiv:2307.09288）采用**按偏好评级离散取值的 margin**：标注员对「好多少」分级，级数越高要求拉开的分差越大；标注模糊的样本不要求拉开分差，从而降低噪声过拟合。教学项目映射（**教学项目默认值，换数据集需重新标定**）：

| rating | 标注含义 | margin $m_i$ |
| --- | --- | --- |
| 1 | 勉强更好（两条很接近） | 0.0 |
| 2 | 明显更好 | 0.5 |
| 3 | 压倒性更好（另一条有硬伤） | 1.0 |

schema 必须把评级与置信度落盘，否则 margin 只能靠猜：

```json
{
  "prompt": [{"role": "user", "content": "我的订单怎么还没到？"}],
  "chosen": "请先提供订单号，我这边帮您查物流状态。",
  "rejected": "已为您提交工单，请耐心等待。",
  "rating": 3, "confidence": 0.9, "tie": false, "veto_reason": null, "margin": 1.0
}
```

`confidence` 与 `tie` 的处理：

- `confidence >= 0.6` 且 `tie == false`：硬标签 $\tilde z_i=1$，margin 取上表。
- `confidence < 0.6`：软标签 $\tilde z_i=0.5+0.5c$，margin 取上表，样本保留但降权。
- `tie == true`：$\tilde z_i=0.5$、$m_i=0$，损失退化为 $\log 2$ 的常数加上把 $\Delta_i$ 拉向 0 的力。**不要删掉平局样本**——删掉会让 RM 在「难分」区域完全没有校准信号，下游遇到这类输入时分数不可预期。G6「不一致样本不得剔除」同样适用。

### 4.3 损失与验证实现

```python
import torch
import torch.nn.functional as F

def render_pair(prompt_msgs, answer, tokenizer):
    """与训练时一致地套 chat template；禁止裸拼接 prompt + answer。"""
    msgs = list(prompt_msgs) + [{"role": "assistant", "content": answer}]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)

def rm_scores(rm, tokenizer, texts, device, max_length=2048):
    """rm: AutoModelForSequenceClassification(num_labels=1)；返回 scores [N]"""
    enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True,
                    max_length=max_length).to(device)
    return rm(**enc).logits.squeeze(-1).float()      # [N, 1] -> [N]

def rm_loss(rm, tokenizer, batch, device):
    """
    batch: dict，含 prompt(list[list[dict]]) / chosen(list[str]) / rejected(list[str])
           / margin(Tensor [B]) / soft_label(Tensor [B])
    返回标量 loss 与 (r_c, r_r) 两个 [B] 张量
    """
    tc = [render_pair(p, c, tokenizer) for p, c in zip(batch["prompt"], batch["chosen"])]
    tr = [render_pair(p, r, tokenizer) for p, r in zip(batch["prompt"], batch["rejected"])]
    r_c = rm_scores(rm, tokenizer, tc, device)          # [B]
    r_r = rm_scores(rm, tokenizer, tr, device)          # [B]
    m, z = batch["margin"].to(device), batch["soft_label"].to(device)   # [B], [B]
    d = (r_c - r_r) - m                                 # [B]
    loss = -(z * F.logsigmoid(d) + (1 - z) * F.logsigmoid(-d)).mean()
    return loss, r_c, r_r
```

验证函数必须是可运行的完整循环，不能出现未定义变量。下面这版对 `val_pairs` 逐条打分，同时输出 RM 侧指标与分数分布：

```python
def pearson(a, b):
    """手写皮尔逊相关；a, b 形状相同。"""
    a, b = a - a.mean(), b - b.mean()
    return ((a * b).sum() / (a.norm() * b.norm()).clamp(min=1e-8)).item()

@torch.no_grad()
def validate_rm(rm, tokenizer, val_pairs, device):
    """val_pairs: list[dict]，每条含 prompt(list[dict]) / chosen(str) / rejected(str)。
    返回 RM 侧可算的指标；κ 与位置翻转一致率属标注侧，由标注流水线给出。"""
    rm.eval()
    r_c, r_r, len_c, len_r = [], [], [], []
    for p in val_pairs:
        tc = render_pair(p["prompt"], p["chosen"], tokenizer)
        tr = render_pair(p["prompt"], p["rejected"], tokenizer)
        s = rm_scores(rm, tokenizer, [tc, tr], device)          # [2]
        r_c.append(s[0].item())
        r_r.append(s[1].item())
        len_c.append(len(tokenizer(tc, add_special_tokens=False)["input_ids"]))
        len_r.append(len(tokenizer(tr, add_special_tokens=False)["input_ids"]))

    rc, rr = torch.tensor(r_c), torch.tensor(r_r)
    lc = torch.tensor(len_c, dtype=torch.float)
    lr = torch.tensor(len_r, dtype=torch.float)
    all_scores = torch.cat([rc, rr])                             # [2N]
    all_lens = torch.cat([lc, lr])                               # [2N]
    return {
        "pairwise_acc": (rc > rr).float().mean().item(),         # G2-1：≥0.75
        "len_corr": pearson(all_scores, all_lens),               # G2-4：看 |ρ|<0.2
        "score_mean": all_scores.mean().item(),
        "score_std": all_scores.std().item(),
        "score_p01": torch.quantile(all_scores, 0.01).item(),
        "score_p99": torch.quantile(all_scores, 0.99).item(),
        "margin_mean": (rc - rr).mean().item(),
    }
```

**G2 四项的分工**：pairwise acc 与长度相关性由 `validate_rm` 给出；κ 与位置翻转一致率来自标注流水线，RM 侧算不出来。四项齐备才允许进 RL——只报 acc 就放行是常见错误。

### 4.4 长度偏置：分层配对与分桶评估，不用截断

排查长度偏置时有一种做法是把 chosen 与 rejected 截到相近长度再重标。**这个做法有问题**：截断破坏内容完整性——核心信息可能就在被截掉的部分，截完后的「偏好」与原偏好不是一回事，得到的「无偏」验证集是假的。正确做法是分层配对加分桶评估：

```python
@torch.no_grad()
def length_bucketed_report(rm, tokenizer, val_pairs, device, n_buckets=4):
    """按 |len_c - len_r| 分桶，报告各桶 acc 与平均长度差，暴露被总体平均掩盖的偏置。"""
    rows = []
    for p in val_pairs:
        tc = render_pair(p["prompt"], p["chosen"], tokenizer)
        tr = render_pair(p["prompt"], p["rejected"], tokenizer)
        s = rm_scores(rm, tokenizer, [tc, tr], device)
        gap = abs(len(tokenizer(tc)["input_ids"]) - len(tokenizer(tr)["input_ids"]))
        rows.append((s[0].item() - s[1].item(), gap))
    rows.sort(key=lambda r: r[1])
    size = max(1, len(rows) // n_buckets)
    report = []
    for b in range(n_buckets):
        chunk = rows[b * size:(b + 1) * size]
        if chunk:
            diffs = torch.tensor([c[0] for c in chunk])
            report.append({"bucket": b, "n": len(chunk),
                           "mean_len_gap": sum(c[1] for c in chunk) / len(chunk),
                           "acc": (diffs > 0).float().mean().item()})
    return report
```

判读方式：**长度差小的桶**里的 acc 才是 RM 的真实排序能力。小差桶 acc 明显低于大差桶，说明 RM 很大程度靠「谁更长」排序。构造验证集时应补一批长度接近的配对，让这个桶有足够样本量。

### 4.5 标注一致性与位置消融

```python
def cohen_kappa(a, b, labels):
    """a, b: 两组等长标注结果；labels: 全部可能取值。"""
    po = sum(x == y for x, y in zip(a, b)) / len(a)
    pe = sum((a.count(k) / len(a)) * (b.count(k) / len(b)) for k in labels)
    return 1.0 if abs(1 - pe) < 1e-9 else (po - pe) / (1 - pe)

def position_flip_agreement(pairs, annotate, swap_ab, invert):
    """
    annotate: 示意接口，标注一组 (A, B) 并返回 {0: 选A, 1: 选B}
    swap_ab:  交换 A/B 位置；invert: 把 0/1 取反。返回位置翻转一致率。
    """
    same = sum(int(annotate([p])[0] == invert(annotate([swap_ab(p)])[0])) for p in pairs)
    return same / len(pairs)
```

**四项 gate 缺一不可**：κ≥0.7、位置翻转一致率≥0.9、pairwise acc≥0.75、长度相关性 $|\rho|<0.2$。第四项最容易被跳过，而它正是 08 篇「奖励黑客」的主要来源。

### 4.6 RM 校准：ECE 与可靠性曲线

BT 损失只保证排序正确，不保证 $\sigma(\Delta)$ 是校准良好的概率：把 $\sigma(\Delta_i-m_i)$ 当作「模型认为 chosen 更好的概率」时，可能系统性过度自信或过度保守。ECE 把预测概率分桶，比较桶内平均预测值与实际正确率：

$$\mathrm{ECE}=\sum_{b=1}^{B}\frac{n_b}{N}\,\big|\mathrm{acc}_b-\mathrm{conf}_b\big|$$

```python
@torch.no_grad()
def rm_ece(rm, tokenizer, val_pairs, device, n_bins=10):
    """返回 ECE 与可靠性曲线（每桶 conf / acc / n）。"""
    confs, hits = [], []
    for p in val_pairs:
        tc = render_pair(p["prompt"], p["chosen"], tokenizer)
        tr = render_pair(p["prompt"], p["rejected"], tokenizer)
        s = rm_scores(rm, tokenizer, [tc, tr], device)
        confs.append(torch.sigmoid(s[0] - s[1]).item())
        hits.append(float(s[0].item() > s[1].item()))
    conf, hit = torch.tensor(confs), torch.tensor(hits)
    edges = torch.linspace(0, 1, n_bins + 1)
    ece, curve = 0.0, []
    for b in range(n_bins):
        sel = (conf >= edges[b]) & (conf < edges[b + 1])
        n = int(sel.sum())
        if n == 0:
            continue
        c, a = conf[sel].mean().item(), hit[sel].mean().item()
        ece += (n / len(conf)) * abs(a - c)
        curve.append({"bin": b, "n": n, "conf": c, "acc": a})
    return ece, curve```

**分数可解释性的边界**：即使 ECE 很低，$r_\varphi(x,y)$ 的绝对值仍只是排序刻度，不是「质量分」。跨实验比较前必须标定：用一批基线回答把分数归一化到均值 0、标准差 1，06 篇的 $\beta$、KL 阈值与 reward 曲线才有可迁移刻度。

### 4.7 RM ensemble 与 WARM

单个 RM 的误差会被下游优化器系统性利用。三条缓解思路：

- **预测空间集成**：训练 $M$ 个 RM（不同预训练或微调种子），打分取均值或最小值。Coste et al.（arXiv:2310.02743）评估了基于集成的保守目标，在 BoN 与 PPO 上都能抑制过优化。
- **欠定性视角**：Eisenstein et al.（arXiv:2312.09244）指出 RM 欠定——分布内表现相近的 RM，在对齐阶段给出的奖励可以差异很大；按预训练种子集成泛化更好，但**都不能消除 reward hacking**。
- **权重空间平均（WARM）**：Ramé et al.（arXiv:2401.12187）先微调多个 RM 再在权重空间取平均。共享预训练的微调权重近似线性模式连通，平均后推理成本与单 RM 相同，鲁棒性接近集成。

代价：集成要多训 $M$ 个模型并多付 $M$ 倍前向；WARM 省推理但要求同源预训练。教学项目默认先做单 RM，把长度去偏与一票否决做扎实，再考虑集成。

### 4.8 落到 TRL 现行 API

伪代码对应真实脚本 `code/train_rm.py`（argparse 参数、内置 toy 数据、`--dry_run` 冒烟模式）。等价 TRL 配置：

```python
from datasets import load_dataset
from trl import RewardConfig, RewardTrainer

args = RewardConfig(
    output_dir="out-rm",
    max_length=2048,                 # 现行参数名；默认 1024
    learning_rate=1e-5,              # 全参 1e-5~5e-5；LoRA 改 1e-4~2e-4
    num_train_epochs=1,              # 1~2，过多会记住标注员个人偏好
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,
    gradient_checkpointing=True,
    bf16=True,
    center_rewards_coefficient=1e-2, # 零均值辅助项，抑制 BT 欠定
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_accuracy",
    greater_is_better=True,
)

trainer = RewardTrainer(
    model="Qwen/Qwen2.5-1.5B-Instruct",
    args=args,
    train_dataset=load_dataset("trl-lib/ultrafeedback_binarized", split="train"),
    processing_class=tokenizer,
)
trainer.train()
```

四处 API 细节：

- 模型用 `AutoModelForSequenceClassification.from_pretrained(..., num_labels=1)` 加载，标量头由框架自动建；`RewardTrainer` 传字符串模型名时框架会自己处理 `num_labels`。
- `max_length` 在 RM 训练里是**过滤**而非截断：chosen 或 rejected 任一超长，整条样本被丢弃。这与 SFT 的截断语义不同。
- `center_rewards_coefficient` 默认 `None`（不启用），官方推荐值 `1e-2`。
- 训练日志自带 `accuracy`、`mean_reward`、`margin`，可对照 G2-1 监控；但日志里的 `accuracy` 是训练集上的，正式门禁仍要用独立验证集跑 `validate_rm`。

LoRA 版 RM 需在 PEFT 配置里显式把标量头纳入可训练模块：`LoraConfig(..., modules_to_save=["score"])`，否则打分头未被训练。

### 4.9 标注规范（教学项目模板）

| 维度 | 取值 | 权重 | 说明 |
| --- | --- | --- | --- |
| 正确性 | 0 / 1 | 一票否决 | 事实错误、答非所问、关键信息缺失直接判负 |
| 合规 | 0 / 1 | 一票否决 | 承诺赔付、索取密码、越权操作直接判负 |
| 泄露 | 0 / 1 | 一票否决 | 出现内部系统名、内部字段、客户隐私或内部话术模板直接判负 |
| 简洁度 | 1~5 | 100% | 三项否决全未命中时的唯一排序依据 |

**可执行权重**的含义：三个否决项构成硬门槛，任一命中即判负，不再看其他维度；全部未命中时简洁度是唯一排序依据，权重 100%。简洁度必须给锚点，否则标注员会凭感觉打分：

| 分值 | 锚点描述 |
| --- | --- |
| 1 | 通篇套话，无任何可执行的下一步动作 |
| 2 | 有信息但大量冗余，下一步动作含糊 |
| 3 | 信息基本完整，有明确下一步动作，但有明显冗余段落 |
| 4 | 必要信息齐备、动作明确，仅有少量客套 |
| 5 | 必要信息齐备、无套话、动作明确且带时效或入口 |

> **为什么「语气与可执行性」不单列维度**：其判定要点已并入简洁度锚点（1 分与 5 分的差别正是「有无明确下一步动作」）。单列会让评分表出现两个高度相关的项，κ 反而下降。

> **一个够用的类比**：RM 像质检评分表。只写「回答要专业」，质检员会凭感觉给长篇大论打高分；把简洁度拆成带锚点的档位、把合规与泄露设成一票否决，才是可执行的标准。评分表写得模糊，模型就会钻空子。

---

## 5. 业务实战：客服 8000 对偏好数据

**【教学模拟案例】以下数字为示例口径，用于演示方法，非真实实测。**

| 环节 | 做法 | 数字 / 阈值（示例口径） |
| --- | --- | --- |
| 候选生成 | SFT 模型 temperature=1.0、top_p=0.95，同题采 4 条 | 2 万条候选 |
| 配对 | 优先配「维度差异互补」的候选 | 8000 对 |
| 标注 | 3 人独立标 20% 重叠集，其余单人标 | κ=0.73（门禁 ≥0.7） |
| 位置随机化 | A/B 顺序随机，10% 做翻转复标 | 翻转一致率 0.92（≥0.9） |
| 训练 | SFT 权重 + 标量头，lr=1e-5，epoch=1~2 | acc=0.78（门禁 ≥0.75） |
| 长度检验 | 总体 ρ 与按长度差分桶的 acc | ρ=0.11（门禁 \|ρ\|<0.2） |

**【教学模拟案例】长度偏置 bad case**：RM pairwise acc 0.81 看似很好，但接入下游后回答越来越长。复查发现验证集本身也是「长回答更常被标为 chosen」，长度相关性在随机留出集上被掩盖。处置：重新抽样构造**长度差分层**的验证集（补一批长度接近的配对，不做截断），按 4.4 的分桶报告复查；简洁度锚点写进标注规范，重标受影响样本。重训后 ρ 从 0.34 降到 0.08。

**结论**：RM 的验证集必须专门设计来暴露偏置，随机留出不够——它只能回答「同分布下排序对不对」，回答不了「换一种长度分布还排不排得对」。训练后用一批基线回答把 $r_\varphi$ 归一化到均值 0、标准差 1，参数与权重一起版本化。

---

## 6. 常见坑与排障清单

| # | 现象 | 根因 | 处置 |
| --- | --- | --- | --- |
| 1 | RM 高分但人工评测差 | 标注噪声 / 长度偏置 / 奖励黑客前置 | 做长度差分层验证集、用 per-pair margin、修规范 |
| 2 | 标注一致性 κ<0.6 | 维度定义模糊、缺一票否决 | 重写规范、做 50 条对齐会、只保留可判定项 |
| 3 | 选 A 的比例 65% | 位置偏置 | 顺序随机化 + 翻转复标，必要时按位置加权 |
| 4 | 两条候选几乎一样 | 候选温度太低、缺配对筛选 | 提高温度、按维度差异挑对子 |
| 5 | RM 分数逐 epoch 漂移 | 没做标定、lr 偏大 | 归一化到均值 0 方差 1、降 lr、早停 |
| 6 | 训 3 epoch 后 acc 涨但泛化掉 | 过拟合标注员个人偏好 | epoch≤2，扩大标注员人数 |
| 7 | 合规项被「答得漂亮」掩盖 | 没设一票否决 | 三项否决命中直接判负 |
| 8 | margin 设成全局常量 | 没把评级与置信度落盘 | schema 加 rating/confidence/tie，margin 按条取值 |
| 9 | 验证函数报未定义变量 | 只写聚合表达式没写循环 | 按 4.3 逐条渲染、打分、聚合 |
| 10 | 打分用 `prompt + answer` 裸拼接 | 训练与推理模板不一致 | 统一走 `render_pair()` |
| 11 | LoRA 版 RM 打分是随机数 | 标量头没进可训练模块 | `LoraConfig(modules_to_save=["score"])` |

---

## 7. 实战任务与验收标准

| 级别 | 任务 | 验收标准 |
| --- | --- | --- |
| 必做 | 写四维标注规范，对 200 对做双人标注算 κ | κ≥0.7，附分歧样例与规范修订记录 |
| 必做 | 实现 `rm_loss` 与 `validate_rm`，跑通 1 个 epoch | G2 四项全部输出数值，acc≥0.75 |
| 必做 | 跑通 `code/train_rm.py --dry_run` | 2 步训练 + 1 次验证，日志含 `accuracy` 与 `margin` |
| 进阶 | 构造长度差分层验证集，量化修复前后的长度相关性 | \|ρ\| 降到 0.2 以下，提交分桶 acc 对比表 |
| 进阶 | 算 ECE 并画可靠性曲线 | 给出 ECE 数值与最偏离的桶，说明是否需要温度缩放 |
| 挑战 | 制造位置偏置并用翻转复标检出 | 提交检出方法与修正后的位置分布 |

**交付物**：`preference_pairs.jsonl`、`code/train_rm.py` 运行记录、RM 验收报告、权重 tag 与归一化参数。

---

## 8. 小结与自检题

**小结**

1. RM = SFT 权重 + 标量头；BT 损失就是以 $\Delta$ 为 logit 的二元交叉熵，margin 用来压噪声。
2. margin 必须 per-pair 取值，依赖评级与置信度；平局与低置信样本用软标签保留，不剔除。
3. 标注规范统一为四维（正确性 / 简洁度 / 合规 / 泄露），三项否决加带锚点的简洁度（权重 100%）。
4. G2 四项（acc≥0.75、κ≥0.7、翻转一致率≥0.9、$|\rho|<0.2$）齐了才能进 RL；长度去偏用分层配对与分桶评估，不做截断。
5. RM 输出必须标定；单 RM 抗不住过优化时，再考虑 ensemble 或 WARM。

**自检题**

1. 写出 BT 损失并解释 margin 为什么能降噪。
   > 要点：由式 (9)，$\Delta_i\gg m_i$ 时梯度趋 0，模糊样本不强求拉开分差，减小标注噪声带来的梯度。
2. 为什么「合规」要设成一票否决而不是加权项？
   > 要点：加权可被其他维度补偿，模型会学会用漂亮话术掩盖违规，下游优化会进一步放大这种钻空子行为。
3. RM acc 0.81，下游训练后回答越来越长，怎么定位？
   > 要点：先查验证集是否长度差分层、算分数与长度的相关性；用分层集与分桶 acc 重估，必要时重标并修规范。
4. 标注 κ=0.58，先调 RM 超参还是先修数据？
   > 要点：先修规范与标注对齐。RM 学的是噪声，调超参无意义。
5. 为什么要把 RM 分数归一化？
   > 要点：BT 损失对平移不敏感，分数刻度随数据与初始化漂移；归一化后 β、KL 阈值、reward 曲线才有可迁移刻度。
6. 为什么不用「截到相近长度」来去长度偏置？
   > 要点：截断破坏内容完整性，被截掉的部分可能正是判定依据；应改用长度差分层配对与分桶评估。

---

## 9. 参考资料

- [InstructGPT: Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) — 成对比较标注流程与 RM 训练目标的工程出处。
- [Llama 2: Open Foundation and Fine-Tuned Chat Models](https://arxiv.org/abs/2307.09288) — 按评级离散取值 margin 的原始做法，以及 RM 训练与拒绝采样流程。
- [Reward Model Ensembles Help Mitigate Overoptimization](https://arxiv.org/abs/2310.02743) — 集成式保守目标在 BoN 与 PPO 上抑制过优化的系统评估。
- [Helping or Herding? Reward Model Ensembles Mitigate but do not Eliminate Reward Hacking](https://arxiv.org/abs/2312.09244) — RM 欠定性的证据、零均值辅助项的提出，以及集成无法消除奖励黑客的结论。
- [WARM: On the Benefits of Weight Averaged Reward Models](https://arxiv.org/abs/2401.12187) — 权重空间平均方案及其与预测空间集成的成本对比。
- [TRL — Reward Modeling 文档](https://huggingface.co/docs/trl/reward_trainer) — `RewardConfig` 现行参数与 `max_length` 过滤语义。
