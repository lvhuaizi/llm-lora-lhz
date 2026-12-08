# 拒绝采样与 Best-of-N：不训练策略，也能把 RM 用起来

> 本篇走一条工程量最小的对齐路线：策略权重一个字节不改，多采样几条、用 RM 挑最好的。它既是可独立上线的方案，也是验证「RM 与业务指标是否同向」最便宜的手段。本篇产出的 RFT 数据 jsonl 由 `code/best_of_n.py` 写出，是 13 篇数据飞轮与蒸馏的输入。

---

## 1. 学习目标与项目产出

| 目标 | 可验证动作 |
| --- | --- |
| 讲清三种形态 | 区分推理期 Best-of-N、训练期拒绝采样微调（RFT）、迭代式数据飞轮 |
| 写得出流程 | 实现采样 → 打分 → 筛选 → 去重 → 微调的完整闭环，每步给阈值 |
| 算得清账 | 估算 $K$ 带来的推理成本、质量收益与 KL 代价，说出边际收益拐点 |
| 选得对路线 | 给定算力与延迟预算，判断用 Best-of-N、RFT 还是直接上 DPO / PPO |
| 控得住分布 | 用去重、温度、句式配额与回放防止分布变窄与模式坍塌 |

**项目产出**：`code/best_of_n.py` 写出的 `rft_dataset.jsonl`、一份「K—质量—成本—KL」对比表、一次符合 G6 的胜率评测报告。

---

## 2. 核心概念与术语表

| 术语 | 定义 | 关键参数 |
| --- | --- | --- |
| Best-of-N (BoN) | 同一 prompt 采 $K$ 条，取 RM 分最高的一条返回 | $K$ 通常 4~16 |
| 拒绝采样 | 按分数阈值或排名筛掉不合格样本，只留高分段 | 阈值取**分位数**而非绝对值 |
| RFT | 用筛出的高分回答对策略再做一次 SFT | lr 比首轮 SFT 小一半，1 epoch |
| 迭代式飞轮 | 新策略再采样 → 再筛 → 再微调 | 默认 2 轮，上限 3 轮，每轮换验证集 |
| 分布覆盖 | 采样要覆盖模型可能输出的空间 | temperature 0.9~1.1 |
| 多样性塌缩 | 反复挑最高分导致输出趋同 | 用去重、温度、句式配额控制 |
| KL 代价 | BoN 采样分布相对原策略的偏离 | 随 $K$ 增长，见 4.3 |
| 推理成本 | 生成 $K$ 条 ≈ $K$ 倍 token 与延迟 | 用前缀缓存、并发、早停摊薄 |

**一句话抓住**：BoN 是「用算力换质量」，RFT 是「把换来的质量固化进权重」；前者不训练、后者只做一次监督微调，两者都不需要跑在线强化学习。

---

## 3. 三种形态的流程

```mermaid
flowchart LR
    P["prompt"] --> G["采样 K 条<br/>temperature 0.9~1.1"]
    G --> S["RM 逐条打分 r_φ(x,y)"]
    S --> T{"用途"}
    T -->|"线上推理"| B["返回分数最高的一条<br/>Best-of-N"]
    T -->|"训练数据"| F["降序排序 + 分位阈值 + 去重<br/>RFT 数据集"]
    F --> M["对策略做 SFT<br/>小 lr、1 epoch"]
    M --> G
    B --> L["线上日志"]
    L --> F
```

```mermaid
flowchart TD
    A["第 1 轮：SFT 模型采 K=8"] --> B["每题按分数降序<br/>取过 P60 阈值的 Top-2"]
    B --> C["MinHash 去重<br/>相似度超 0.9 丢弃"]
    C --> D["RFT 微调<br/>lr=1e-5、1 epoch、混入 10% 首轮 SFT 数据"]
    D --> E{"gate 全通过?"}
    E -->|通过| F["第 2 轮：用新模型再采"]
    E -->|不通过| B
    F --> G["上限 3 轮<br/>默认只跑 2 轮"]
```

**为什么默认 2 轮、上限 3 轮**：第一轮提升最明显；之后采样分布变窄、候选趋同，RM 又会对自己的偏好打高分，形成「自我强化」。教学项目默认跑 2 轮；第 3 轮只在第 2 轮验证集指标仍显著上涨、且分布护栏（distinct-n ≥ 基线 70%）未报警时才做。每轮都要换一份验证集，并保留上一轮权重作为回滚点。

---

## 4. 推导与伪代码

### 4.1 Best-of-N 与 RFT 数据构建

打分必须与 RM 训练时走同一份 chat template，裸拼接 `prompt + answer` 会让 RM 看到训练时没见过的输入分布，分数整体偏低且排序失真。

```python
import torch

def render_for_rm(prompt_msgs, answer, tokenizer):
    """与 04 篇 RM 训练时一致地套 chat template；禁止裸拼接。"""
    msgs = list(prompt_msgs) + [{"role": "assistant", "content": answer}]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)

@torch.no_grad()
def rm_score_batch(rm, tokenizer, texts, device, max_length=2048):
    """rm: AutoModelForSequenceClassification(num_labels=1)；返回 scores [N]"""
    enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True,
                    max_length=max_length).to(device)
    return rm(**enc).logits.squeeze(-1).float()          # [N]

def best_of_n(model, rm, tokenizer, prompt_msgs, device, K=8, temperature=1.0):
    """推理期：采 K 条，返回分数最高的一条。"""
    texts = [render_for_rm(prompt_msgs, a, tokenizer) for a in
             model.generate(prompt_msgs, n=K, temperature=temperature, top_p=0.95)]
    scores = rm_score_batch(rm, tokenizer, texts, device)   # [K]
    return texts[int(scores.argmax().item())], scores
```

RFT 数据构建是本篇最容易写错的一段：

```python
def build_rft_dataset(model, rm, tokenizer, prompts, device, K=8, top=2, pct=0.6):
    """
    prompts: list[list[dict]]，每条是 messages 形式的 prompt
    返回 list[dict]，每条含 prompt / completion / score，可直接写成 jsonl
    """
    rows = []
    for p in prompts:
        cands = model.generate(p, n=K, temperature=1.0, top_p=0.95)   # list[str]，长度 K
        texts = [render_for_rm(p, c, tokenizer) for c in cands]
        scores = rm_score_batch(rm, tokenizer, texts, device)          # [K]
        cutoff = torch.quantile(scores, pct)      # 用分位数阈值，不用绝对分数

        # ① 先按分数降序排序  ② 再过阈值  ③ 最后截断到 top 条
        order = sorted(range(len(cands)), key=lambda i: scores[i].item(), reverse=True)
        picked = [(cands[i], scores[i].item()) for i in order
                  if scores[i].item() >= cutoff.item()][:top]

        rows += dedup_by_minhash([{"prompt": p, "completion": c, "score": s}
                                  for c, s in picked], thr=0.9)
    return rows
```

> **这一段的顺序不能写反**。若写成 `[c for c, s in zip(cands, scores) if s >= cutoff][:top]`，取到的是**过阈值的前 top 条**（按候选生成顺序），而不是**分数最高的 top 条**。两种写法在候选顺序与分数顺序不一致时结果不同，错误写法不会报错，只会静默产出一份质量偏低且偏向「先采样」的训练集。正确顺序是：降序排序 → 阈值过滤 → 截断。

**两个必须写进代码的细节**：

1. 阈值用**分位数**。不同 prompt 的分数基线不同（难题整体偏低），绝对阈值会把难题样本全部筛掉，训练数据向简单题倾斜。
2. 必须去重，否则模型会把同一套高分话术学上几十遍。去重阈值统一为相似度 > 0.9 丢弃；注意方向——「收紧去重」等于**降低**这个阈值（0.95 → 0.9）。

### 4.2 $K$ 的收益与成本

若单次采样产出「优质回答」的概率为 $p$，且 $K$ 条候选**独立同分布**、优质判定为二值且判据固定，则：

$$P(\text{至少一条优质})=1-(1-p)^K$$

**独立性假设在实践中并不成立**：同一 prompt 的 $K$ 条候选共享前缀、共享采样温度与 top_p，错误模式高度相关，因此上式是**乐观上界**。可用经验方法量化相关性带来的损失：对每个 prompt 记录 $K$ 条中优质的条数 $n_p$，用 $\hat p=\bar n_p/K$ 代入上式得到预测值，再与实测的「至少一条优质」比例对比，差距就是相关性造成的损失。差距过大说明采样温度太低或候选太同质，应先提温度。

不同 $p$ 下的收益曲线（由上式直接计算）：

| 单条成功率 $p$ | $K=1$ | $K=2$ | $K=4$ | $K=8$ | $K=16$ |
| --- | --- | --- | --- | --- | --- |
| 0.10 | 0.100 | 0.190 | 0.344 | 0.570 | 0.815 |
| 0.30 | 0.300 | 0.510 | 0.760 | 0.942 | 0.997 |
| 0.50 | 0.500 | 0.750 | 0.938 | 0.996 | 1.000 |

**「$K$ 从 1 到 4 收益最大，之后迅速衰减」只在 $p$ 较大时成立**。$p=0.3$ 时确实 4 条就接近饱和；但 $p=0.1$ 时 $K=4$ 只把成功率从 10% 提到 34%，$K=16$ 才到 81%。所以 $K$ 该取多少，取决于任务本身的单条成功率，不能套固定数字。

成本侧是线性的：$K$ 倍生成 token + $K$ 次 RM 前向。

| $K$ | 推理 token 成本 | 适用 |
| --- | --- | --- |
| 1 | 1× | 延迟敏感的线上主链路 |
| 2~4 | 2~4× | 只对高价值或低置信请求启用 |
| 8 | 8× | 离线造 RFT 数据的默认值 |
| 16+ | 16×+ | 仅离线批量生成；多数投票与 RM 在几百条后都会平台化 |

### 4.3 BoN 的 KL 代价：为什么 $K$ 不能一直加

BoN 虽然不训练策略，但它改变了**采样分布**。记 $\pi$ 为原策略、$\mathrm{BoN}_K$ 为「采 $K$ 条取最高分」的分布。文献中常被引用的闭式是：

$$\mathrm{KL}\big(\mathrm{BoN}_K\,\Vert\,\pi\big)=\log K-\frac{K-1}{K}$$

需要说明的是：Beirami et al.（arXiv:2401.01879）证明这个式子实际上是**上界**而非等式，并给出了更紧的估计器。同一篇工作还给出 BoN 相对参考策略胜率的上界 $K/(K+1)$，并分析了两者的权衡。

| $K$ | $\log K-(K-1)/K$ |
| --- | --- |
| 2 | 0.193 |
| 4 | 0.636 |
| 8 | 1.204 |
| 16 | 1.835 |
| 64 | 3.175 |

**与 08 篇过优化的关系**：BoN 是「不训练策略的过优化」。它与 PPO 走的是同一条路——用更多优化力度换更多代理奖励，代价是离参考分布更远。Gao et al.（arXiv:2210.10760）在合成设定下测得 BoN 与 RL 都会让 gold reward 先升后降，且拐点位置随 RM 规模与数据量平滑变化；Coste et al.（arXiv:2310.02743）进一步显示，BoN 上的过优化可以用集成式保守目标显著缓解。

两点口径提醒：

1. BoN 的 KL 是**采样分布**的 KL，PPO 的 $\mathrm{KL}(\pi_\theta\Vert\pi_{ref})$ 是**权重**的 KL。两者数值不可直接比较，但都是「离 $\pi_{ref}$ 多远」的度量。
2. 因此 $K$ 必须设上限，并与 G4 分布护栏（长度 P95 ≤ 基线+10%、distinct-n ≥ 基线 70%）联合监控。$K$ 越大，输出越容易收敛到 RM 最偏好的那一类话术。

### 4.4 降成本的具体做法

| 手段 | 做法 | 收益与注意 |
| --- | --- | --- |
| 前缀缓存 | 同一 prompt 的 $K$ 条候选共享 prompt 前缀，只算一次 prompt 的 KV Cache | 采样侧开 prefix caching；prompt 越长收益越大 |
| 并发与批处理 | 用 continuous batching 把「多 prompt × $K$」一起打满 | 离线造数据用吞吐优先配置，线上用延迟优先配置，两者不能复用同一套参数 |
| 生成早停 | 设置 stop 序列与 `max_new_tokens`，命中即截断 | 按 P95 长度设上限，避免长尾把成本打穿 |
| 劣质候选提前丢弃 | 生成过程中监控重复度等规则，超阈值即中止该候选 | 只用于离线造数据；用 RM 分数做早停会引入选择偏置 |
| 分级 $K$ | 先采 $K=2$，按 RM 分差决定是否扩到 $K=8$ | 只在高价值或低置信请求上花大 $K$ |
| 一次性摊销 | 用离线大 $K$ 造 RFT 数据并微调，线上保持 $K=1$ | 首选方案；线上延迟不变 |

### 4.5 与自洽性投票的对比

| 维度 | Best-of-N（RM 打分） | 自洽性投票（majority vote） |
| --- | --- | --- |
| 判据 | 连续标量 RM 分 | 离散答案的众数 |
| 监督来源 | 人类偏好标注 → RM | 无需标注，自监督 |
| 适用 | 开放域、主观偏好、答案不唯一 | 答案唯一且可判定（数学、代码、分类） |
| 失效模式 | RM 偏置与奖励黑客（08 篇） | 答案不唯一时众数无意义；错误答案集中时放大错误 |
| 成本 | $K$ 倍生成 + $K$ 次 RM 前向 | $K$ 倍生成 + 答案抽取与聚类 |

两者可组合：按 RM 分对同答案簇加权，取总权重最高的簇（weighted Best-of-N）。这类组合在答案可验证的任务上通常优于单一判据。经验上，多数投票与 RM 在样本数达到几百条后都会平台化——覆盖率还在涨，但「挑得准」的能力不跟着涨，所以不要指望无限加大 $K$。

### 4.6 与其他路线的选型

| 方案 | 是否训策略 | 是否需要在线 RL | 显存 | 上限 | 适合 |
| --- | --- | --- | --- | --- | --- |
| 推理期 BoN | 否 | 否 | 低 | 中 | 快速验证 RM 是否靠谱 |
| RFT / 迭代飞轮 | 是（SFT 式） | 否 | 低 | 中高 | 算力有限、要稳定上线 |
| DPO（07 篇） | 是 | 否 | 中 | 高 | 已有偏好对、想跳过 RM 训练 |
| PPO（06 篇） | 是 | 是 | 高（四模型） | 最高 | 需要细粒度控制、长期迭代 |

**判断顺序**：先用 BoN 验证 RM 与业务指标是否同向 → 若同向，用 RFT 把收益固化进权重 → 若仍需提升且算力充足，再上 PPO。跳过第一步直接上 PPO，等于用最贵的方案去赌一个没验过的打分器。

### 4.7 胜率评测与 Wilson 区间

G6 要求 win rate ≥55% 且 95% 置信区间下界 >50%，样本量 $n\ge 500$ 对起步；平局计 0.5；双向盲评；不一致样本计平局或复评，**不得剔除**。置信区间用 Wilson 区间（$p$ 接近 0 或 1、或 $n$ 较小时 Wald 正态近似失效）：

$$p_{\pm}=\frac{\hat p+\dfrac{z^2}{2n}\ \pm\ z\sqrt{\dfrac{\hat p(1-\hat p)}{n}+\dfrac{z^2}{4n^2}}}{1+\dfrac{z^2}{n}},\qquad z=1.96$$

`code/eval_winrate.py` 实现了双向盲评、平局计 0.5 与 Wilson 区间；`code/common.py` 提供共享的 `wilson_ci`。

---

## 5. 业务实战：客服问答的「零 RL」对齐

**【教学模拟案例】以下数字为示例口径，用于演示方法，非真实实测。**

| 环节 | 配置 | 结果 / gate（示例口径） |
| --- | --- | --- |
| 采样 | SFT 模型，temperature=1.0，$K=8$，2 万条 prompt | 16 万条候选 |
| 打分 | 04 篇 RM（分数已归一化到均值 0、标准差 1） | 每题内取 P60 分位作阈值 |
| 筛选 | 每题先按分数降序，取过阈值的 Top-2 | 约 4 万条（每题 8 条中约 3 条过线，取 Top-2 后每题 2 条） |
| 去重 | MinHash / SimHash，相似度 > 0.9 丢弃 | 约 3.5 万条 |
| 微调 | lr=1e-5，1 epoch，混入 10% 首轮 SFT 数据 | 格式合规 98.6%（G1 ≥98%），意图正确率 92% |
| 评测 | 双向盲评 $n=1200$ 对，平局计 0.5 | win rate 56.8%，Wilson 95% CI [54.0%, 59.6%] |
| 业务指标 | 同批次对照基线 | 一次解决率 +1.8pp（示例口径，需附 CI） |
| 上线 | 线上仍 $K=1$ | 延迟不变 |

win rate 56.8% ≥ 55%、区间下界 54.0% > 50%、$n=1200\ge 500$，符合 G6。注意 200 对下 55% 的样本量不足以证明提升——$n=200$ 时 55% 的 Wilson 下界约 48%，会与「无提升」不可区分。

**【教学模拟案例】多样性塌缩 bad case**：RFT 两轮后，模型对所有问题都回「已为您查询，请稍候」，句式分布明显收窄。定位发现筛选阶段保留了大量同模板高分回答，去重阈值 0.95 太松。处置：去重阈值**降低**到 0.9（收紧）、强制每个意图保留至少 3 种句式、温度提到 1.1 重采一轮、微调时混入 15% 首轮 SFT 数据。

**结论**：拒绝采样最大的风险不是分数不够高，而是分布变窄。分数涨而 distinct-n 掉，说明筛选器正在把策略推向 RM 的单一偏好峰。

**成本账**：造 3.5 万条训练数据需要约 16 万次生成的 token，按 P95 长度做预算；这是**一次性离线成本**，可用低优先级算力排队跑。上线后每条请求仍只生成一次，所以线上 token 成本与延迟不变。

---

## 6. 常见坑与排障清单

| # | 现象 | 根因 | 处置 |
| --- | --- | --- | --- |
| 1 | 输出高度雷同 | 筛选后没去重、温度太低 | 去重阈值降到 0.9、提温度、按意图保底句式数 |
| 2 | 难题全被筛没 | 用了绝对分数阈值 | 改按每个 prompt 内的分位数筛选 |
| 3 | 训练集偏向「先采样」的候选 | 筛选时没先排序就截断 | 先按分数降序排序，再过阈值，最后截断 |
| 4 | RFT 后通用能力下降 | 没混入原始 SFT 数据 | 回放 10%~15%，跑通用能力验证集 |
| 5 | 高分回答其实有事实错误 | RM 有长度或话术偏置 | 回 04 篇修 RM，补一票否决维度 |
| 6 | 线上延迟翻 8 倍 | 直接部署了大 $K$ 的 BoN | 用 RFT 固化收益，线上保持 $K=1$ |
| 7 | 迭代第 3 轮后指标回落 | 分布自我强化、候选趋同 | 默认只跑 2 轮，每轮换验证集，保留回滚点 |
| 8 | 微调后 RM 分数不再涨 | 模型已贴近 RM 局部最优 | 换路线（07 篇 DPO / 06 篇 PPO）或补充新偏好数据 |
| 9 | RM 分数整体偏低、排序失真 | 打分时裸拼接 prompt 与答案 | 统一走 `render_for_rm()` 套 chat template |
| 10 | 胜率 57% 就想放量 | 样本量不足、无置信区间 | 按 G6 补到 $n\ge 500$ 并给 Wilson CI，下界须 >50% |

---

## 7. 实战任务与验收标准

| 级别 | 任务 | 验收标准 |
| --- | --- | --- |
| 必做 | 实现 `best_of_n`，在 100 条验证 prompt 上对比 $K$=1/4/8 | 提交分数、token 成本、延迟、KL 代价四项对比表 |
| 必做 | 构建 RFT 数据集并跑 1 epoch 微调 | 格式合规 ≥98%，坏例回归 100% 通过 |
| 必做 | 跑通 `code/best_of_n.py --dry_run` | 完成 10 条 prompt 的采样、打分、筛选、去重全链路 |
| 进阶 | 画出 K—质量曲线并指出边际收益拐点 | 给出「线上 $K=1$ + 离线 $K=8$」的成本论证 |
| 进阶 | 按 G6 做一次胜率评测 | $n\ge 500$，报 win rate 与 Wilson 95% CI，下界 >50% |
| 挑战 | 制造并修复一次多样性塌缩 | 提交修复前后句式分布、去重阈值与 distinct-n 对比 |

**交付物**：`code/best_of_n.py` 写出的 `rft_dataset.jsonl`、`K对比报告.md`、胜率评测报告。

---

## 8. 小结与自检题

**小结**

1. BoN 用算力换质量，RFT 把质量固化进权重，两者都不需要在线 RL。
2. 筛选必须「先降序排序、再过阈值、最后截断」；阈值用每题内的分位数，去重阈值统一 0.9。
3. $1-(1-p)^K$ 依赖独立同分布假设，实际是乐观上界；$K$ 的最优取值取决于单条成功率 $p$，不能套固定数字。
4. BoN 有 KL 代价，$\log K-(K-1)/K$ 是上界；$K$ 要设上限并与分布护栏联合监控。
5. 迭代默认 2 轮、上限 3 轮；胜率评测按 G6 给样本量与 Wilson 置信区间。

**自检题**

1. 写出 $1-(1-p)^K$，并解释为什么 $K=16$ 通常不划算。
   > 要点：收益随 $K$ 指数饱和而成本线性增长，且 KL 代价随 $\log K$ 增长；$p$ 较大时 $K>8$ 的边际提升很小，线上延迟与 token 成本却成倍增加。
2. 为什么阈值要用每个 prompt 内的分位数？
   > 要点：不同题目分数基线不同，绝对阈值会把难题样本全部淘汰，导致训练数据偏向简单题。
3. 为什么筛选代码必须先排序再截断？
   > 要点：先过滤后截断取的是「过阈值的前 top 条」，与「分数最高的 top 条」不同；错误写法不报错，会静默产出偏向先采样顺序的低质量训练集。
4. RFT 后模型只会说一种套话，定位顺序是什么？
   > 要点：先查筛选去重与温度 → 再查 RM 是否偏好该话术 → 最后用回放数据与句式配额修复。
5. 线上延迟预算不允许翻倍，还能用 BoN 吗？
   > 要点：离线用大 $K$ 造 RFT 数据并微调，线上仍 $K=1$；或只对高价值 / 低置信请求启用 $K=2\sim4$。
6. 什么情况下应该从 RFT 转到 PPO？
   > 要点：RFT 已收敛、RM 与业务指标同向、且需要更细粒度的风格与长度控制并有充足显存时。

---

## 9. 参考资料

- [Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760) — BoN 与 RL 两种优化方式下代理奖励与真实奖励的 scaling law，BoN 过优化的量化出处。
- [Theoretical guarantees on the best-of-n alignment policy](https://arxiv.org/abs/2401.01879) — 证明 $\log n-(n-1)/n$ 是 KL 上界而非等式，并给出胜率上界 $n/(n+1)$ 与更紧的 KL 估计器。
- [Reward Model Ensembles Help Mitigate Overoptimization](https://arxiv.org/abs/2310.02743) — 集成式保守目标在 BoN 与 PPO 上抑制过优化的对照实验。
- [Large Language Monkeys: Scaling Inference Compute with Repeated Sampling](https://arxiv.org/abs/2407.21787) — 覆盖率随采样数的 scaling law，以及多数投票与 RM 在数百样本后平台化的证据。
- [Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171) — 多数投票式自洽性采样的原始方法，作为 BoN 的无监督对照路线。
- [Llama 2: Open Foundation and Fine-Tuned Chat Models](https://arxiv.org/abs/2307.09288) — 用拒绝采样产出 SFT 数据的工程流程，以及 RM 与拒绝采样的配合方式。
