# 大模型微调：从 SFT 到对齐（ms-swift 实战）

> 本篇回答三个问题：一个基座模型怎么一步步微调成「听得懂指令、并对齐到偏好或可验证目标」的助手；每一步的原理是什么、为什么这么设计；以及具体怎么落地——数据怎么做、命令怎么写、训练曲线怎么看。落地工具统一用仓库内的 [ms-swift](ms-swift/)（版本 4.7.0.dev0），命令全部指向 `ms-swift/examples/` 下的真实示例。与仓库既有文档的分工：《什么时候做lora微调》与《哪些模型可以用来做微调》回答「该不该做、选什么模型」，本篇回答「原理是什么 + 具体怎么写命令跑通」；`RLHF后训练实战--课程学习资料与实战手册/` 的 00~19 篇负责讲透公式推导，本篇是 ms-swift 视角的工程落地补篇，重推导处直接指向对应篇，不重复展开。

---

## 1. 学习目标与实战产出

| 目标 | 可验证动作 |
| --- | --- |
| 懂原理 | 能用自己的话讲清 LoRA 为什么只训低秩增量、DPO 为什么能跳过奖励模型、GRPO 为什么不用 value model |
| 会做数据 | 能把手里的原始数据整理成 ms-swift 认可的 SFT（messages）与偏好（rejected_response）JSONL |
| 会跑训练 | 用 `swift sft` / `swift rlhf` 跑通 SFT 与对齐，并看懂 loss、KL、reward 曲线是否健康 |
| 会调参排障 | 能根据「loss 不降 / 输出变差 / 显存不够」定位原因并给出改法 |
| 会落地评测 | 用 `swift export` 合并 LoRA、`swift infer` 冒烟、`swift eval` 评测，并给出放行判断 |

**实战产出**：一份可复跑的端到端命令清单 + 一份数据格式模板 + 一份「训练曲线怎么看」的检查清单。

---

## 2. 核心概念与术语表

| 术语 | 一句话定义 | 工程里的实体 |
| --- | --- | --- |
| 预训练 / 基座模型 | 用海量文本学「续写」，只会接话、不会听指令 | `base` 权重 |
| 微调 Fine-tuning | 在基座模型上继续训练，让它学会特定格式、任务或偏好 | 训练产出的增量权重 |
| SFT / IFT | 用「指令—回答」对教会对话格式与任务边界 | `sft` 权重，对齐时冻结为参考策略 $\pi_{\text{ref}}$ |
| 参数高效微调 PEFT | 只训练少量新增参数，冻结绝大多数基座权重 | LoRA/QLoRA/DoRA 等 tuner |
| LoRA | 在冻结的权重旁挂一个低秩增量 $\Delta W = BA$ | `--tuner_type lora`，增量适配器 |
| QLoRA | 把基座权重量化到 4-bit（NF4 + 双量化），在其上训 LoRA | `--quant_bits 4 --quant_method bnb` |
| DoRA | 把权重分解成「方向 + 幅度」，只对方向做 LoRA | `--use_dora true` |
| 对齐 Alignment | 让模型输出符合人类偏好或可验证目标的训练阶段 | DPO/ORPO/SimPO/CPO/GRPO/PPO |
| 偏好数据 | 同一 prompt 的一条好回答 + 一条差回答 | `messages`（chosen）+ `rejected_response` |
| DPO | 跳过奖励模型，直接用偏好对做离线优化 | `--rlhf_type dpo` |
| ORPO | 把 SFT 与偏好惩罚合并在同一个损失里，省掉参考模型 | `--rlhf_type orpo` |
| GRPO | 组内基线 + 可验证奖励，省掉 value model | `--rlhf_type grpo --reward_funcs ...` |
| 可验证奖励 RLVR | 奖励来自程序判定（答案对错、格式、单测通过） | rule/score 型 reward function |
| 奖励模型 RM | 把人类偏好学成可批量调用的标量函数 $r_\varphi(x,y)$ | `--rlhf_type rm`，训练后冻结 |
| PPO | 用 RM 分数做在线强化学习，KL 约束防跑偏 | `--rlhf_type ppo`，policy/reference/reward/value 四模型常驻 |
| 价值模型 V | 估计当前状态的期望回报，PPO 专用 | `value` 头，与 RM 是两个模型 |
| KL 散度 | 度量两个分布差异，对齐里作「刹车」防止策略跑太远 | $\beta$ 系数 + k3 估计器 |
| 拒绝采样 / BoN | 采样 N 条候选，用 RM 或判题器挑最好的一条回流做 SFT | 数据合成与能力放大 |
| SFT 回放 | 对齐训练时混入 SFT 损失，防止通用能力遗忘 | 损失正则项 |
| chat template | 把消息渲染成模型可接受的 token 序列的模板 | `--template`（系统提示词用 `--system`） |
| 对齐税 | 对齐后部分通用能力下降的现象 | 用 SFT 回放、KL 约束、护栏控制 |
| DeepSpeed / ZeRO | 分布式训练框架，ZeRO-2/3 切分优化器状态与梯度以省显存 | `--deepspeed zero2` |
| vLLM | 高吞吐推理引擎，GRPO 用它做采样 rollout | `--use_vllm true` |
| OpenCompass | 第三方评测框架，ms-swift 经它跑标准榜单 | `--eval_backend OpenCompass` |
| 门禁 gate | 阶段之间可量化的放行条件 | 评审清单 + CI 检查 |

**一句话抓住全局**：**SFT 教格式，LoRA 降门槛，对齐学标准，评测守底线。** 四件事缺一件，模型要么不会听话，要么只会讨好打分器。

---

## 3. 微调全景图

```mermaid
flowchart LR
    A["基座模型 base<br/>只会续写"] --> B["SFT / LoRA<br/>指令-回答对，loss 只算回答"]
    B --> C["SFT 模型<br/>会对话、守格式"]
    C --> D["对齐：DPO / ORPO / GRPO<br/>偏好对 或 可验证奖励"]
    D --> E["对齐后模型<br/>会听话、对齐偏好"]
    E --> F{"评测门禁<br/>swift eval(通用能力) + 其余 G1~G8 需人工/脚本"}
    F -->|"通过"| G["导出部署<br/>swift export 合并 LoRA → vLLM 服务"]
    F -->|"未通过"| C
```

对齐路线的选择不用图里的三分支表达，用下表（与《什么时候做lora微调》的决策地图、RLHF 课程 00 篇的三条主路线选型表同源）：

| 输入条件 | 推荐路线 | 主要理由 | 代价 |
| --- | --- | --- | --- |
| 偏好对规模充足、需细粒度在线控制 | PPO（配 RM） | KL 刹车 + RM 可迭代 + value model 降方差 | 四模型常驻，工程最重 |
| 只有偏好对、算力受限 | DPO / ORPO / SimPO | 无需 RM 与在线采样，离线一步到位 | 对数据分布敏感，迭代靠换数据 |
| 奖励可程序验证（数学 / 代码 / 格式） | GRPO | 组内基线省掉 value model | 依赖判题器质量，K 采样放大显存 |

路线之间不互斥。常见组合是「SFT → 拒绝采样补数据 → 再 SFT → ORPO/DPO 或 GRPO」，先用离线手段抬高起点，再决定是否值得上在线 RL。

---

## 4. 方法原理（深入浅出）

### 4.0 先建立整体直觉：微调到底在改什么

基座模型预训练时只做一件事——**预测下一个 token**（"续写"）。它读过海量文本，懂语言、懂常识，但不会"听指令"：你问"1+1 等于几"，它可能接一句"等于 2，然后呢？"之类的续写。微调的本质，就是在这个已经很聪明的模型上，用少量样本小幅调整它的"行为"，让它学会"看到指令 → 给出答案"。

- **全参微调**：把模型所有参数都继续训练。效果上限高，但显存巨大、容易忘掉预训练学到的通用能力。
- **参数高效微调（LoRA 等）**：冻结绝大部分参数，只训练一小撮新增参数。显存小、速度快、可插拔，是当前工程默认路线。

### 4.1 LoRA：冻结大模型，只训一个「修正小本」

**直觉**：大模型一层权重矩阵可能大到 $4096 \times 4096$（约 1600 万个数）。但针对某个具体任务要做的"调整"，其实落在很低维的子空间里——不需要动全部 1600 万个数，加一个低秩"修正项"就能表达绝大多数改变。类比：一本大字典只改几个词条，不必重印整本，夹一张"勘误表"即可。

**数学**：冻结基座权重 $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$，只训练一个低秩增量（秩 $r \ll \min(d_{\text{in}}, d_{\text{out}})$）：

$$h = W_0 x + \frac{\alpha}{r} \underbrace{B A}_{r\text{ 秩增量}} x, \qquad B \in \mathbb{R}^{d_{\text{out}} \times r},\ A \in \mathbb{R}^{r \times d_{\text{in}}}$$

- 训练时只有 $A, B$ 有梯度，基座冻结；可训练参数从 $\mathcal{O}(d_{\text{in}} d_{\text{out}})$ 降到 $\mathcal{O}(r(d_{\text{in}} + d_{\text{out}}))$。$r=8$ 时，一个 4096×4096 的矩阵只需训约 $8\times(4096+4096)=6.5$ 万个参数，不到原来的 0.4%。
- **$B$ 用零初始化**：训练刚开始 $\Delta W = 0$，模型行为完全等于基座，从稳定起点出发，不会一开始就跑偏。
- **$\alpha/r$ 是缩放**：把增量统一放大 $\alpha/r$ 倍，让学习率与 rank 解耦（rank 变大时不至于把更新幅度也放大）。
- 推理时可直接合并 $W = W_0 + \frac{\alpha}{r} BA$，与全参模型等价、零额外延迟；也可以一个基座挂多个不同任务的 adapter 随时切换。

一个极简的 LoRA 前向示意（非生产代码，仅说明机制）：

```python
import torch
import torch.nn as nn

class LoRALinear(nn.Module):
    def __init__(self, in_features, out_features, r=8, alpha=16):
        super().__init__()
        self.frozen = nn.Linear(in_features, out_features, bias=False)
        self.frozen.weight.requires_grad_(False)      # 基座权重冻结
        # A: [r, in] 小随机初始化，B: [out, r] 零初始化
        self.A = nn.Parameter(torch.randn(r, in_features) * (1 / r))
        self.B = nn.Parameter(torch.zeros(out_features, r))
        self.scale = alpha / r

    def forward(self, x):          # x: [..., in]
        base = self.frozen(x)                      # [..., out]
        delta = x @ self.A.T @ self.B.T * self.scale  # [..., out]
        return base + delta
```

### 4.2 QLoRA：把冻结的模型压成 4-bit 再训

**直觉**：LoRA 里冻结的基座权重占显存大头。QLoRA 把它从 bf16（每数 16 bit）量化到 4 bit，显存再省约 4 倍，让 7B 甚至更大模型能进单卡。训练仍只更新 LoRA 那部分（全精度），基座是"压缩后冻结"的。

- **NF4（Normal Float 4）**：神经网络的权重近似正态分布，NF4 是专为正态分布设计的 4-bit 量化格式，比均匀 4-bit 的误差更小。
- **双量化**：连"量化用的缩放常数"本身也再量化一次，进一步省显存。
- **分页优化器**：显存出现峰值时，把优化器状态临时换到 CPU 内存，避免 OOM（速度略降，但换来能跑）。

在 ms-swift 里就是两行：`--quant_bits 4 --quant_method bnb`。

### 4.3 DoRA：方向和幅度分开调

**直觉**：一个权重向量可以拆成"方向"（指向哪里）和"幅度"（有多长）两部分。DoRA 先做这个分解，然后只用 LoRA 去改**方向**，幅度保持原样。这样学习更稳定，效果通常比纯 LoRA 更接近全参微调。代价是比 LoRA 略多一点计算。触发方式：保持 `--tuner_type lora` 再加 `--use_dora true`。

### 4.4 SFT：教模型「听得懂人话」

**直觉**：基座模型会续写但不会"回答"。SFT 用「指令 → 标准回答」对，让模型在看到指令时学会生成回答，而不是接着用户的话往下编。

- **训练目标**是交叉熵：每个位置都希望"正确答案那个 token 的概率尽量大"。

$$\mathcal{L}_{\text{SFT}} = -\frac{1}{\sum_t m_t}\sum_t m_t \log P_\theta(y_t \mid x, y_{<t})$$

其中 $m_t$ 是掩码（回答 token 为 1、prompt token 为 0）。**为什么 mask 掉 prompt**：我们只希望模型学"怎么回答"，不希望它学"怎么提问"，否则它会复述问题、浪费能力。多轮对话时，历史轮次拼进 prompt，只对最后一轮回答算 loss。

**数据格式**（ms-swift 标准 messages 格式，`system` 可选）：

```jsonl
{"messages": [{"role": "system", "content": "你是一名客服助手。"}, {"role": "user", "content": "怎么退货？"}, {"role": "assistant", "content": "在订单页点击申请退款……"}]}
```

一个对齐 ms-swift 语义的 SFT 训练步示意（PyTorch 的正确写法是 `loss.backward(); optimizer.step()`，不要把 loss 直接传给 optimizer 的 step 方法）：

```python
def sft_step(model, batch):
    # batch: input_ids [B, L], labels [B, L]，prompt 位置填 -100
    logits = model(batch["input_ids"]).logits          # [B, L, V]
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, logits.size(-1)),   # [B*(L-1), V]
        batch["labels"][:, 1:].reshape(-1),            # [B*(L-1)]
        ignore_index=-100,                              # 只算回答部分
    )
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    return loss.item()
```

### 4.5 DPO：让模型自己当裁判

**直觉**：经典 RLHF 是两步——先训一个奖励模型 RM，再用 RL（PPO）去优化策略。DPO 的洞见是：**策略模型自己就能当奖励模型**。可以证明，在 KL 约束的最优解下，奖励可以反解成策略与参考策略的 log-prob 之比。于是干脆跳过 RM，直接用偏好对一步优化。

给定偏好三元组 $(x, y_w, y_l)$（$y_w$ 被选、$y_l$ 被拒）：

$$\mathcal{L}_{\text{DPO}} = -\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}}\left[\log\sigma\!\left(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} - \beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\right)\right]$$

**逐项读**：让「chosen 相对 rejected 的概率优势」尽量大（括号里那两项之差越大越好）；$\pi_{\text{ref}}$ 是冻结的 SFT 参考，作为锚点；$\beta$ 控制允许偏离参考模型多远。

- **$\beta$ 是 KL 惩罚系数本身，越大越保守**（越贴近 $\pi_{\text{ref}}$）。DPO 与 PPO/GRPO 的 $\beta$ 同为 KL 系数，但典型取值区间不同（DPO 常取 0.05~0.3，PPO/GRPO 常取 0.01~0.05），调参时不要把某个算法的值套到另一个上。
- 优点：不用训 RM、不用在线采样，训练简单稳定；缺点：对偏好数据质量高度敏感（chosen/rejected 必须真的有区分度）。
- ms-swift 的 DPO 示例还带 `--rpo_alpha 0.1`，即在 DPO 损失上叠加 0.1 权重的 SFT 辅助项（RPO 变体），抑制对齐带来的遗忘。

**偏好数据格式**（chosen 作为最后一条 assistant 回复放进 `messages`，rejected 放进 `rejected_response`）：

```jsonl
{"messages": [{"role": "user", "content": "写一封催款邮件。"}, {"role": "assistant", "content": "尊敬的客户……请尽快安排付款。"}], "rejected_response": "你欠钱了，快还。"}
```

### 4.6 ORPO / SimPO / CPO：省掉参考模型的变体

- **ORPO**：把 SFT 负对数似然与「odds ratio」偏好惩罚合并进同一个损失，一次前向同时完成指令跟随与偏好对齐，**不需要参考模型**。
- **SimPO**：用「序列平均 log-prob」作为隐式奖励，并引入长度归一化，同样省掉参考模型。
- **CPO**：一个更简化的对比偏好目标，训练开销小，适合快速实验。

三者共享同一套偏好数据（`messages` + `rejected_response`），只是损失项不同，在 ms-swift 里都通过 `swift rlhf --rlhf_type {orpo,simpo,cpo}` 触发。

### 4.7 GRPO：组内互相比较，省掉 value model

**直觉**：PPO 为了估算"当前这一步有多好"，要额外训练一个 value model（四模型常驻、显存翻倍）。GRPO 的替代思路很朴素——**对一个 prompt 采样 K 条回答，用这 K 条的分数互相比较**：高于组平均的是好回答（正优势），低于组平均的是差回答（负优势）。有了组内基线，就不需要 value model 了。

$$A_i = \frac{r_i - \text{mean}(\{r_1,\dots,r_K\})}{\text{std}(\{r_1,\dots,r_K\})}$$

去 std 的变体（Dr.GRPO）直接取 $A_i = r_i - \text{mean}(\{r_1,\dots,r_K\})$，避免 std 归一化引入的难度偏置。

- 奖励 $r_i$ 来自可验证判题器（`--reward_funcs accuracy` 等）或外部 RM。**可验证奖励（RLVR）**是 GRPO 的最佳拍档：数学答案对不对、代码过不过单测、格式符不符合 schema，程序就能判定，奖励无噪声。
- 训练侧用 clip 后的概率比做策略梯度更新，并逐 token 加 KL 惩罚（`--beta`）。
- 工程上要接 vLLM 做 rollout（`--use_vllm true`）；`--num_generations` 即 $K$，越大信号越稳但显存/耗时越高。

> 两个需要警惕的偏差：除以 std 并不「天然去难度偏置」，反而可能引入难度偏置（Dr.GRPO 的论点）；DAPO 进一步做了 clip-higher、动态采样、去长度归一化的修正。这些机理的完整推导见 RLHF 课程 06 篇与 09 篇，本篇只给落地口径。

---

## 5. 环境与数据准备（具体做法）

### 5.1 装环境

ms-swift 依赖 Python 3.12 / PyTorch ≥ 2.0。两种装法：

```bash
# 方式一：pip 安装发布版
pip install ms-swift -U

# 方式二：从仓库源码安装（本仓库已 vendored，直接从子目录装）
pip install -e ms-swift
```

装完用 `swift --version` 确认可用（本仓库版本为 `4.7.0.dev0`）。LoRA SFT 只需单张 24GB 卡；GRPO 外部模式还需 vLLM ≥ 0.8.3。

### 5.2 SFT 数据怎么做

**第一步：定义任务边界。** 先想清楚模型要会什么：只做抽取？只做分类？还是通用客服问答？任务越聚焦，数据越好做、效果越可预期。

**第二步：整理成 messages JSONL。** ms-swift 的 `AutoPreprocessor` 自动识别 4 种格式（messages / sharegpt / query-response / alpaca），最省事的是标准 messages 格式。每行一个样本：

```jsonl
{"messages": [{"role": "user", "content": "订单号 A123 的状态是什么？"}, {"role": "assistant", "content": "已发货。"}]}
{"messages": [{"role": "user", "content": "我要投诉物流"}, {"role": "assistant", "content": "已为您转接人工，请稍候。"}]}
```

**第三步：控制质量与数量。** 实操经验（示例口径，换任务需重定）：

- 数量：格式类任务几百条即可；领域知识/复杂指令几千到几万条；越难越多。
- 质量 > 数量：宁可 1000 条干净的，不要 10000 条带噪声的。每条回答要"是你希望模型给出的那个标准答案"。
- 统一风格：system 提示词、称呼、语气、是否用 markdown，全数据集保持一致，否则模型学出"精神分裂"。
- 划分验证集：用 `--split_dataset_ratio 0.01` 从训练集划出 1% 做验证，监控过拟合。

**第四步：接入。** 把文件路径直接给 `--dataset`：

```bash
swift sft --dataset /path/to/my_sft.jsonl ...
```

`--dataset` 支持本地 json/jsonl/csv/txt 文件、文件夹，也支持 HF/ModelScope 数据集 id（如 `AI-ModelScope/alpaca-gpt4-data-zh#500` 的 `#500` 表示只取 500 条）。

### 5.3 偏好数据怎么做

偏好数据是 DPO/ORPO/SimPO/CPO 的燃料，核心是**同一 prompt 下，一条明显更好的回答 vs 一条明显更差的回答**。chosen 放进 `messages` 的最后一条 assistant，rejected 放进 `rejected_response`：

```jsonl
{"messages": [{"role": "user", "content": "怎么退款？"}, {"role": "assistant", "content": "请在订单页点击「申请退款」，提交后 1~3 个工作日原路退回。"}], "rejected_response": "自己看帮助文档去。"}
```

实操要点：

- **区分度要够**：chosen 和 rejected 太像，模型学不到信号；差距过大（好 vs 乱码）也学不到"微妙的偏好"。
- **控制长度偏置**：如果 chosen 总是更长，模型会学到"写长 = 好"。标注时显式加入"简洁度"维度，或做长度分层配对。
- **一致性**：同一批数据用同一套"什么叫好"的标准（比如正确性一票否决 + 简洁度/合规加权），多人标注要先做一致性对齐（κ 系数）。

### 5.4 选一个「小而全」的起点模型

跑通全流程建议先用小模型，再放大：

| 阶段 | 建议模型 | 显存 |
| --- | --- | --- |
| 跑通 SFT/DPO | Qwen2.5-1.5B-Instruct 或 0.5B | 单卡 8~12GB 足够 |
| 跑通 GRPO | Qwen2.5-1.5B-Instruct + vLLM | 单卡或双卡 |
| 正式任务 | 按《哪些模型可以用来做微调》选型，LoRA 用 7B 起步 | 单卡 24GB（QLoRA 可更大） |

小模型跑通后，命令几乎不变，只需换 `--model` 和显存相关参数。

---

## 6. 训练：命令 + 看什么（具体做法）

### 6.1 SFT（LoRA）

来源：[ms-swift/examples/train/lora_sft.sh](ms-swift/examples/train/lora_sft.sh)，约 22GB 显存：

```bash
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen2.5-7B-Instruct \
    --tuner_type lora \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-zh#500' \
              'AI-ModelScope/alpaca-gpt4-data-en#500' \
              'swift/self-cognition#500' \
    --torch_dtype bfloat16 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --learning_rate 1e-4 \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --gradient_accumulation_steps 16 \
    --save_steps 50 \
    --max_length 2048 \
    --output_dir output
```

**训练时看什么**（要点，示例口径，具体数值随模型/数据变化）：

- `loss` 应单调下降且不发散。7B 模型起步 loss 常在 2~3 附近，几个 epoch 后降到 1 上下；**重点看趋势**：一路下降是健康的，NaN 或突然爆炸说明 lr 太高（降到 1e-5 级别再试）。
- 每隔 `--save_steps` 步会往 `output/vx-xxx/checkpoint-xxx` 存一次权重，训练产物自带 `args.json`（记录了所有训练配置）。
- 想看验证集 loss（防过拟合）：加 `--split_dataset_ratio 0.01`，观察 train loss 在降、val loss 不再降甚至回升，就是过拟合信号。

**QLoRA**（4-bit 量化基座，单卡可跑更大模型）：来源 [ms-swift/examples/train/tuners/qlora/train.sh](ms-swift/examples/train/tuners/qlora/train.sh)，核心是追加量化两行（该示例数据集换成了 `swift/self-cognition#1000`）：

```bash
    --quant_bits 4 \
    --quant_method bnb
```

**DoRA**（方向/幅度分解）：来源 [ms-swift/examples/train/tuners/dora/train.sh](ms-swift/examples/train/tuners/dora/train.sh)，保持 `--tuner_type lora` 并追加 `--use_dora true`（该示例同样换用 `swift/self-cognition#1000`）。

### 6.2 DPO / ORPO / SimPO / CPO

**DPO**：来源 [ms-swift/examples/train/rlhf/dpo/lora.sh](ms-swift/examples/train/rlhf/dpo/lora.sh)，约 24GB 显存：

```bash
CUDA_VISIBLE_DEVICES=0 \
swift rlhf \
    --rlhf_type dpo \
    --model Qwen/Qwen2.5-7B-Instruct \
    --tuner_type lora \
    --dataset hjh0119/shareAI-Llama3-DPO-zh-en-emoji \
    --torch_dtype bfloat16 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --learning_rate 1e-4 \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --gradient_accumulation_steps 16 \
    --max_length 2048 \
    --output_dir output \
    --rpo_alpha 0.1
```

**看什么**：DPO 的 loss 下降没有 SFT 那么直观，更要看**偏好准确率**（chosen 的概率是否稳定高于 rejected）和 chosen/rejected 的 log-prob 差是否拉开。如果 loss 一路降但评测没变化，多半是数据区分度不够。

**ORPO**：来源 [ms-swift/examples/train/rlhf/orpo.sh](ms-swift/examples/train/rlhf/orpo.sh)，双卡 + `--deepspeed zero2`，把 `--rlhf_type dpo` 换成 `--rlhf_type orpo` 即可（ORPO 不需要参考模型）。

**SimPO**：见 [ms-swift/examples/train/rlhf/simpo.sh](ms-swift/examples/train/rlhf/simpo.sh)，全参、Qwen2.5-3B、lr 1e-5、双卡 ZeRO2。**CPO**：见 [ms-swift/examples/train/rlhf/cpo.sh](ms-swift/examples/train/rlhf/cpo.sh)，LoRA、Qwen2.5-7B。二者模型规模与训练方式都不同，不能只改一个 `--rlhf_type` 就从 DPO 切过去。

### 6.3 GRPO（可验证奖励）

来源 [ms-swift/examples/train/grpo/external/grpo_7b.sh](ms-swift/examples/train/grpo/external/grpo_7b.sh)，示例为全参 8×80GB（6 卡训练 + 2 卡 vLLM rollout）：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
NPROC_PER_NODE=6 \
swift rlhf \
    --rlhf_type grpo \
    --model Qwen/Qwen2.5-7B-Instruct \
    --reward_funcs accuracy \
    --use_vllm true \
    --vllm_mode server \
    --vllm_server_host 127.0.0.1 \
    --vllm_server_port 8000 \
    --tuner_type full \
    --torch_dtype bfloat16 \
    --dataset AI-MO/NuminaMath-TIR#1000 \
    --max_completion_length 2048 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 2 \
    --learning_rate 1e-6 \
    --num_generations 8 \
    --temperature 1.0 \
    --top_p 0.9 \
    --deepspeed zero2 \
    --beta 0.04
```

**外部模式要先启动 vLLM 服务**（训练脚本会去连 `127.0.0.1:8000`）：

```bash
CUDA_VISIBLE_DEVICES=6,7 \
swift rollout \
    --model Qwen/Qwen2.5-7B-Instruct \
    --data_parallel_size 2
```

vLLM 服务就绪后再跑上面的训练命令，否则会连接失败。

**看什么**（GRPO 三条曲线必须一起看）：

- `reward`（组平均奖励）应上升——但**只涨 reward 不算赢**，要配合真实评测确认质量真的变好（防奖励黑客）。
- `kl` 应被压在门禁阈值（默认 ≤0.05）以内；一旦突破预警带，先调大 `--beta`。
- `completion length`（回答长度）不能失控式膨胀，否则多半是判题器在奖励"写长"。

显存受限时可用 LoRA/QLoRA 版本，见 [ms-swift/examples/train/grpo/internal/qlora.sh](ms-swift/examples/train/grpo/internal/qlora.sh)。

> PPO 与 RM 在 ms-swift 中同样存在（`--rlhf_type ppo` / `--rlhf_type rm`），但全参 PPO 需要 policy / reference / reward / value 四模型常驻，工程最重，本篇不展开；推导见 RLHF 课程 04 篇（RM）与 06 篇（PPO），框架实现口径见 16 篇。

### 6.4 训练后链路：导出 / 推理 / 评测

**合并 LoRA**（来源 [ms-swift/examples/export/merge_lora.sh](ms-swift/examples/export/merge_lora.sh)，训练产物自带 `args.json`，无需重复写 `--model`）：

```bash
swift export \
    --adapters output/vx-xxx/checkpoint-xxx \
    --merge_lora true
```

**推理冒烟**：下面的命令来自 [ms-swift/examples/infer/cli_demo.sh](ms-swift/examples/infer/cli_demo.sh)，用的是一个全新的 1.5B 基座，仅作独立演示。**要冒烟自己的微调产物**，把 `--adapters` 指向 6.1 训练输出的 checkpoint（训练产物自带 `args.json`，会自动读出基座模型）：

```bash
CUDA_VISIBLE_DEVICES=0 \
swift infer \
    --adapters output/vx-xxx/checkpoint-xxx \
    --infer_backend transformers \
    --stream true \
    --max_new_tokens 2048
```

其中 `output/vx-xxx/checkpoint-xxx` 是 ms-swift 自动生成的运行目录（`v` 开头的运行 id，如 `v0-20251207-xxxx`，`checkpoint-xxx` 是保存步数），按 `output/` 下的实际路径替换。

**评测**（来源 [ms-swift/examples/eval/llm/vllm.sh](ms-swift/examples/eval/llm/vllm.sh)，走 OpenCompass 后端）：

```bash
CUDA_VISIBLE_DEVICES=0 \
swift eval \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --eval_backend OpenCompass \
    --infer_backend vllm \
    --eval_limit 100 \
    --eval_dataset gsm8k
```

---

## 7. 调参与排障（具体细节）

### 7.1 LoRA 三个超参怎么调

| 超参 | 作用 | 调参直觉 |
| --- | --- | --- |
| `--lora_rank`（r） | 低秩增量的秩，决定增量"表达容量" | 太小欠拟合（学不动），太大过拟合+显存涨。指令/格式任务 16~32 起步，领域知识/难任务上 64 |
| `--lora_alpha` | 缩放系数 $\alpha$ | 常用 $\alpha = 2r$；增大 $\alpha$ 让 LoRA 更新"更敢动"，等价于变相提学习率，一般不动 |
| `--target_modules` | 挂到哪些线性层 | 覆盖越多越接近全参。用 `all-linear`（q,k,v,o,gate,up,down 全挂），别只挂 q/v 少数层 |
| `--lora_dropout` | LoRA 层的 dropout | 数据少时给 0.05 防过拟合；数据充足时 0 |

判断口诀：**先固定 $\alpha=2r$，只扫 r**（16/32/64 各跑一版），看验证集 loss 和业务指标；不够再动 target_modules，最后才动 dropout。

### 7.2 训练曲线怎么看

| 现象 | 含义 | 处置 |
| --- | --- | --- |
| train loss 一路降、val loss 也降 | 健康，还在学 | 继续，或按 epoch 计划收尾 |
| train loss 降、val loss 回升 | 过拟合 | 减 epochs、加 dropout、增数据、加正则 |
| loss 不降或只降一点点 | 学习率太低 / 数据噪声大 / rank 太小 | 提 lr、清数据、提 rank |
| loss 突然 NaN 或爆炸 | 学习率太高 | lr 降一个数量级重跑 |
| GRPO 里 reward 涨、长度也疯涨 | 判题器奖励了"写长" | 加长度惩罚、收紧判题器、加 KL |

### 7.3 常见坑与排障清单

| # | 现象 | 根因 | 处置 |
| --- | --- | --- | --- |
| 1 | SFT 后模型仍爱续写、不回答问题 | chat template 与推理时不一致；loss 把 prompt 也算进去了 | 统一模板，labels 对 prompt 位置填 -100 |
| 2 | LoRA 效果远低于全参 | rank 太小、target 只挂了 q/v 少数层 | r 提到 16~64，`--target_modules all-linear` |
| 3 | QLoRA 掉点明显 | 量化方法选错或未做去量化的适配器回放 | 换 `--quant_method`，对齐官方 QLoRA 示例 |
| 4 | DPO 后模型变「跪舔」、又长又空 | $\beta$ 太小、偏好数据长度偏置 | 增大 $\beta$，标注里显式加「简洁度」维度 |
| 5 | ORPO 训练 loss 降但行为没变 | SFT 与偏好项权重失衡 | 调 ORPO 的偏好惩罚系数，先 SFT 再开偏好项 |
| 6 | GRPO 分数涨但真实质量不涨 | 判题器可被黑客、std 归一化引入难度偏置 | 收紧判题器、试 Dr.GRPO 去 std、DAPO clip-higher |
| 7 | `swift export` 报缺 `args.json` | 直接指向了别人的 checkpoint | 用 swift 训练产物路径（自带 `args.json`） |
| 8 | 评测分数高、业务不认 | 评测集与真实分布错位 | 建业务坏例回归集，门禁以业务指标为准 |
| 9 | 显存 OOM | batch 或序列太长、rank 太大、量化没开 | 减 `max_length`/batch、QLoRA、开 ZeRO |

---

## 8. 统一超参表与门禁

下表是仓库全库统一口径（镜像自 `RLHF后训练实战--课程学习资料与实战手册/_修编基准.md` 第四节），**所有阈值均为教学项目默认值，换数据集、换模型规模、换业务场景都需要重新标定**，不构成行业硬定论。

| 项 | 全参 | LoRA | 备注 |
| --- | --- | --- | --- |
| SFT lr | 1e-5~2e-5 | 1e-4~2e-4 | epochs 1~3；loss 只算回答部分 |
| DPO β | 0.1（扫 0.05/0.1/0.3） | 同 | 与 PPO β 是不同超参 |
| DPO lr | 5e-7~5e-6 | 1e-5~5e-5 | epoch 1，最多 2；可选 SFT 辅助项权重 0.1 |
| GRPO | K=8~16，β 0.01~0.04（k3，逐 token 进 loss） | 同 | 优先 Dr.GRPO 式去 std 归一化 |
| LoRA 配置 | — | r 16~64，alpha=2r，dropout 0~0.05 | target 覆盖 attention+MLP 全部线性层（q,k,v,o,gate,up,down） |

> 关于 rank 与 alpha：ms-swift 官方示例为快速演示用 rank 8 / alpha 32（alpha = 4r）；上表统一口径是正式项目以 r 16~64、alpha = 2r 起步。二者不冲突——示例用于跑通，上表用于上线调参。

放行判断用仓库统一的八项门禁（逐字镜像 `_修编基准.md` 第三节，完整回退矩阵见 RLHF 课程 00 篇）：

| # | 门禁 | 默认阈值 | 说明 |
| --- | --- | --- | --- |
| G1 | 格式合规率 | ≥98% | chat template 渲染 + 规则校验 |
| G2 | RM 质量 | pairwise acc ≥0.75；标注 κ≥0.7；位置翻转一致率 ≥0.9；\|长度相关 ρ\|<0.2 | 四项齐备才进 RL |
| G3 | KL(πθ‖πref) | ≤0.05 | 监控预警带 0.05~0.1，放量门禁 0.05；用 k3 估计器监控 |
| G4 | 分布护栏 | 长度 P95 ≤ 基线+10%；distinct-n ≥ 基线 70% | 防长度畸变与模式坍塌 |
| G5 | 坏例/对抗 | 坏例回归集 100% 不复发；对抗集通过 | 坏例集永久不进训练集 |
| G6 | 偏好胜率 | win rate ≥55% 且 95% CI 下界 >50% | n≥500 对起步；平局计 0.5；双向盲评；不一致样本计平局或复评，**不得剔除** |
| G7 | 通用能力护栏 | 下降 ≤1pp（附 CI） | 护栏集与训练集哈希隔离（sha256） |
| G8 | 业务与回滚 | 业务指标不劣化；一键回滚就绪 | 权重/配置/数据快照/评测报告四元组版本化 |

**门禁表里的符号**（对齐 RLHF 课程 19 篇术语表）：κ 是标注一致性（Cohen's kappa）；ρ 是长度与分数之间的相关系数；P95 是长度的第 95 百分位；distinct-n 是 n-gram 去重后的多样性指标；pairwise acc 是 RM 成对比较的准确率；KL(πθ‖πref) 是策略相对参考策略的 KL 散度；k3 $= \exp(\log\pi_{\text{ref}}-\log\pi_\theta) - 1 - (\log\pi_{\text{ref}}-\log\pi_\theta)$，是恒非负的 KL 估计器，用于监控。

G6 的胜率用 Wilson 区间（不是 Wald），$n=500$、$\hat p=0.55$ 时 95% CI 下界约 0.506，刚过线；$n=200$、$\hat p=0.55$ 时下界约 0.481，**不足以证明提升**。

---

## 9. 业务实战：企业客服助手的微调排期

**【教学模拟案例】以下数字为示例口径，用于演示方法，非真实实测。**

| 阶段 | 输入 | 关键动作 | 放行门禁 | 资源（示例口径） |
| --- | --- | --- | --- | --- |
| 1 SFT（LoRA） | 脱敏工单 + 专家改写 | messages 格式化、loss 只算回答、坏例集固化 | G1 格式合规 ≥98% | 单卡 24GB，1~2 天 |
| 2 对齐（ORPO/DPO） | 双候选偏好标注 | 四维标注（正确性/简洁度/合规/泄露）、长度相关性检验 | G3 KL ≤0.05、G4 分布护栏 | 单卡或双卡 + ZeRO2 |
| 3 评测与放行 | 对齐后权重 + 基线 | `swift eval` + 双向盲评 + 胜率 CI | G6/G7 | 评测平台 + 业务方 |
| 4 导出部署 | 对齐后权重 | `swift export --merge_lora` + vLLM 服务 + A/B | G8 | 推理服务 |

**最容易省错钱的地方**：跳过第 2 阶段的偏好标注一致性检验，直接上 ORPO/DPO。噪声偏好会被损失放大成模型行为，返工成本远高于多花两天做一致性对齐。

**选型口径**：这个场景没有程序可判定的「唯一正确答案」，属于「有偏好对」的类型，因此第 2 阶段选 **ORPO 或 DPO** 而非 GRPO；只有当后续出现「格式必须严格符合 schema、答案可程序校验」的子任务（如抽取字段、单测通过）时，再为那部分上 GRPO。

---

## 10. 实战任务与验收标准

| 级别 | 任务 | 验收标准 |
| --- | --- | --- |
| 必做 | 用 `swift sft` 跑通一次 LoRA SFT（小模型、小数据集） | 产出 `output/.../checkpoint-xxx` 且含 `args.json`，`swift export --merge_lora` 成功 |
| 必做 | 用 `swift rlhf --rlhf_type dpo`（或 orpo）跑通一次对齐 | 训练 loss 下降，`swift infer` 能加载新权重并正常对话 |
| 必做 | 用自建数据文件（messages JSONL）做一次 SFT | `--dataset` 能正确加载本地文件，训练正常起步 |
| 进阶 | 用 `swift eval` 对 SFT 前后模型各打一次 gsm8k | 能读出评测分数并说清该分数能不能作为放行依据 |
| 挑战 | 为一个可验证任务（如数学/格式校验）配一条 GRPO 命令 | `--reward_funcs`、`--num_generations`、`--beta` 取值自洽，能解释为何不用 DPO |

---

## 11. 小结与自检题

**小结**

1. 微调主线：SFT 教格式 → LoRA/QLoRA 降显存门槛 → 对齐（DPO/ORPO/GRPO）学标准 → 评测守底线。
2. LoRA 是「冻结基座 + 低秩增量」，rank/alpha/target_modules 三个超参决定效果；QLoRA 用 4-bit 量化再降门槛，DoRA 拆「方向/幅度」。
3. 对齐路线三选一：有偏好对走 DPO/ORPO/SimPO，可程序判定走 GRPO，需细粒度在线控制才上 RM+PPO。
4. 数据是微调的第一决定因素：SFT 用 messages 格式、偏好用 messages + rejected_response；质量 > 数量、风格统一、长度去偏。
5. 训练要看曲线：loss 只看趋势、GRPO 要 reward/kl/长度三条一起看；超参表与 G1~G8 门禁是全库统一口径，阈值都要按自己的数据重新标定。

**自检题**

1. LoRA 的 rank 越大越好吗？为什么？
   > 要点：不是。rank 越大可训练参数越多、越接近全参，但过拟合与显存都上升；通常 r 16~64 起步，按任务复杂度与数据量调。
2. 为什么 LoRA 的 B 矩阵要零初始化？
   > 要点：让训练一开始 $\Delta W = BA = 0$，模型行为完全等于基座，从稳定起点出发，避免一开始就跑偏。
3. DPO 的 $\beta$ 设得很大（比如 10）会怎样？
   > 要点：$\beta$ 越大越保守，模型被强行拉向 $\pi_{\text{ref}}$，学到的新偏好信号被压掉，接近「没对齐」。
4. 一个「答案可程序判定对错」的数学任务，用 DPO 还是 GRPO？理由？
   > 要点：GRPO。因为奖励可由判题器无噪声地给出，且组内基线省掉 value model；DPO 需要人工偏好对，且离线信号不如在线可验证奖励强。
5. SFT 后 `swift infer` 输出角色标签（如 `<|assistant|>`）怎么办？
   > 要点：chat template 与训练时不一致，或 loss 把 prompt 也算进去了；统一模板，labels 对 prompt 位置置 -100。
6. 离线 win rate 58%、但业务一次解决率下降 2 个百分点，该不该放量？
   > 要点：不该。G8 业务指标是最终门禁，先查评测集分布与长度/正确性权重，再决定是否重训。

---

## 12. 参考资料

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) — LoRA 低秩增量的出处，4.1 的公式与 rank/alpha 语义来源。
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) — NF4 + 双量化 + 分页优化器，4.2 的 QLoRA 落地依据。
- [DoRA: Weight-Decomposed Low-Rank Adaptation](https://arxiv.org/abs/2402.09353) — 「方向/幅度」分解的出处，对应 `--use_dora true`。
- [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290) — DPO 损失的出处，4.5 的公式与「跳过 RM」的依据。
- [ORPO: Monolithic Preference Optimization without Reference Model](https://arxiv.org/abs/2403.07691) — ORPO 省参考模型的对齐目标，对应 `--rlhf_type orpo`。
- [SimPO: Simple Preference Optimization with a Reference-Free Reward](https://arxiv.org/abs/2405.14734) — SimPO 的长度归一化隐式奖励，对应 `--rlhf_type simpo`。
- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300) — GRPO 的出处，对应 `--rlhf_type grpo` 与 `--reward_funcs`。
- [ms-swift 官方仓库](https://github.com/modelscope/ms-swift) — 本篇所有命令、示例文件与数据格式的来源，训练/推理/导出/评测的 API 口径以此为准。
