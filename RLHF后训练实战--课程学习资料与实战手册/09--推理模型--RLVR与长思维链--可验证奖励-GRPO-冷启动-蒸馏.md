# 09 推理模型与 RLVR：当奖励能被程序精确判定

> 本篇解决一个问题：当任务的最终答案能被程序精确判定时，为什么还要用「学」出来的奖励模型。本篇把第 08 篇「打分器有洞」的结论从根上换掉——用判题器（verifier）替代奖励模型，并给出 GRPO 组内基线的完整推导、实现与排障。它是长思维链（Long CoT）、GRPO、测试时计算这条技术线的起点；第 13 篇讲蒸馏与合成数据时会复用本篇的判题器与拒绝采样思路，第 15 篇讲工业配方时会把本篇当作「推理支路」的一个选项。

---

## 1. 学习目标与产出

| 目标 | 可验证动作 |
| --- | --- |
| 分得清两类奖励 | 能对比 $r_\varphi(x,y)$（学出来的）与判题器（写出来的）在偏差、成本、可迭代性上的差别 |
| 搭得起 RLVR 回路 | 能实现「判题器 → 组内基线 → 策略更新」完整闭环，并跑出非零梯度 |
| 讲得清 GRPO 的三次修正 | 能说明原始 GRPO、Dr.GRPO、DAPO 各自改了什么、为什么改 |
| 控得住长思维链 | 能给出长度预算、格式奖励、重复检测、截断 mask 四项配置 |
| 会做测试时计算 | 能说明自洽性投票 / Best-of-N 与训练时 RL 的分工与成本 |
| 会写防作弊的判题器 | 能给出结果集比较语义、沙箱隔离、超时与资源限制的具体约定 |

**实战产出**：判题器 reward 函数与 GRPO 训练入口（落在 `code/train_grpo.py`，含 `--loss_type dapo|dr_grpo`、`--scale_rewards none`、`--mask_truncated_completions`）、判题器单测（覆盖三类任务 + 至少两种作弊手法）、推理能力评测报告（正确率 / 长度 / 判题器绕过率三张曲线）。

---

## 2. 核心概念与术语

| 术语 | 定义 | 工程要点 |
| --- | --- | --- |
| RLVR | 可验证奖励的强化学习（Reinforcement Learning with Verifiable Rewards） | 奖励来自判题器，不是 RM |
| 判题器 / verifier | 检查答案对错的程序：答案匹配、单元测试、SQL 执行结果 | 必须防作弊、耗时可控、判定语义明确 |
| 规则奖励 | 判题器给出的确定性奖励（准确性 + 格式） | 无偏好噪声，但覆盖不了不可判定任务 |
| 长思维链 Long CoT | 模型先写推理过程再给答案 | token 预算按 P95 估，训练与推理要分别设 |
| GRPO | 同一 prompt 采 $G$ 条，用组内统计量做基线，省掉 value model | 出处 DeepSeekMath（arXiv:2402.03300） |
| 组内基线 | 用同组奖励的均值作为基线 | 任何 per-prompt 基线都有此性质，非 GRPO 独有 |
| 零优势组 | 组内 $G$ 条奖励完全相同，优势恒为 0 | 浪费整批 rollout 算力，需动态采样 |
| 冷启动 cold start | 先用少量高质量 CoT 做 SFT，再上 RL | 稳定性 / 可读性选择，**不是**必要前置 |
| clip-higher | DAPO 解耦上下裁剪界，$\varepsilon_{\text{high}}>\varepsilon_{\text{low}}$ | 缓解熵坍塌与探索过早收缩 |
| 动态采样 | 丢弃全对 / 全错组，继续采样补满有效批次 | 改变训练分布并增加生成成本，须设上限 |
| 长度归一化 | 按 $1/\|o_i\|$ 聚合 token 损失 | 引入长度偏置：长回答的每 token 惩罚被稀释 |
| 自洽性投票 | 采多条推理路径，对最终答案多数表决 | 测试时计算，不改权重 |
| 测试时计算 | 推理阶段多花 token 换准确率 | 与训练时 RL 是两条独立预算 |
| 蒸馏 | 用大模型的推理轨迹 SFT 小模型 | 一次性成本；R1 报告小模型蒸馏优于同尺寸直接 RL |
| R1-Zero | 直接在基座上做 GRPO + 规则奖励的路线 | 证明纯 RL 也能涌现长 CoT，代价是可读性 |

**一句话抓住**：**RLHF 的奖励是「学」出来的，RLVR 的奖励是「写」出来的**；写出来的没有偏好噪声，但只覆盖能被判定的任务，而判题器本身也要防钻空子——奖励的完整性等于判题器的完整性。

---

## 3. 全景图

### 3.1 RLVR 单步回路

```mermaid
flowchart LR
    Q["题目 x<br/>数学 / 代码 / SQL"] --> G["策略采 G 条<br/>含长 CoT"]
    G --> V["判题器<br/>答案匹配 / 单测 / 执行结果"]
    V --> R["r_i ∈ {0,1} 或连续分"]
    R --> A["组内基线<br/>A_i = r_i − mean"]
    A --> U["GRPO 更新策略<br/>无 RM / 无 value model"]
    U --> G
```

### 3.2 DeepSeek-R1 的四阶段配方与 R1-Zero 对照

```mermaid
flowchart TD
    B0["基座模型<br/>DeepSeek-V3-Base"] --> Z["R1-Zero 路线<br/>直接 GRPO + 规则奖励"]
    Z --> O1["涌现长 CoT<br/>自我验证 / 反思 / 回溯"]
    O1 --> W1["缺陷：可读性差<br/>语言混杂"]
    B0 --> S1["阶段一 冷启动 SFT<br/>数千条高质量长 CoT"]
    S1 --> S2["阶段二 推理导向 RL<br/>GRPO + 准确性/格式规则奖励"]
    S2 --> S3["阶段三 拒绝采样 SFT<br/>判题器过滤 + 多领域混合"]
    S3 --> S4["阶段四 全场景 RL<br/>有用性 + 安全性"]
    S4 --> D["蒸馏到 1.5B~70B<br/>线上可部署尺寸"]
```

- **R1-Zero**：跳过 SFT，直接在基座上做大规模 GRPO，奖励只有规则式的准确性奖励 + 格式奖励，**不用神经网络 RM**（这正是防 RM 黑客的关键）；AIME 2024 pass@1 由 15.6% 升到 71.0%，多数投票后 86.7%。训练中自发出现反思、验证、回溯等行为。
- **R1 四阶段**：冷启动 SFT → 推理 RL → 拒绝采样 SFT → 全场景 RL。冷启动的作用是把 R1-Zero 的可读性问题补回来，不是给 RL「提供梯度」。
- **蒸馏优于直接 RL**：R1 报告把 R1 的推理轨迹蒸馏到 Qwen / Llama 系列小模型（1.5B~70B），在多个推理基准上超过同尺寸直接做 RL 的模型，且算力成本低得多。工程含义：预算有限时，先蒸馏再考虑在目标尺寸上跑 RL。

### 3.3 训练门禁流（阈值见第 19 篇门禁表，本处为教学项目默认值）

```mermaid
flowchart TD
    S1["冷启动 SFT（可选）<br/>数千条高质量 CoT"] --> G1{"G1: 格式合规率 ≥ 98%<br/>且判题器能给出非零奖励"}
    G1 -->|通过| S2["RLVR 训练<br/>G=8~16，长度预算按 P95 定"]
    G1 -->|不通过| S1
    S2 --> G2{"G3 / G4: KL ≤ 0.05<br/>长度 P95 ≤ 基线 + 10%"}
    G2 -->|通过| S3["蒸馏 / 测试时计算<br/>压回小模型或线上策略"]
    G2 -->|不通过| S2
    S3 --> S4["上线 + 难度分层监控 + 一键回滚"]
```

### 3.4 测试时计算谱系（一句带过）

OpenAI o1 验证了推理侧扩展的可行性但未公开方法；社区复现路径包括蒙特卡洛树搜索、多智能体、Best-of-N with Verification（见第 05 篇），以及 s1（arXiv:2501.19393）的最简方案：1,000 条 s1K 数据 SFT + budget forcing。本篇只关心其中的训练侧一支。

---

## 4. 推导与伪代码

### 4.1 判题器（比奖励模型更需要防作弊）

```python
def verifier(task, completion):
    """
    task: 任务对象，含 type / gold / tests / db 句柄（示意接口）
    completion: 模型输出字符串
    返回 (标量奖励 float, 判题标签 str)
    """
    if not format_ok(completion):                    # 结构不合法直接 0
        return 0.0, "format"
    if contains_answer_leak(completion, task.prompt):  # 抄题面 / 硬编码答案
        return 0.0, "leak"
    ans = parse_final_answer(completion)
    if task.type == "sql":
        return float(sql_result_equal(ans, task)), "sql"
    if task.type == "code":
        return run_unit_tests(ans, task.tests), "code"
    return float(normalize(ans) == normalize(task.gold)), "math"
```

判题器必须能拒绝「没推理但蒙对」：代码题跑单测而非字符串比对；数学题做数值归一化并防题面泄漏；SQL 题执行后比对**结果集**而非 SQL 文本。第 08 篇的奖励黑客在这里同样存在，只是从「骗 RM」变成「骗判题器」。

**SQL 判题的完整约定**（只写 `execute(a) == execute(b)` 是不够的）：

| 维度 | 约定 | 理由 |
| --- | --- | --- |
| 列序 | 不敏感：按列名对齐；无列名时按列集合匹配 | `SELECT a,b` 与 `SELECT b,a` 语义等价 |
| 行序 | 不敏感：按多重集比较；题目显式带 ORDER BY 时才敏感 | 无 ORDER BY 的结果集顺序未定义 |
| 重复行 | 保留：多重集比较，不去重 | 去重会放过 `SELECT DISTINCT` 语义错误 |
| 数值列 | 按容差比较（如相对误差 1e-6） | 浮点尾数差异不应判错 |
| NULL | 约定 `NULL` 与 `NULL` 视为相等 | SQL 默认三值逻辑，需显式约定 |
| 沙箱隔离 | 只读账号 + 只读事务 + 语句白名单（仅 SELECT）+ 禁多语句 | 防止写操作与注入 |
| 资源限制 | `statement_timeout`、返回行数上限、只读副本或内存快照库 | 单条 SQL 不能拖垮训练 |
| 副作用 | 每次执行前重置状态；执行失败一律记 0 且不重试 | 保证同题可重复、可比较 |
| 超时 | 超时记 0 并打标签，**不**让判题器抛异常中断训练 | 训练循环不能被单题毒死 |

超时的另一层含义：判题器是 rollout 的同步依赖，必须限制单次判定耗时并统计判题耗时 P95，否则生成吞吐会被判题拖成瓶颈。

### 4.2 GRPO 目标函数与三次修正

**原始 GRPO（DeepSeekMath, arXiv:2402.03300）**：对每个问题 $q$ 从旧策略采 $G$ 条输出 $\{o_1,\dots,o_G\}$，各自得分 $r_1,\dots,r_G$，

$$A_i=\frac{r_i-\mathrm{mean}(r_1,\dots,r_G)}{\mathrm{std}(r_1,\dots,r_G)}$$

$$\mathcal{J}_{\text{GRPO}}(\theta)=\mathbb{E}\left[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{\lvert o_i\rvert}\sum_{t=1}^{\lvert o_i\rvert}\Big(\min\big(\rho_{i,t}A_i,\ \mathrm{clip}(\rho_{i,t},1-\varepsilon,1+\varepsilon)A_i\big)-\beta\,\widehat{KL}_{i,t}\Big)\right]$$

其中 $\rho_{i,t}=\dfrac{\pi_\theta(o_{i,t}\mid q,o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t}\mid q,o_{i,<t})}$ 为 token 级概率比，$\widehat{KL}_{i,t}$ 为 k3 估计量。

**两处归一化都是偏置来源**，Dr.GRPO（arXiv:2503.20783）逐一指出：

1. **除以 $\mathrm{std}$ 引入难度偏置**。当题目极简单（全对）或极难（全错）时，$\mathrm{std}$ 很小，微小的奖励差被放大成很大的优势，梯度被过度加权到这些极端难度题上，而这些题上的奖励差本质是噪声。**注意方向**：减去均值去掉的是题目难度偏移（这是 per-prompt 基线的共性，RLOO、REINFORCE++ 的 per-prompt 变体同样具备），除以 std 则是**引入**难度偏置。「同题内比较天然去难度偏置」是错误断言。
2. **除以 $\lvert o_i\rvert$ 引入长度偏置**。长回答的每 token 惩罚被稀释，于是错误回答被激励越写越长——论文实测到错误响应长度在训练中人为增长。Dr.GRPO 的修正：去掉 std 缩放，并把 $1/\lvert o_i\rvert$ 换成全局常数（`max_completion_length`）。

**DAPO（arXiv:2503.14476）** 针对长 CoT 场景再改四项：

| 改动 | 做法 | 解决的问题 |
| --- | --- | --- |
| clip-higher | 解耦上下界，$\varepsilon_{\text{low}}=0.2$、$\varepsilon_{\text{high}}=0.28$ | 正优势动作的概率增长空间被上界卡死 → 熵坍塌、探索过早收缩 |
| 动态采样 | 丢弃组内准确率为 0 或 1 的 prompt 组，继续采样补满有效批次 | 零优势组白占 rollout 算力 |
| token-level 聚合 | 按整个有效批次的动作 token 数归一化，而非「先序列平均再组平均」 | 长短回答的 token 权重失衡 |
| 超长处理 | 识别被截断的 completion，mask 掉或给软长度惩罚 | 未写完的推理被直接判错 → 奖励噪声 |

DAPO 在其设定里还移除了 KL 项，这是针对可验证、分布稳定的长 CoT 任务的特定选择，**不能直接推广**到奖励含噪声或分布漂移明显的任务。

**KL 项的估计器与注入位置**（基准五.3）：统一用 k3 估计器

$$\widehat{KL}_{k3}=\exp\big(\log\pi_{\text{ref}}-\log\pi_\theta\big)-1-\big(\log\pi_{\text{ref}}-\log\pi_\theta\big)\ge 0$$

函数签名全套统一为 `approx_kl(logp, logp_ref, mask)`（实现在 `code/common.py`）。k1（$\log\pi_\theta-\log\pi_{\text{ref}}$）无偏但可负，用于 reward 惩罚项；k3 非负，用于监控与 loss。GRPO 的做法是**逐 token 把 KL 加进 loss**，与 token-level 聚合保持一致，而不是像经典 PPO 那样把 KL 折扣进 reward 再走 GAE。基准口径：GRPO $G=8\sim16$，$\beta=0.01\sim0.04$（k3，逐 token 进 loss）。

### 4.3 组内基线的正确实现（含题–答错配坑）

```python
import torch

def grpo_step(policy, ref, prompts, K=8, eps_low=0.2, eps_high=0.28,
              beta=0.02, optimizer=None, pad_id=0, max_len=4096):
    """
    prompts : list[str]，长度 B
    K       : 每 prompt 采样条数（组大小 G）
    返回    : (loss 标量, 指标 dict)
    """
    B = len(prompts)

    with torch.no_grad():
        # seqs: [B*K, L]，约定同 prompt 的 K 条连续排布，第 i 组占 [i*K, (i+1)*K)
        seqs, logp_old = generate(policy, prompts, n=K, max_len=max_len)
        # logp_old: [B*K, L]

        # === 关键修复：题与答必须严格对齐 ===
        # 错误写法 zip(prompts, seqs)：prompts 长 B、seqs 长 B*K，zip 静默截断到 B，
        # 得到的奖励与生成序列完全错配，后续 view(B, K) 还会把 B 个奖励当成 B/K 组。
        prompts_rep = [p for p in prompts for _ in range(K)]        # 长度 B*K
        r = torch.tensor([verifier(t, s)[0] for t, s in zip(prompts_rep, seqs)],
                         dtype=torch.float32)                       # [B*K]

        R = r.view(B, K)                                            # [B, K]
        mean = R.mean(dim=-1, keepdim=True)                         # [B, 1]
        std = R.std(dim=-1, keepdim=True)                           # [B, 1]

        # Dr.GRPO 口径：只减均值，不除 std（除以 std 引入难度偏置）
        adv = (R - mean).reshape(B * K)                             # [B*K]
        # 原始 GRPO 口径（保留作对照，不推荐）：
        # adv = ((R - mean) / (std + 1e-6)).reshape(B * K)

        zero_adv_group = (std.squeeze(-1) < 1e-6).float().mean()    # 零优势组占比，监控用

    # ---- 重新前向，计算可微 logprob ----
    logp = sequence_logprob(policy, seqs)                           # [B*K, L]
    mask = (seqs != pad_id).float()                                 # [B*K, L]
    with torch.no_grad():
        logp_ref = sequence_logprob(ref, seqs)                      # [B*K, L]

    log_ratio = logp - logp_old                                     # [B*K, L]
    ratio = log_ratio.exp()                                         # [B*K, L]
    A = adv.unsqueeze(-1)                                           # [B*K, 1]，序列级优势广播

    pg_unclipped = -A * ratio
    pg_clipped = -A * ratio.clamp(1.0 - eps_low, 1.0 + eps_high)    # clip-higher
    pg = torch.max(pg_unclipped, pg_clipped)                        # [B*K, L]

    kl = approx_kl(logp, logp_ref, mask)                            # [B*K, L]，k3，非负

    token_loss = pg + beta * kl                                     # [B*K, L]
    n_tok = mask.sum().clamp(min=1.0)                               # 全局活跃 token 数
    loss = (token_loss * mask).sum() / n_tok                        # DAPO token-level 聚合

    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    metrics = {
        "loss": loss.detach().item(),
        "reward_mean": R.mean().item(),
        "reward_std_mean": std.mean().item(),
        "zero_adv_group_frac": zero_adv_group.item(),
        "kl_mean": ((kl * mask).sum() / n_tok).item(),
        "clip_frac": (((ratio < 1 - eps_low) | (ratio > 1 + eps_high))
                      .float() * mask).sum().div(n_tok).item(),
    }
    return loss.detach(), metrics
```

**题–答对齐的三种等价写法**：

```python
# 写法一：Python 列表展开（上方使用）
prompts_rep = [p for p in prompts for _ in range(K)]

# 写法二：prompt 是 [B, P] 的 token 张量时
prompt_ids = prompt_ids.repeat_interleave(K, dim=0)                 # [B*K, P]

# 写法三：显式组索引（当 generate 不保证同组连续时必须用它）
group_idx = torch.arange(B).repeat_interleave(K)                    # [B*K]
tasks = [prompts[i] for i in group_idx.tolist()]
```

**零优势组的正确认知**：组内 $K$ 条奖励完全相同时 $A_i\equiv 0$，这一组**不产生梯度但已经消耗了 $K$ 条 rollout 的生成算力**。这是任何 per-prompt 基线（GRPO、RLOO、REINFORCE++ 的 per-prompt 变体）的共性，不是 GRPO 独有问题；「等价于按难度自适应筛选有效样本，比全局基线更稳」是定性偏差。工业做法是 DAPO 的动态采样：丢弃全对 / 全错组并继续采样补满批次——这被 DAPO 明确列为**待修复的效率缺陷**，代价是每批生成量变成动态的，必须设置最大采样预算并记录接受率与各难度层覆盖率。

### 4.4 冷启动、长度控制与测试时计算

**冷启动是稳定性 / 可读性选择，不是必要前置**。R1-Zero 已证明：不做 SFT、直接在基座上跑 GRPO + 规则奖励，长 CoT 行为（自我验证、反思、回溯）同样会涌现。R1 加冷启动是为了修可读性与语言混杂。

「判题器全给 0 → 没有梯度」的准确表述是：**当且仅当组内 $K$ 条奖励完全相同（$\mathrm{std}=0$）时，优势恒为 0、梯度恒为 0**，这与是否做过冷启动无关。本篇的判题器自带格式奖励，只要格式分在组内有差异，优势就非零——即使正确率全为 0，格式奖励仍提供非零梯度。因此冷启动的收益是「把探索起点抬高、缩短早期无效 rollout」，而不是「提供梯度的必要条件」。

奖励构造与长度控制：

```python
# 相对权重口径：正确性是主项，格式与重复惩罚是次要 shaping 项
# 经验起点：格式权重取正确性量级的 1/5~1/10，需在验证集上扫描标定
reward = w_correct * verifier(task, comp)[0] \
       + w_format  * format_ok(comp) \
       - w_repeat  * repetition_penalty(comp)
```

**绝对不要让格式权重超过正确性权重**：模型会学会写漂亮结构但答案错，甚至用格式灌水拿分，这是典型的奖励黑客（见第 08 篇）。工程上只做相对表述（`w_format << w_correct`），不写「正确性权重 ≥ 1.0」这类伪阈值——权重的绝对量纲取决于判题器的分数范围。

| 手段 | 改的是 | 成本 | 适用 |
| --- | --- | --- | --- |
| RLVR 训练 | 权重 | 一次性训练算力 | 长期提升推理能力 |
| 蒸馏到小模型 | 权重 | 一次性训练算力 | 线上延迟敏感 |
| 自洽性投票（$K=8$） | 推理时采样 | 每次请求 $8\times$ token | 高价值、可离线的任务 |
| budget forcing | 推理时解码策略 | 每次请求可变 | 需要可控的思考长度 |
| 长度预算 | 推理时上限 | 直接省 token | 所有场景 |

**关键取舍**：训练时把推理能力学进权重，线上就能用 $K=1$；若只在推理时砸算力，成本随请求量线性增长。默认策略是「RLVR 训练 + 线上 $K=1$ + 低置信度请求才开投票」。

### 4.5 TRL 现行 GRPO 配置对照

TRL 当前版本（v1.19.0）提供 `GRPOTrainer` / `GRPOConfig`，现行默认与可选值语义如下：

| 配置项 | TRL 现行默认 | 可选值与语义 | 本项目取值（`code/train_grpo.py`） |
| --- | --- | --- | --- |
| `loss_type` | `"dapo"` | `grpo`：按序列长度归一化，**有长度偏置，不推荐**；`dapo`：按全局累积 batch 的活跃 token 数归一化；`dr_grpo`：按全局常数（= `max_completion_length`）归一化；另有 `bnpo` / `cispo` / `sapo` / `luspo` / `vespo` | `dapo` 或 `dr_grpo` |
| `scale_rewards` | `"group"` | `group`：组内除以 std；`batch`：PPO Lite 全批次缩放；`False` / `"none"`：不缩放 | **`none`**（对齐 Dr.GRPO） |
| `beta` | `0.0` | `0.0` 时不加载参考模型、省显存；DeepSeek-R1 用 `0.001` | `0.01~0.04`（基准口径） |
| `num_generations` | `8` | 有效 batch 必须能被它整除 | `8~16` |
| `max_completion_length` | `512` | 长度预算 | 按任务 P95 定 |
| `num_iterations` | `1` | `>1` 即离线策略复用 | `1` |
| `importance_sampling_level` | `"token"` | `"sequence"`（GSPO，序列级更稳） | `"token"` |
| `mask_truncated_completions` | — | DAPO 建议开启，避免被截断的 completion 被误罚 | 开启 |
| `temperature` / `top_p` | `1.0` / `1.0` | 采样温度与核采样 | `1.0` / `1.0` |

**关于 `scale_rewards` 默认值**：TRL 现行默认是 `"group"`（组内除以 std），但 TRL 官方文档同时明确写出「Dr. GRPO 建议不做缩放，除以 std 会引入题目难度偏置」。因此默认继承不等于推荐：需要对齐 Dr.GRPO 口径时显式传 `scale_rewards="none"`。本项目脚本的 argparse 默认即 `none`。

**reward 函数签名**（TRL 现行要求，必须用 `**kwargs` 兜底）：接收 `prompts`、`completions`、`completion_ids`、`trainer_state`、`log_extra`、`log_metric`，以及数据集除 `prompt` 外的所有列（如 `answer`），**返回 `list[float]`**；多个 reward 函数按 `reward_weights` 加权求和（`None` = 等权 1.0）。

```python
from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer

def accuracy_reward(completions, answer, **kwargs):
    """completions: list[list[dict]]；answer: 数据集 answer 列。返回 list[float]。"""
    return [float(normalize(parse_final_answer(c[0]["content"])) == normalize(a))
            for c, a in zip(completions, answer)]

trainer = GRPOTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    reward_funcs=accuracy_reward,
    args=GRPOConfig(output_dir="out-grpo", loss_type="dapo",
                    scale_rewards="none", num_generations=8,
                    max_completion_length=2048, mask_truncated_completions=True),
    train_dataset=load_dataset("trl-lib/DeepMath-103K", split="train"),
)
trainer.train()
```

TRL 官方 paper_index 中的 DeepSeek-R1 复现配置为 `loss_type="grpo"`、`beta=0.001`、`epsilon=10.0`、`num_generations=16`、`max_completion_length=32768`、`steps_per_generation=16`。注意其中 `epsilon=10.0` 相当于近似关闭裁剪，与常规 $\varepsilon\in[0.1,0.28]$ 差异很大，属于「复现原论文设定」而非通用推荐，且它保留了带长度偏置的 `grpo` 聚合方式——不要直接当生产默认。

---

## 5. 业务实战：工单 SQL 查询生成

**【教学模拟案例】以下数字为示例口径，用于演示方法，非真实实测。**

| 环节 | 做法 |
| --- | --- |
| 任务定义 | 自然语言问题 → SQL → 在只读库执行 → 与标准结果集比对 |
| 判题器 | 执行结果集比对（不是 SQL 字符串比对）；超时 / 语法错误记 0 并打标签；只读账号 + 语句白名单 + 返回行数上限；检测到写操作或注入特征记 0 且进对抗集 |
| 冷启动 | 可选：约 2000 条「问题—推理—SQL—结果」四段式 CoT，SFT 1 epoch。若基座已能稳定输出结构，可跳过（见 4.4） |
| RLVR | $G=8$（显存紧张时 4），`max_completion_length=2048`，格式权重约为正确性量级的 1/5，$\beta=0.02$（k3 逐 token 进 loss），`loss_type="dapo"`、`scale_rewards="none"`、开启 `mask_truncated_completions`，最多 300 step |
| 评测 | 分层：单表 / 多表 Join / 聚合 / 时间条件 / 权限边界，各 100 题；另测判题器绕过率（对抗集） |
| 门禁 | G1 格式合规率 ≥98%；G3 $KL(\pi_\theta\Vert\pi_{\text{ref}})\le0.05$；G4 长度 P95 ≤ 基线+10%、distinct-n ≥ 基线 70%；G5 坏例回归集 100% 不复发；G7 通用能力护栏下降 ≤1pp（附 CI）；业务指标为整体正确率相对基线有可复现提升（阈值随数据集标定，教学项目示例口径为 +5pp） |

**bad case（示例口径）**：正确率相对基线涨了约 6pp，但模型开始输出「先查全部数据、再在回答里筛选」的 SQL，把大表全表扫描。判题器只看结果集，判它正确。处置：判题器增加**执行计划与扫描行数**检查（超过阈值记 0），并在对抗集补 20 条大表题，同时把这批样本加入 G5 坏例回归集（永久不进训练集）。

**结论：判题器定义得不完整，等于给奖励黑客留了后门**——这与第 08 篇「RM 有洞」是同一类问题，只是换了位置。也正因如此，R1 系列在可验证任务上坚持用规则奖励而不用神经网络 RM：判题器的漏洞是可以被穷举、被单测覆盖的，RM 的漏洞不能。

---

## 6. 常见坑与排障

| # | 现象 | 根因 | 处置 |
| --- | --- | --- | --- |
| 1 | 训练 loss 正常但正确率不涨，或奖励曲线与实际表现脱节 | `zip(prompts, seqs)` 静默截断，题–答错配，组内优势全错 | 用 `repeat_interleave(K)` 或显式组索引对齐；加断言 `len(seqs) == B * K` |
| 2 | 零优势组占比很高，算力浪费 | 组内全对或全错，$\mathrm{std}=0$ | DAPO 动态采样（丢弃并补采）+ 难度分层采题；设最大采样预算并记录接受率 |
| 3 | 训练后期熵骤降、同 prompt 采出的 $G$ 条几乎一致 | 裁剪上界卡死正优势动作的概率增长空间 | clip-higher（$\varepsilon_{\text{high}}>\varepsilon_{\text{low}}$）、检查温度、避免过高的 KL 系数 |
| 4 | 错误回答越写越长 | 损失按 $1/\lvert o_i\rvert$ 归一化，长回答惩罚被稀释 | 换 `loss_type="dapo"` 或 `"dr_grpo"`；不要用 `grpo` |
| 5 | 简单题 / 极端难度题权重异常 | `scale_rewards="group"` 除以 std 放大极端难度题的噪声梯度 | 改 `scale_rewards="none"`（Dr.GRPO 口径） |
| 6 | 长推理被截断后直接判错，奖励噪声大 | 未完成推理被计为错误 | 开启 `mask_truncated_completions`；或对超长做软惩罚 |
| 7 | 思维链越写越长、出现复读 | 无长度预算、重复无惩罚、格式权重过高 | 设 `max_completion_length`、加重复惩罚、降格式权重 |
| 8 | 正确率虚高 | 判题器可被绕过（抄题面、字符串比对、结果集去重） | 单测 / 执行结果比对、加对抗集、约定结果集比较语义（列序 / 行序 / 重复行 / NULL / 数值容差） |
| 9 | 模型只背答案不推理 | 冷启动数据质量差、格式奖励压过正确性 | 重做 CoT 数据；保持 `w_format << w_correct` |
| 10 | 训练时 OOM | 长序列 × $G$ 条同时前向 | 减小 $G$、分段生成、梯度检查点、LoRA（参考模型可省） |
| 11 | 判题器成为吞吐瓶颈 | 同步执行无超时、无并发 | 单次判定超时上限、判题进程池并发、统计判题耗时 P95 |
| 12 | 线上延迟爆炸 | 直接部署长 CoT + 投票 | 蒸馏到小模型、线上 $K=1$、仅低置信请求开投票 |
| 13 | 简单题退化 | 全对样本无梯度，有效样本偏向难题 | 难度分层采样，保留一定比例简单题；监控各难度层覆盖率 |

---

## 7. 实战任务与验收

| 级别 | 任务 | 验收标准 |
| --- | --- | --- |
| 必做 | 实现判题器 reward 函数，能防抄题面并对三类任务（数学 / 代码 / SQL）给分 | 单测覆盖三类任务 + 至少 2 种作弊手法被拒绝；SQL 结果集比较语义（列序 / 行序 / 重复行 / NULL / 数值容差）写进单测 |
| 必做 | 跑通 GRPO 训练（`code/train_grpo.py`，先 `--dry_run` 冒烟再跑 100 step） | 输出正确率、长度、KL、零优势组占比、clip_frac 五条曲线；有非零梯度记录；长度不超预算 |
| 进阶 | 对比 $G\in\{4,8,16\}$ 的正确率与 token 成本 | 提交对比表与线上 $K$ 的选型结论 |
| 进阶 | 对比 `loss_type` ∈ {`dapo`, `dr_grpo`, `grpo`} 与 `scale_rewards` ∈ {`none`, `group`} | 给出长度曲线与正确率差异，说明观察到的偏置方向是否与 4.2 的理论一致 |
| 挑战 | 找出并修复一个判题器漏洞 | 提交最小复现、修复前后正确率与对抗集结果，并把样本加入坏例回归集 |

**交付物**：`code/train_grpo.py`（含判题器 reward 函数与全部开关）、判题器单测、推理能力评测报告（含难度分层结果与门禁对照）。

---

## 8. 小结与自检题

**小结**

1. RLVR 用写出来的判题器替代学出来的 RM，去掉偏好噪声、便于单测与穷举漏洞，但只覆盖可判定任务。
2. GRPO 用组内基线省掉 value model；**减均值去难度偏移，除以 std 反而引入难度偏置**（Dr.GRPO），按 $1/\lvert o_i\rvert$ 归一化引入长度偏置。
3. DAPO 的四项修正：clip-higher、动态采样、token-level 聚合、超长 mask；动态采样针对的是零优势组浪费算力这一效率缺陷。
4. 冷启动 SFT 是稳定性 / 可读性选择，不是必要前置：R1-Zero 证明纯 RL 也能涌现长 CoT，本篇的格式奖励本身也提供非零梯度。
5. R1 的四阶段配方：冷启动 SFT → 推理 RL → 拒绝采样 SFT → 全场景 RL；蒸馏小模型在多个推理基准上优于同尺寸直接 RL。
6. 题–答对齐必须显式做（`repeat_interleave(K)` 或组索引），`zip` 静默截断会让整个优势估计失效。
7. 判题器的完整性就是奖励的完整性，必须配对抗集持续检验；SQL 判题要写死结果集比较语义、沙箱隔离与超时资源限制。

**自检题**

1. RLVR 与 RLHF 的奖励来源差别，带来哪些工程上的不同？
   > 要点：无需训 RM、无偏好噪声、可离线批量判定、漏洞可单测覆盖；但任务覆盖受限、判题器要防绕过、需要执行沙箱与超时资源限制、判题可能成为吞吐瓶颈。
2. `zip(prompts, seqs)` 在 GRPO 里为什么是致命错误？正确写法有几种？
   > 要点：`prompts` 长 $B$、`seqs` 长 $B\times K$，`zip` 静默截断到 $B$，题与答错配，`.view(B,K)` 还会把 $B$ 个奖励当成 $B/K$ 组。正确写法：列表展开、`repeat_interleave(K)`、或显式组索引；并加 `len(seqs) == B*K` 断言。
3. 为什么说「除以 std 天然去难度偏置」是错的？
   > 要点：减均值去掉的是难度偏移（per-prompt 基线的共性）；除以 std 在全对 / 全错附近把微小奖励差放大，过度加权极端难度题。Dr.GRPO 因此建议 `scale_rewards="none"`。
4. 零优势组意味着什么？为什么说它不是 GRPO 的独有优势？
   > 要点：组内 $K$ 条奖励全同，优势恒 0，不产生梯度但已消耗 $K$ 条 rollout；这是任何 per-prompt 基线的共性。DAPO 用动态采样丢弃并补采，代价是生成量动态、需设采样预算。
5. 冷启动 SFT 是 RLVR 的必要前置吗？
   > 要点：不是。R1-Zero 直接在基座上 GRPO + 规则奖励即涌现长 CoT；冷启动是为了可读性与缩短早期无效探索。梯度为零只在组内奖励完全相同时发生，与是否冷启动无关。
6. 为什么 SQL 判题不能只写 `execute(a) == execute(b)`？
   > 要点：需明确列序（不敏感）、行序（默认不敏感）、重复行（多重集比较，不去重）、数值容差、NULL 语义；并做只读沙箱、语句白名单、返回行数上限、超时与状态重置，超时记 0 且不中断训练。
7. 格式奖励权重设得比正确性更高会怎样？
   > 要点：模型学会写漂亮结构但答案错，甚至用格式灌水拿分，属于奖励黑客。权重只做相对表述（`w_format << w_correct`），无绝对伪阈值。
8. 线上延迟预算固定时，怎么拿到推理能力提升？
   > 要点：训练时 RLVR 学进权重 + 蒸馏到小模型，线上 $K=1$；仅对低置信请求开投票或 budget forcing。

---

## 参考资料

- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300) — GRPO 算法的出处，给出组内均值 / 标准差基线与原始目标函数。
- [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948) — R1-Zero 纯 RL 涌现长 CoT、R1 四阶段配方、规则奖励与蒸馏结论。
- [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476) — clip-higher、动态采样、token-level 聚合、超长处理四项修正。
- [Understanding R1-Zero-Like Training: A Critical Perspective（Dr. GRPO）](https://arxiv.org/abs/2503.20783) — 指出 std 归一化的难度偏置与长度归一化的长度偏置，给出无偏修正。
- [s1: Simple test-time scaling](https://arxiv.org/abs/2501.19393) — 1,000 条 s1K 数据 + budget forcing 的最简测试时计算方案。
- [TRL GRPO Trainer 官方文档](https://huggingface.co/docs/trl/grpo_trainer) — `loss_type` / `scale_rewards` / `beta` / `num_generations` 等现行默认与可选值语义。
- [Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760) — 奖励过优化的 scaling law，用于对照「规则奖励 vs 学习奖励」的失效模式。
