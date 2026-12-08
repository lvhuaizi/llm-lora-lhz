# On-Policy 蒸馏与合成数据：把对齐能力压到能上线的尺寸

> 本篇解决落地最后一公里：7B 对齐模型效果达标但延迟与成本下不来，如何把能力迁到小尺寸；以及线上数据如何回流成下一轮训练燃料，又不把模型喂崩。前置是 05 篇的拒绝采样与 Best-of-N、09 篇的推理蒸馏；本篇产出的学生模型与合成数据池，会进入 11 篇的评测体系与 17 篇的部署方案。

---

## 1. 学习目标与项目产出

| 目标 | 可验证动作 |
| --- | --- |
| 分得清蒸馏方式 | 能对比离线蒸馏、on-policy 蒸馏、序列级蒸馏的数据来源与暴露偏差 |
| 搭得起回路 | 能实现「学生采样 → 教师给全词表分布 → 学生更新」的 on-policy 闭环 |
| 控得住合成数据质量 | 能给出质量门控、去重、污染检测、真实数据配比四条规则 |
| 建得起飞轮 | 能设计线上回流抽样比例、分层与防偏科机制 |
| 守得住合规 | 能按教师模型的许可条款判断「能不能用它的输出做训练信号」 |

**项目产出**：on-policy 蒸馏脚本、合成数据质量门控脚本、1.5B 学生模型评测报告。数据交付链：05 篇的 `code/best_of_n.py` 产出 RFT jsonl，本篇的合成池直接消费；框架侧可用 TRL 的 `DistillationTrainer`。

---

## 2. 核心概念与术语表

| 术语 | 定义 | 风险 / 注意 |
| --- | --- | --- |
| 教师模型 | 能力强的已对齐模型（7B+） | 教师偏见会被完整继承；许可条款可能禁止用其输出训练 |
| 离线蒸馏 | 用教师生成的固定数据集训学生 | 学生没见过的状态无覆盖（暴露偏差） |
| On-Policy 蒸馏 | **学生自己采样**，教师在这些状态上给信号 | 覆盖学生真实分布，成本更高 |
| 序列级蒸馏 | 教师对整条回答给分 / 排序 | 信号稀疏但贴近业务指标 |
| Token 级蒸馏 | 教师给全词表 logits 分布，学生最小化 KL | 信号稠密，需同词表或词表映射 |
| 蒸馏温度 | 软化 logits 的温度 $T$（Hinton soft target） | $T>1$ 暴露类间相似性；需乘 $T^2$ 补偿梯度尺度 |
| 合成数据 | 由模型生成、经筛选后用于训练的数据 | 同质化、事实错误、模型自噬 |
| 数据飞轮 | 线上日志 → 标注 / 筛选 → 训练 → 上线 | 分布偏科、退化循环 |
| 污染检测 | 检查合成数据是否含评测题 / 隐私 | 泄漏会导致分数虚高 |
| 许可合规 | 教师模型的使用条款与许可证对「输出用于训练」的限制 | 企业落地的真实阻断点 |

**一句话抓住**：**离线蒸馏是「老师写好的讲义」，on-policy 蒸馏是「学生做题、老师当场批改」**；后者贵，但覆盖的是学生真会犯的错。

---

## 3. 蒸馏回路与数据飞轮

```mermaid
flowchart LR
    S["学生模型 π_s"] --> G["学生自己采样<br/>on-policy rollout"]
    G --> T["教师 π_t 或奖励模型<br/>给全词表分布 / 给排序"]
    T --> L["蒸馏损失<br/>token KL 或 对比更新"]
    L --> S
    R["真实日志样本<br/>合成 10%~30%，真实 70%~90%"] --> L
```

```mermaid
flowchart TD
    O["线上日志<br/>追问 / 转人工 / 点赞 / 点踩"] --> F["分层随机抽样<br/>按意图 × 难度 × 结果"]
    F --> Q{"质量门控<br/>污染 / 隐私 / 去重 / 质量 / 模板率"}
    Q -->|通过| D["合成池 + 真实池"]
    Q -->|不通过| X["丢弃并记录原因标签"]
    D --> M["按配比混合训练"]
    M --> G{"gate: 业务指标不劣化<br/>通用护栏不降<br/>多样性不塌"}
    G -->|通过| U["上线新版本"]
    G -->|不通过| D
    U --> O
```

**飞轮里最关键的是抽样，不是训练**：只回流点踩样本，模型会对高频投诉场景过度保守；只回流成功样本，模型会越来越同质。教学项目按意图 × 难度 × 结果分层随机抽样，每周 500~1000 条，并保留 10%~30% 的合成数据配比（其余为真实数据）。

---

## 4. 推导与伪代码

### 4.1 Token 级蒸馏损失：方向性与温度

$$\mathcal{L}_{\text{KD}}(T)=\frac{T^2}{|M|}\sum_{t\in M}\text{KL}\Big(\text{softmax}\big(z_t^{\text{teacher}}/T\big)\ \Big\Vert\ \text{softmax}\big(z_t^{\text{student}}/T\big)\Big)$$

$M$ 是有效 token 掩码。**方向性必须先说清楚，因为两个参数的位置决定性质**：

- 「教师在前」$\text{KL}(\pi_t\Vert\pi_s)$：mass-covering / mean-seeking，学生倾向把概率摊到教师的多个模式上；
- 「学生在第一个参数」$\text{KL}(\pi_s\Vert\pi_t)$：mode-seeking / zero-forcing，学生锁定教师的主模式。

**命名口径**：本套 02 篇按「策略在前」把 $\text{KL}(\pi_\theta\Vert\pi_{\text{ref}})$ 记作前向 KL（即 mode-seeking / zero-forcing）；而蒸馏文献（GKD、MiniLLM）把 $\text{KL}(\pi_s\Vert\pi_t)$ 称作 reverse KL。两种叫法指向同一个对象，**关键看谁在第一个参数**，本篇按 02 篇口径统一。

**取舍**：mass-covering 会让学生的输出「平均化」，容易含糊、重复、把概率摊平；mode-seeking 输出更确定、更贴近教师的典型回答，但可能丢掉长尾多样性。on-policy 蒸馏（GKD，arXiv:2306.13649；MiniLLM，arXiv:2306.08543）多用 mode-seeking：因为状态分布已经由学生自己的采样限定，不需要再覆盖教师的所有模式。工程上先用教师在前的写法起步，若观察到输出发散、重复度上升，再切换到 mode-seeking。

**温度**（Hinton soft target，arXiv:1503.02531）：$T>1$ 软化分布，暴露类间相似性（dark knowledge）；乘 $T^2$ 是为了补偿温度带来的梯度尺度变化。教学项目默认 $T=2.0$，换模型族需重新标定。

### 4.2 排序蒸馏：教师打分是常数，梯度必须来自学生

错误写法：$\mathcal{L}_{rank}=-\log\sigma\big(r_t(y_c)-r_t(y_r)\big)$。$r_t$ 是**教师**的打分，对学生参数 $\theta$ 是常数，$\nabla_\theta\mathcal{L}\equiv 0$——这个式子作为蒸馏损失不成立。

正确做法是**教师负责选对，学生负责对比更新**：

$$\mathcal{L}_{\text{rank}}=-\log\sigma\Big(\beta\Big[\log\frac{\pi_\theta(y_c\mid x)}{\pi_{\text{ref}}(y_c\mid x)}-\log\frac{\pi_\theta(y_r\mid x)}{\pi_{\text{ref}}(y_r\mid x)}\Big]\Big)$$

教师分数只用于两件事：构造 chosen / rejected，以及给出可选的 per-pair 权重 $w=\text{clip}\big(|r_t(y_c)-r_t(y_r)|/\tau,\ 0.1,\ 1.0\big)$（margin 越大权重越高）。**教师分数不进梯度路径**。$\beta$ 的语义见 07 篇（越大越保守），注意它与 PPO 的 KL 系数 $\beta$ 是不同超参，18 篇符号表有区分。

### 4.3 On-policy 蒸馏伪代码

两个必须记住的 API 事实：其一，`teacher.logprobs(seqs)` 返回的是**采样 token 的标量对数概率**，算 KL 需要教师的**全词表分布**，必须用 `teacher(seqs).logits`；其二，`attn_mask` 必须在代码里显式定义，不能留给调用方想象。

```python
import torch


def onpolicy_distill_step(student, teacher, prompts, K=4, T=2.0,
                          real_batch=None, sft_coef=0.1):
    """student / teacher：同词表的因果 LM（示意接口：返回 logits）。
    返回标量 loss；调用方负责 loss.backward(); optimizer.step()。
    """
    with torch.no_grad():
        seqs = student.generate(prompts, num_return_sequences=K, do_sample=True)  # [B*K, L]
        t_logits = teacher(seqs).logits.float()          # [B*K, L, V] 教师全词表分布

    attn_mask = (seqs != student.config.pad_token_id).long()   # [B*K, L] padding 掩码
    s_logits = student(seqs).logits.float()              # [B*K, L, V]

    t_logp = torch.log_softmax(t_logits / T, dim=-1)     # [B*K, L, V]
    s_logp = torch.log_softmax(s_logits / T, dim=-1)     # [B*K, L, V]

    # 逐 token KL(教师 ‖ 学生)；要切到 mode-seeking，就把 t_logp / s_logp 位置互换
    kl_tok = (t_logp.exp() * (t_logp - s_logp)).sum(dim=-1)      # [B*K, L]
    kl = (kl_tok * attn_mask).sum() / attn_mask.sum().clamp(min=1)

    loss = kl * (T * T)                                   # T^2 补偿温度带来的梯度尺度变化
    if real_batch is not None:
        loss = loss + sft_coef * sft_loss(student, real_batch)   # 真实数据锚，防分布漂移
    return loss
```

**同词表限制**：token 级 KL 要求师生词表一致（同族模型）。跨族模型只能用序列级排序或文本蒸馏（教师生成回答、学生模仿），不要硬算 logits KL。

**框架落点**：TRL 现役 `DistillationTrainer`（on-policy 蒸馏；v1.19 支持 teacher 字典 + `teacher_id` 列，并支持 `environment_factory`），配置类为 `DistillationConfig`（含 `teacher_model_name_or_path`、`teacher_model_init_kwargs`、`teacher_model_revision`）。GKD 等仍在 `trl.experimental`，API 不稳定，教学上以手写循环理解原理。注意 TRL 已移除 `PPOTrainer` / `PPOConfig`（见 `_API核实.md` 第 0 节），蒸馏脚本里不要引用。

### 4.4 合成数据方法论

本篇的重点是门控，但**合成方法决定数据分布**，只讲门控会让人以为「筛得严就能得到好数据」。四条主流路线：

| 方法 | 核心机制 | 适用 | 注意 |
| --- | --- | --- | --- |
| Self-Instruct（arXiv:2212.10560） | 少量种子指令 → 模型生成新指令与输入输出 → 过滤（近重复、长度、分类任务标签一致性） | 冷启动扩充指令多样性 | 指令分布仍受种子影响 |
| Evol-Instruct / WizardLM（arXiv:2304.12244） | 对已有指令做「深度」（加约束、具体化、增加推理步数）与「广度」（换领域、换场景）进化 | 提升指令复杂度 | 进化后必须重新过质量门控 |
| Magpie（arXiv:2406.08464） | 只给对齐模型的 chat template 前缀（如 `<\|im_start\|>user`），让模型自回归吐出 prompt，再配对生成回答 | 零种子、高覆盖 | 需要可访问的对齐模型与模板；先看许可条款 |
| 拒绝采样合成 | 采样 $K$ 条 → 验证器 / RM 筛选 → 保留最优（Best-of-N）→ 作为 RFT 数据 | 质量优先、可验证任务 | 成本随 $K$ 增长，KL 代价见 05 篇 |

**数据交付链**：05 篇的 `code/best_of_n.py` 产出 RFT jsonl（prompt / chosen / rejected），本篇的合成池直接消费；飞轮回流样本与合成样本按 4.5 的门控统一过滤后混合训练。

### 4.5 合成数据质量门控

```python
from common import sha256_text   # code/common.py；内置 hash() 受 PYTHONHASHSEED 影响，跨进程不稳定


def synth_gate(sample, eval_hashes, seen_minhash):
    """返回 (是否放行, 原因标签)。原因标签进日志，用于门控审计。"""
    if sha256_text(normalize(sample.prompt)) in eval_hashes:
        return False, 'contamination'
    if pii_hit(sample):
        return False, 'pii'
    if minhash_sim(sample, seen_minhash) > 0.85:      # 相似度 > 0.85 丢弃
        return False, 'near_dup'
    if not verifier_or_rm_pass(sample):
        return False, 'low_quality'
    if template_ratio(sample) > 0.3:
        return False, 'boilerplate'
    return True, 'ok'
```

| 门控项 | 阈值（教学项目默认值） | 防的是什么 |
| --- | --- | --- |
| 污染检测（与评测集哈希交集） | 0 | 离线分数虚高 |
| 近似去重（MinHash 相似度） | > 0.85 丢弃 | 同质化、模板记忆 |
| 质量判定（verifier / RM / 规则） | 达到分位数 | 事实错误、违规 |
| 模板率 | ≤ 30% | 套话灌水 |
| 真实数据配比 | 真实 70%~90%（合成 10%~30%） | 模型自噬、分布漂移 |

**去重方向别搞反**：门控是「相似度 > 0.85 丢弃」。**收紧去重 = 降低相似度阈值**（例如 0.85 → 0.75），会丢弃更多近重复；提高阈值等于容忍更多近重复，只会加剧同质化。

> **一个够用的类比**：合成数据像自产自销的教材。全是自己写的例题，学生只会解自己出的题；每学期必须掺一定比例的真实考卷（线上真实分布），还要把和期末试卷重复的题全部剔除。

### 4.6 许可合规：企业落地的真实阻断点

用谁做教师，决定了合成数据能不能合法进训练集。以下为 2026-12 核实的一手条款要点：

| 教师来源 | 条款要点 | 能否用于蒸馏 / 合成训练数据 |
| --- | --- | --- |
| OpenAI（API / ChatGPT） | [《使用政策》](https://openai.com/policies/usage-policies/)（2026-11-20 生效）禁止用模型或其输出生成、准备、选择或提供训练材料与信号（训练数据、任务、rubrics、RL 环境、标签、分数、排名、偏好、奖励、修正，以及筛选 / 验证训练数据）用于旨在替代或竞争其模型与服务的系统；自行、为他人或通过第三方均受限，即使不亲自训练；产品使用或评测中产生的输出后续用于上述目的同样受限。研究、软件开发、模型评估与基准测试、产品开发在限制范围内仍可用；另有 ToS「不得用服务输出开发与 OpenAI 竞争的模型」 | **不可**作为训练信号来源；仅限研究 / 评测，且须确保输出不回流训练 |
| Anthropic（API） | [《商业服务条款》](https://www.anthropic.com/legal/commercial-terms)使用限制：不得访问服务以构建竞争性产品或服务，包括训练竞争性 AI 模型或转售服务（除非经明确批准） | **不可**作为训练信号来源 |
| Llama 3.3（社区许可） | [Llama 3.3 Community License](https://github.com/meta-llama/llama-models/blob/main/models/llama3_3/LICENSE)：允许用其材料或输出创建 / 训练 / 微调 / 改进 AI 模型；但分发时须显著标注「Built with Llama」，此类模型名称须以「Llama」开头；须遵守可接受使用政策；发布日月活 > 7 亿需向 Meta 单独申请授权 | **可**，但有署名、命名与可接受使用政策义务 |
| Qwen2.5 / Qwen3 系列 | [模型卡](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)标注 Apache-2.0 | **可**，无署名义务（仍建议保留数据血缘） |

**五条工程动作**：① 教师选型先过法务；② 每条合成数据记录教师来源、版本、许可与调用时间；③ 优先用同族 Apache-2.0 教师做 token 级蒸馏；④ 闭源 API 只用于评测 / 研究，不进训练信号；⑤ 保留调用日志以备审计。**条款会更新，以签约时版本与法务意见为准。**

### 4.7 尺寸与成本对照

【教学模拟案例】以下数字为示例口径，用于演示方法，非真实实测。

| 方案 | 相对延迟 | 相对单请求成本 | 能力 | 适用 |
| --- | --- | --- | --- | --- |
| 7B 全量上线 | 1× | 1× | 基线 | 低并发、高价值 |
| 7B → 1.5B 蒸馏 | 明显更低（须实测） | 明显更低（须实测） | 介于两者之间，**能力保留比例无通用结论，须按 11 篇分层评测实测** | 高并发主链路 |
| 小模型 + 大模型兜底 | 常规低、难例高 | 中间 | 分层 | 推荐：低置信再路由 |

**分层路由**是教学项目的默认上线形态：小模型处理常规请求，低置信 / 越权 / 复杂多轮才转大模型，兼顾成本与质量。

---

## 5. 业务实战：客服 7B → 1.5B

【教学模拟案例】以下数字为示例口径，用于演示方法，非真实实测。

| 环节 | 配置 | Gate |
| --- | --- | --- |
| 教师 | 17 篇对齐后的 7B（同族） | win rate 已达标（G6） |
| 学生 | 同族 1.5B（词表一致，可算 token KL） | — |
| On-policy 采样 | 2 万条 prompt × $K=4$，**采样温度统一 1.0** | 覆盖 8 类意图 |
| 损失 | token KL + 0.1 × 真实 SFT 损失 | — |
| 评测 | 业务 1000 条 + 坏例 200 条 + 通用护栏 500 条 | 坏例 100%（G5）；通用护栏下降 ≤1pp 且附 CI（G7） |
| 上线 | 小模型主链路 + 低置信路由大模型 | 业务指标不劣化（G8）；P95 延迟下降幅度以实测为准 |

**温度口径统一**：学生 on-policy 采样温度统一 1.0（教学项目默认值；温度偏低会收窄状态覆盖，是「学生只在标准问句上像老师」的直接根因）；教师离线生成温度 0.7~1.0 按多样性需求取；评测与打分一律温度 0（确定性）。全套文档与脚本只允许出现这三个口径。

**【教学模拟案例】** 蒸馏后小模型在标准问句上很稳，但一遇到情绪化投诉就输出固定套话。定位：采样温度原设为 0.9，低于统一口径 1.0；且 prompt 池里情绪化样本只占 5%，学生分布没覆盖这类状态，教师自然也没在这些状态上给过信号。处置：采样温度统一到 1.0、情绪化样本配额提到 20%、补真实投诉回流数据，重跑蒸馏。**结论：on-policy 蒸馏的上限由「学生采样分布」决定，不是由教师能力决定。**

**模型自噬信号**：连续两轮飞轮后，若 `distinct-ngram` 持续下降、通用能力验证集掉分、合成池模板率上升，说明进入自产自销循环。处置：暂停合成数据、提高真实数据配比到 50%、**降低**去重相似度阈值以收紧去重、重新引入外部标注的真实分布样本。

---

## 6. 常见坑与排障清单

| # | 现象 | 根因 | 处置 |
| --- | --- | --- | --- |
| 1 | 学生只在标准问句上像老师 | 离线蒸馏覆盖不到学生真实状态 | 改 on-policy 采样、扩 prompt 分布、采样温度回到统一口径 1.0 |
| 2 | 输出越来越同质 | 合成数据近似重复、模板率高 | MinHash 去重（> 0.85 丢弃）；同质化严重时**降低**相似度阈值收紧去重；掺真实数据 |
| 3 | 离线分数虚高 | 合成数据污染评测集 | 归一化后 sha256 哈希隔离，污染检测前置 |
| 4 | 跨模型族蒸馏报维度错 | 词表不一致仍算 logits KL | 改序列级排序 / 文本蒸馏 |
| 5 | 蒸馏后通用能力掉 | 全是领域合成数据 | 通用能力回放集 + 评测护栏 + 真实数据配比 |
| 6 | 飞轮几轮后变保守 | 只回流点踩样本 | 分层随机抽样，按结果也按意图 |
| 7 | 教师偏见被放大 | 教师本身有长度 / 风格偏置 | 先按 08 篇修教师，或用多教师投票 |
| 8 | 排序蒸馏损失不下降 | 把教师打分直接写进损失（对学生是常数，梯度为 0） | 教师只用于选对与加权，梯度来自学生策略项 |
| 9 | 法务否决整个合成数据方案 | 用闭源 API 输出做训练信号 | 换 Apache-2.0 / 社区许可教师，或把闭源 API 限定在评测用途 |
| 10 | 跨进程门控结果不一致 | 用内置 `hash()` 做污染检测 | 改 sha256（`code/common.py` 的 `sha256_text`） |

---

## 7. 实战任务与验收标准

| 级别 | 任务 | 验收标准 |
| --- | --- | --- |
| 必做 | 实现 `onpolicy_distill_step` 并跑通 100 step | 损失下降；`attn_mask` 与 logits 形状单测通过；教师在 `no_grad` 下 |
| 必做 | 实现 `synth_gate` 五项检测 | 各给出一条被拦截样例与原因标签；污染检测用 sha256 |
| 必做 | 写一份教师许可核查表 | 逐项写明教师来源、条款要点、能否作为训练信号、署名义务 |
| 进阶 | 7B → 1.5B 蒸馏并出能力对照报告 | 按 11 篇分层评测出报告：业务集、坏例集、通用护栏（含 CI）、延迟与成本实测 |
| 挑战 | 设计飞轮分层抽样方案并模拟两轮 | 给出 `distinct-ngram` 与通用护栏曲线，说明防自噬机制 |

**交付物**：on-policy 蒸馏脚本、合成数据门控脚本、蒸馏评测报告。RFT 数据来自 `code/best_of_n.py`；框架侧可对照 TRL `DistillationTrainer` 文档（`_API核实.md` 第 6 节）。

---

## 8. 小结与自检题

**小结**

1. On-policy 蒸馏由学生采样、教师在学生真实状态上给全词表信号，覆盖暴露偏差；token 级 KL 需同词表。
2. KL 方向看谁在第一个参数：教师在前是 mass-covering，学生在前是 mode-seeking；on-policy 蒸馏多用后者。
3. 教师打分对学生参数是常数，排序蒸馏必须落成「教师选对 → 学生做 DPO / 对比更新」。
4. 合成数据必须过污染、隐私、去重、质量、模板率五道门控，真实数据配比 70%~90%；**收紧去重 = 降低相似度阈值**。
5. 合成方法（Self-Instruct / Evol-Instruct / Magpie / 拒绝采样）决定分布，门控只能守住下限。
6. 飞轮的关键在分层随机抽样；`distinct-ngram` + 通用护栏是模型自噬的早期信号。
7. 教师许可条款是落地阻断点：闭源 API 输出不可作训练信号，Llama 可蒸馏但有署名义务，Qwen 为 Apache-2.0。

**自检题**

1. 离线蒸馏与 on-policy 蒸馏的数据来源差别，为什么后者更贵但更准？
   > 要点：前者用教师固定数据集，学生没见过的状态无覆盖；后者由学生采样、教师在其真实分布上批改，需在线前向教师但消除暴露偏差。
2. 跨词表模型想蒸馏，怎么做？
   > 要点：改用序列级打分 / 排序或文本蒸馏（教师生成回答、学生模仿），不能算 logits KL。
3. 合成数据为什么要与评测集做哈希隔离？
   > 要点：近似题目泄漏会让离线分数虚高，掩盖真实退化；先去重再隔离，且必须用稳定哈希（sha256）而非内置 `hash()`。
4. 飞轮两轮后输出越来越单一，怎么处置？
   > 要点：暂停合成、真实数据配比提到 50%、**降低**去重相似度阈值、重引入外部真实分布样本；采样温度回到统一口径 1.0。
5. 为什么推荐分层路由而不是全用小模型？
   > 要点：常规请求用小模型省成本，低置信 / 复杂请求路由大模型兜底，整体质量与成本同时可控。
6. 为什么不能把教师打分直接写进蒸馏损失？
   > 要点：教师分数对学生参数是常数，梯度恒为 0；教师只能用于选对与加权，梯度必须来自学生策略项。

---

## 9. 参考资料

- [Self-Instruct: Aligning Language Models with Self-Generated Instructions](https://arxiv.org/abs/2212.10560) — 种子指令自扩展与过滤，合成指令数据的奠基方法。
- [WizardLM: Empowering large pre-trained language models to follow complex instructions](https://arxiv.org/abs/2304.12244) — Evol-Instruct 指令进化（深度 / 广度）的原始提出。
- [Magpie: Alignment Data Synthesis from Scratch by Prompting Aligned LLMs with Nothing](https://arxiv.org/abs/2406.08464) — 零种子合成：用 chat template 前缀让对齐模型自吐 prompt。
- [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649) — GKD：on-policy 蒸馏与前向 / 反向 KL 混合的目标设计。
- [MiniLLM: On-Policy Distillation of Large Language Models](https://arxiv.org/abs/2306.08543) — 反向 KL（mode-seeking）用于 on-policy 蒸馏的代表作。
- [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) — soft target 与蒸馏温度 $T$、$T^2$ 梯度补偿的原始提出。
- [TRL DistillationTrainer 文档](https://huggingface.co/docs/trl/distillation_trainer) — on-policy 蒸馏的框架实现与 `DistillationConfig` 参数说明。
- [OpenAI Usage Policies](https://openai.com/policies/usage-policies/) — 闭源教师输出的训练用途限制；做教师选型与数据血缘前必读。
