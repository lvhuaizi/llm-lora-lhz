# 什么时候做 LoRA 微调：后训练里的「手术刀」选型

> 黑马程序员 AI 大模型课程 · 后训练与对齐模块 · 选型专题
> 在本次课程中，我们把 LoRA 从「默认动作」拉回「特定场景才上的手术刀」：先分清问题根因，再用一条决策链判断该不该训、训什么、怎么证明训了有用。学完要能独立回答「这个需求到底要不要微调」，而不是「先训一把试试」。

---

## 1. 学习目标与项目产出

| 目标 | 可验证动作 |
| --- | --- |
| 分得清根因 | 能把一个业务问题归到「知识 / 推理 / 流程 / 性能 / 任务模式」五类之一，并说出对应的第一解 |
| 排得出顺序 | 能默画「模型选型 → Prompt → RAG → Agent → SFT/LoRA」决策链，并说出每一步的放行条件 |
| 判得准需求 | 能对着 5 类真需求（蒸馏替代 / 规则内化 / Multi-LoRA / 多模态 / 算力受限对齐）各给一个落地场景 |
| 证得了收益 | 能给微调设一组量化 gate，用数据证明「训了确实有用」而非「看起来有用」 |

**项目产出**：`lora_decision.md`（一份微调选型决策书，含根因表、决策链、候选方案的 gate 表），作为第 17 讲项目「要不要上 LoRA」的评审依据。

---

## 2. 核心概念与术语表

| 术语 | 定义 | 在决策里的角色 |
| --- | --- | --- |
| LoRA / QLoRA | 低秩适配（Low-Rank Adaptation）及其 4-bit 量化版，只训少量 adapter 参数 | 行为模式的手术刀，不是知识存储器 |
| 行为模式 vs 知识 | LoRA 改「怎么答」，不改「知道什么」 | 判断标准的第一分水岭 |
| RAG | 检索增强生成，外挂知识 | 知识问题的第一解 |
| 结构化输出 | JSON Schema / Pydantic / 约束解码 | 简单格式问题的第一解 |
| Agent 工程化 | LangGraph / 状态管理 / 工具治理 | 流程问题的第一解 |
| 蒸馏 + 小模型替代 | 大模型跑通 → 沉淀数据 → 训小模型 | LoRA 最高 ROI 场景 |
| Multi-LoRA 路由 | 一套基座显存挂多个 Adapter，按请求实时切换 | 多租户场景 |
| 对齐税 | 对齐后某些通用能力下降的现象 | 用 SFT 回放与 KL 约束控制 |
| gate | 阶段量化放行条件 | 判断「训没训对」的标尺 |

**一句话抓住**：目标是让模型 **「知道更多」→ 用 RAG**；目标是让模型 **「做得更稳、更规范、更像我」→ 考虑 LoRA**。LoRA 改变的是行为模式，不是知识。

---

## 3. 决策地图与根因分流

```mermaid
flowchart TD
    A["业务需求"] --> B{"问题根因是哪种?"}
    B -->|知识缺失 / 数据常更新| C["RAG + 混合检索 + Reranker<br/>不微调"]
    B -->|简单格式 / JSON 输出| D["结构化输出 + 约束解码<br/>不微调"]
    B -->|Agent 流程不稳| E["工程化编排 + 状态管理<br/>不微调"]
    B -->|推理慢 / 显存不足| F["量化 + vLLM + 模型路由<br/>不微调"]
    B -->|任务模式不稳定<br/>分类/抽取/风格/规则内化| G{"前端手段调到位了吗?"}
    G -->|没有 Baseline / Bad Case| H["先做 Prompt + RAG 基线<br/>沉淀 Bad Case"]
    G -->|调到位仍不稳| I["LoRA SFT / LoRA + RL"]
    I --> J{"量化 gate 通过?"}
    J -->|否| H
    J -->|是| K["上线 + 数据回流"]
```

**根因分流表**（动 LoRA 前先问清楚是哪一类问题）：

| 问题根因 | 正确解法 | 是否建议 LoRA |
| --- | --- | --- |
| 知识缺失、业务数据不断更新 | RAG、混合检索、Reranker、数据库、API | 通常不需要 |
| 简单的固定格式 / JSON 输出 | Structured Output、Pydantic、约束解码 | 通常不需要 |
| Agent 执行流程不稳定 | LangGraph 等工程化编排、状态管理、工具治理 | 不需要 |
| 推理速度慢 / 显存不足 | 量化、vLLM、批处理、KV Cache、模型路由 | 通常不需要 |
| 特定行业术语、专业表达 | Prompt + 少样本，必要时领域数据微调 | 视效果决定 |
| 复杂工具调用、参数生成 | Function Calling、工具约束，必要时微调 | 视效果决定 |
| 私有化部署、模型能力适配 | 模型选型、量化、LoRA | 视需求决定 |
| 特定风格、语气、写作规范 | Prompt + 少样本，必要时 LoRA | 值得尝试 |
| 固定业务任务、专业分类、抽取 | SFT + LoRA | 值得尝试 |

**一句话**：知识问题优化 RAG，流程问题优化 Agent，简单格式问题用约束解码，性能问题做推理优化；只有「任务模式不稳定」（专业分类、抽取、风格、复杂规则内化）才真正轮到 LoRA。

---

## 4. 关键逻辑与伪代码

### 4.1 决策链

```python
def should_use_lora(problem, baselines):
    # ① 先定位根因，不是所有问题都靠微调解决
    if problem.root in ("knowledge", "data_drift"):      return "RAG"
    if problem.root == "format":                         return "structured_output"
    if problem.root == "agent_flow":                     return "agent_engineering"
    if problem.root == "latency_or_mem":                 return "inference_optimization"

    # ② 只有「任务模式不稳定」才进入微调评估
    assert problem.root == "task_pattern"

    # ③ 前端手段必须先做到位，并沉淀真实 Bad Case
    if not baselines.prompt_rag_engineered:
        return "do_baseline_first"       # 没有 Baseline 就不要开训

    # ④ 按五个真需求分流
    if baselines.need_small_model_substitute:   return "distill + LoRA SFT"
    if baselines.need_rule_internalization:     return "LoRA SFT（规则内化）"
    if baselines.need_multitenant:              return "Multi-LoRA 路由"
    if baselines.need_multimodal_domain:        return "垂类多模态 LoRA"
    if baselines.need_align_on_budget:          return "LoRA/QLoRA + DPO/GRPO"

    return "no_finetune"               # 前端手段够用，别开训
```

**两条纪律**：

1. 决策顺序不能跳——**模型选型 → Prompt/上下文工程 → RAG → Agent 工程化 → SFT/LoRA**。只有前面的手段无法稳定解决问题时，才轮到 LoRA。
2. 微调的综合成本（数据构造、算力、调参、评测、换基座重训、长期维护）远高于前两者；**没有 Baseline 和 Bad Case 分析，就不要开训**。

### 4.2 上线 gate（证明「训了有用」）

| 指标 | 计算方式 | 放行条件 |
| --- | --- | --- |
| 任务准确率 / F1 | 微调前后同一测试集对比 | 相对提升 ≥ 目标值 |
| 通用能力护栏 | 通用指令集微调前后对比 | 下降 ≤1pp |
| 输出稳定性 | 坏例回归集通过率 | 100% |
| 成本与延迟 | 与「大模型 + Prompt/RAG」基线对比 | 单请求成本/延迟不劣化 |

> 与第 11 讲同一纪律：**离线评测 + 线上 A/B**，用数据证明微调带来业务收益，而不是「看着更顺了」。

---

## 5. 业务实战：五个真需求从数据到上线

### 5.1 垂类任务的「大模型蒸馏 + 小模型替代」（最高 ROI）

| 环节 | 做法 | Gate |
| --- | --- | --- |
| 数据 | 顶级大模型跑通流程，沉淀高分轨迹 | 覆盖 ≥8 类意图，分层配额 |
| 训练 | 4B–14B 开源模型 LoRA SFT | 任务准确率拉齐/反超大模型 |
| 评测 | 与「大模型直连」同题对比 | 准确率 ≥ 基线，延迟 ≤ 百毫秒 |
| 上线 | 纯私有化部署，算力成本降一个数量级 | 金融/政务/工业可离线 |

典型场景：意图路由、工单分类、非标实体抽取、领域 Text-to-SQL。

### 5.2 把冗长规则和私有协议「内化」进权重

企业内部 DSL、上万字合规清单、自定义 Tool Calling 规范、内部 SOP 与黑话，每次请求塞 System Prompt 成本高、TTFT 慢、长上下文注意力衰减。用 LoRA 固化后 Prompt 极简、输出稳定。

| 环节 | 做法 | Gate |
| --- | --- | --- |
| 数据 | 规则文档 → 构造正反例 + 边界样本 | 规则覆盖无盲区 |
| 训练 | LoRA SFT，把规则写进回答行为 | 规则遵循抽检 ≥95% |
| 评测 | 规则遵循率 + 关键字段仍走 Pydantic/规则引擎兜底 | 漏检 =0 |

**注意：LoRA 不等于严格格式约束**，关键字段仍要用 Pydantic 校验、规则引擎和必要人工审核兜底。

### 5.3 多租户与多业务的 Multi-LoRA 动态挂载

借 vLLM / SGLang 动态 LoRA 路由，单套基座显存同时服务几十个客户或子任务的 Adapter，按请求实时切换。多 B 端客户差异化适配时，边际硬件成本极低。

### 5.4 特定垂类的多模态与版面解析适配

通用视觉大模型对工程图纸、老旧扫描件、医疗影像、非标票据有盲区。针对开源多模态模型做垂类 LoRA，在视觉特征对齐与结构化提取上往往立竿见影。

### 5.5 算力受限下的对齐与 RL 底座

单卡预算下，要定制企业拒答边界、消除特定幻觉，或在代码/数学/查询生成等可验证任务上跑 DPO/GRPO，基于 LoRA（或 QLoRA）做冷启动与参数更新，是唯一跑得动的低成本路径。可接第 05 讲的 RFT、第 07 讲的 DPO、第 09 讲的 RLVR/GRPO。

**生产常态是混合策略**：**RAG 负责知识，LoRA 负责任务模式与风格，工程约束负责格式与流程**，三者各司其职，不是二选一。

---

## 6. 常见坑与排障清单

| # | 现象 | 根因 | 处置 |
| --- | --- | --- | --- |
| 1 | 把知识硬塞进权重 | 把 LoRA 当知识存储器 | 知识用 RAG，重建索引分钟级；微调是天到周级且无来源追溯 |
| 2 | JSON 缺字段却去微调 | 基座指令遵循已够，属过度设计 | JSON Schema / Structured Output / Pydantic + 重试 |
| 3 | 用 LoRA 修 Agent 死循环 | 流程控制问题交给权重 | LangGraph 编排、状态管理、工具治理 |
| 4 | 指望少量 SFT 拉高通用推理 | 通用推理靠预训练 + RL 后训练 | 几百上千条问答只能背模板，泛化反降 |
| 5 | 「想试试能不能变好」就开训 | 没有 Baseline 与 Bad Case | 先把 Prompt/RAG 做到位，明确指标再训 |
| 6 | 换基座后 Adapter 失效 | 基座迭代快，LoRA 绑定基座 | 换基座 = 重训 + 重评测，把成本计入选型 |
| 7 | 微调后业务没收益却上线 | 没跑量化 gate | 用第 4.2 节 gate 表，A/B 证明收益再放量 |

---

## 7. 课堂任务与验收标准

| 级别 | 任务 | 验收标准 |
| --- | --- | --- |
| 必做 | 为一个业务需求写 `lora_decision.md` | 根因归类正确，决策链完整，含 gate 表 |
| 必做 | 用决策链把 6 个「没必要做」的场景逐一判定 | 每例能说出第一解与「为何不微调」 |
| 进阶 | 设计制造业设备故障诊断的 LoRA 闭环 | 数据→训练→评测→部署→Agent 接入，含量化指标 |
| 挑战 | 做一份「大模型直连 vs 蒸馏小模型」的成本对比 | 含准确率、延迟、单请求成本、私有化四维 |

**交付物**：`lora_decision.md`、对比评测表，纳入第 17 讲项目方案。

---

## 8. 小结与自检题

**小结**

1. LoRA 从默认选项变成手术刀，决策顺序是「模型选型 → Prompt → RAG → Agent → SFT/LoRA」。
2. 判断标准：**知道更多用 RAG，做得更稳更规范更像我用 LoRA**；LoRA 改行为模式，不改知识。
3. 只有「任务模式不稳定」才轮到 LoRA；知识/格式/流程/性能问题各有更便宜的解法。
4. 五个真需求：蒸馏替代、规则内化、Multi-LoRA、垂类多模态、算力受限对齐。
5. 真正的门槛是高质量标注数据与「换基座要重做」；上线必须用量化 gate 证明收益。

**自检题**

1. 企业知识库问答，为什么优先 RAG 而不是 LoRA？
   > 要点：知识常更新、需原文引用与权限隔离；RAG 重建索引分钟级，LoRA 重训天到周级且无来源追溯、易灾难性遗忘。
2. 「知道更多 vs 做得更稳」这个判断标准怎么用？
   > 要点：前者是知识问题走 RAG，后者是行为模式问题走 LoRA；先归因再选路。
3. 什么信号说明该从「前端手段」转向 LoRA？
   > 要点：Prompt/RAG 已做到位、有 Baseline 与 Bad Case、任务模式仍不稳定（分类/抽取/风格/规则内化不达标）。
4. Multi-LoRA 路由解决什么问题，为什么边际成本低？
   > 要点：一套基座显存挂多个 Adapter 按请求切换，服务几十个客户/子任务不重复占显存，B 端差异化适配边际硬件成本极低。
5. 为什么「指望少量 SFT 数据拉高通用推理」是错的？
   > 要点：通用推理依赖大规模预训练与 RL 后训练，几百上千问答对只能背表面模板，跨场景泛化反而下降。

**自检题（进阶，接课程主线）**

6. 算力受限、奖励可由程序判定（如 SQL/代码），选哪条 LoRA 后训练路线？
   > 要点：RLVR + GRPO（第 09 讲），组内基线省 value model；冷启动 SFT 用 LoRA 做。
7. 有 8000 对偏好数据、只有 1~2 张卡，选 PPO 还是 DPO？
   > 要点：DPO（第 07 讲），无需 RM 与在线采样；LoRA + 单卡 24GB 可跑 7B。
8. 微调后通用能力下降，第一反应是什么？
   > 要点：混入 5%~15% 通用回放数据，并跑通用能力护栏集量化遗忘（第 14 讲）。

---

## 参考资料

**官方文档：**

- [Hugging Face PEFT：LoRA 原理与实践](https://huggingface.co/docs/peft/en/package_reference/lora)
- [Transformers：量化模型微调](https://huggingface.co/docs/transformers/quantization/finetune)
- [TRL：LoRA / QLoRA 训练实践](https://huggingface.co/docs/trl/peft_integration)

**延伸阅读（经典综述）：**

- [PEFT: LoRA / QLoRA / DoRA 综述](https://www.zenodo.org/records/21610033/files/03_peft-lora-qlora-dora.pdf?download=1)

> 在咱们黑马程序员 AI 大模型课程中，本讲是后训练模块的选型前置：先判断「要不要训」，再进入第 03 讲 SFT、第 07 讲 DPO、第 09 讲 GRPO 的具体训练；第 16 讲会把 LoRA 的训练框架与显存配置落到实处。
