# SFT 与指令数据工程：格式、清洗、质量门禁与过拟合控制

> 本篇解决「把续写模型变成指令跟随模型」的工程部分：格式怎么定、脏数据怎么筛、质量怎么验收、过拟合与遗忘怎么防。产出是 04 篇奖励模型、05 篇拒绝采样与 06 篇 PPO 的共同起点。

---

## 1. 学习目标与项目产出

| 目标 | 可验证动作 |
| --- | --- |
| 定得住格式 | 写出训练、评测、上线共用的 chat template，说明 role 标记、EOS、loss mask 三处约定 |
| 建得起流水线 | 实现脱敏、去重、分层配额、专家改写、质检五步，每步给可执行阈值 |
| 验得了质量 | 给出格式合规率、意图正确率、信息泄露率、重复率、验证集泄漏五项 gate 的算法 |
| 控得住退化 | 解释 epoch、回放比例、验证集设计、NEFTune、packing 如何影响过拟合与遗忘 |
| 落得下代码 | 把伪代码改写成基于 TRL 现行 `SFTConfig` / `SFTTrainer` 的可运行脚本 |

**项目产出**：`sft_dataset.jsonl`（3000 条）、质检报告、SFT 权重 tag。该权重在 06 篇作为冻结参考策略 $\pi_{ref}$ 长期保留。

---

## 2. 核心概念与术语表

| 术语 | 定义 | 工程约定 |
| --- | --- | --- |
| Chat Template | 把 role 与内容拼成模型输入串的固定规则 | 训练、评测、上线调用**同一个函数** |
| Role | system / user / assistant / tool | 客服场景在 system 里写死话术边界与禁用项 |
| Loss Mask | 只对 assistant 回答部分算 loss | prompt、system、padding 位置全置 0 |
| EOS | 序列结束符，决定何时停止 | 缺失或被截断会导致「停不下来」 |
| Packing | 多条样本拼进同一块，减少 padding | 必须阻断跨样本注意力，mask 不串段 |
| NEFTune | 训练期在 embedding 输出加均匀噪声做正则 | 只训练期生效，推理期自动关闭 |
| LoRA | 冻结主干，只训低秩增量 | r 16~64，alpha=2r，dropout 0~0.05，target 覆盖 attention 与 MLP 全部线性层 |
| 灾难性遗忘 | 微调后通用能力下降 | 混入 5%~15% 通用回放数据 |
| 数据泄漏 | 评测题出现在训练集里 | 用 prompt 归一化哈希做去重与隔离 |

**一句话抓住**：SFT 的质量上限由数据决定，不由 epoch 决定。
---

## 3. 数据流水线与模板结构

```mermaid
flowchart LR
    A["原始工单<br/>2 万条"] --> B["脱敏<br/>手机号/单号/姓名"]
    B --> C["归一化 + MinHash 去重<br/>相似度超 0.9 丢弃"]
    C --> D["意图分层<br/>8 类，每类配额"]
    D --> E["专家改写<br/>3000 条标准回答"]
    E --> F["质检五项 gate<br/>格式/意图/泄露/重复/泄漏"]
    F --> G["切分 train 与 val<br/>坏例集单独隔离"]
    G --> H["SFT 训练"]
    H --> I{"五项 gate 全通过?"}
    I -->|否| E
    I -->|是| J["固化 SFT 权重<br/>作为 06 篇的参考策略"]
```

```mermaid
flowchart TD
    T["一条多轮样本 messages"] --> R["render_prompt 逐轮渲染<br/>训练/评测/上线共用"]
    R --> M["tokenize 得 input_ids [L]"]
    M --> S["system 与 user 段<br/>loss_mask = 0"]
    M --> A["每轮 assistant 段<br/>loss_mask = 1"]
    S --> P["padding 位<br/>loss_mask = 0"]
    A --> P
    P --> C["masked_ce_loss<br/>分母为有效 token 数"]
```

**模板不一致是最隐蔽的坑**：训练拼 `<|user|>`、线上拼 `User:`，模型看到的是没见过的分布，线上表现断崖式下降。把 `render_prompt()` 放进 `code/common.py`，训练、评测、上线共用，并加逐字比对单测。

---

## 4. 推导与伪代码

### 4.1 chat template 与逐轮 assistant mask

渲染只有一个入口。`add_generation_prompt` 训练时置 `False`（别喂「现在开始回答」的前缀），推理时置 `True`。

```python
from transformers import AutoTokenizer

def render_prompt(messages, tokenizer, add_generation_prompt=False):
    """把 messages 渲染成与推理完全一致的输入串。训练/评测/上线共用。"""
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt)
```

多轮 mask 靠「逐轮渲染 + 前缀校验」得到：`messages[:i+1]` 的 token 序列减去 `messages[:i]` 的，新增部分即第 $i$ 轮角色段。若新增部分不是前缀的严格延伸，说明模板非单调追加（如每轮重置 system 段），逐轮切分会错位，必须报错而非静默算错。

```python
def build_example(messages, tokenizer, max_length=2048):
    """
    messages: [{"role": ..., "content": str}, ...]
    返回 (input_ids [L], loss_mask [L])；1 表示该位参与 loss。
    """
    ids, mask, prev_len = [], [], 0
    for i, m in enumerate(messages):
        cur = tokenizer(render_prompt(messages[:i + 1], tokenizer),
                        add_special_tokens=False)["input_ids"]     # [L_i]
        if cur[:prev_len] != ids[:prev_len]:
            raise ValueError(f"chat template 非单调追加，第 {i} 轮无法定位角色段")
        seg = [1] * len(cur) if m["role"] == "assistant" else [0] * len(cur)
        mask = mask + seg[prev_len:]                      # 只追加新增部分
        ids, prev_len = cur, len(cur)
    if len(ids) > max_length:
        raise ValueError("样本超长，直接丢弃；截断会切掉结尾 EOS，导致停不下来")
    return ids, mask                                     # [L], [L]
```

> **为什么超长丢弃而非截断**：TRL 默认 `truncation_mode="keep_start"` 从尾部截断，结尾 EOS 会消失，模型学到「回答不会结束」——正是排障第 4 条的成因。教学项目丢弃超长样本，丢弃率纳入质检报告。

### 4.2 数据构建五步

```python
def build_sft(raw_tickets, badcase_pool, quota_per_intent=375, val_ratio=0.1):
    """
    raw_tickets:  原始工单列表
    badcase_pool: 历史投诉与幻觉样例（外部来源），永久不进训练集
    返回 dict(train, val, badcase)
    """
    data = [desensitize(t) for t in raw_tickets]              # ① 脱敏：正则 + 词典
    data = dedup(data, sim_threshold=0.9)                     # ② MinHash/SimHash 去重
    data = stratify(data, by="intent", quota=quota_per_intent)  # ③ 意图分层配额
    data = expert_rewrite(data, style_guide=STYLE_GUIDE)      # ④ 专家改写
    data = [d for d in data if rule_check(d)]                 # ⑤ 规则 + 模型质检
    train, val = split_with_hash_isolation(data, val_ratio=val_ratio)
    return {"train": train, "val": val, "badcase": list(badcase_pool)}
```

**坏例集口径必须固定**：坏例来自线上历史投诉与人工构造的幻觉样例，属外部数据，**永久不进训练集**，只用于回归（G5 要求 100% 不复发）。不要从训练数据里切一份当坏例——那样与训练集同分布，回归通过率没有信息量。

`rule_check` 至少含五项，全部在**文本层**判定：

1. 回答长度落在 20~500 字区间；
2. 不含「作为 AI」「我无法」类套话；
3. 不含内部系统名与内部字段；
4. 不含手机号、身份证、订单号等未脱敏残留（正则 + 结构化抽取双通道）；
5. 不含与 system 边界冲突的承诺话术（承诺赔付、索取密码等）。

**EOS 检查不属于文本层**：`rule_check` 拿不到 token 序列。EOS 校验放 token 层——在 `build_example()` 的 `input_ids` 上断言最后一轮 assistant 段末位等于 `tokenizer.eos_token_id`，且段内不含提前出现的 EOS（会让模型学会「话说一半就停」）。

### 4.3 packing 与跨样本注意力

`packing=True` 把多条短样本拼进一个定长块，省掉 padding。代价是注意力必须限制在段内：否则第 $k$ 段会 attend 到第 $k-1$ 段结尾，模型学到「答案依赖上一条无关样本」，loss 也把上一段 token 算进了本段的预测条件。

```python
import torch

def pack_batch(examples, block_len):
    """examples: list[(input_ids, loss_mask)] → flat_ids [N]、flat_mask [N]、
    position_ids [N]、attn [N, N]（块对角，阻断跨样本注意力）"""
    flat_ids, flat_mask, position_ids, seq_ids = [], [], [], []
    for k, (ids, m) in enumerate(examples):
        ids, m = ids[:block_len], m[:block_len]
        flat_ids += ids
        flat_mask += m                    # mask 随段一起搬，不串段
        position_ids += list(range(len(ids)))   # 每段位置从 0 重新计数
        seq_ids += [k] * len(ids)
    seq = torch.tensor(seq_ids)
    attn = (seq[None, :] == seq[:, None]).float()   # [N, N]
    return flat_ids, flat_mask, position_ids, attn
```

TRL 不走稠密掩码：`packing=True` 隐含 `padding_free=True`，把整批 flatten 成连续序列，靠 FlashAttention 的 `cu_seqlens` 做变长分段，**需要 FlashAttention**。自实现用上面的块对角掩码，等价但更慢。

### 4.4 损失函数

$$\mathcal{L}_{\text{SFT}}(\theta)=-\frac{1}{\sum_{t} m_t}\sum_{t=1}^{L} m_t\log P_\theta(y_t\mid y_{<t})$$

分母是**有效 token 数**而非 $B\times L$。用 $B\times L$ 会把梯度按 padding 比例稀释，loss 随 batch 组成漂移，早停与调度失去可比性。

```python
def masked_ce_loss(logits, input_ids, loss_mask):
    """
    logits [B,L,V]（未归一化）；input_ids [B,L]；loss_mask [B,L]，1=参与 loss。
    返回标量 loss。
    """
    logp = torch.log_softmax(logits[:, :-1].float(), dim=-1)   # [B, L-1, V] 升 float32
    target = input_ids[:, 1:]                                  # [B, L-1] 错位一位
    tok_lp = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)  # [B, L-1]
    m = loss_mask[:, 1:].to(tok_lp.dtype)                       # [B, L-1]
    return -(tok_lp * m).sum() / m.sum().clamp(min=1.0)
```

`log_softmax` 后必须 `.float()`：bf16 下小概率 token 的对数会丢精度，下溢成 $-\infty$ 会在 gather 后变成 nan。

### 4.5 训练循环：参数分组与真正的早停

AdamW 的 weight decay 不应作用在 bias 与归一化层参数上（它们是一维的，衰减会直接改变层的整体尺度）。TRL 的 `TrainingArguments` 内部已做分组，手写循环要自己分组。

```python
from transformers import get_linear_schedule_with_warmup

def build_param_groups(model, weight_decay=0.01):
    """bias 与一维（LayerNorm/RMSNorm）参数不做权重衰减。"""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim == 1 or name.endswith(".bias") else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]

@torch.no_grad()
def eval_token_loss(model, val_loader):
    """验证集 token 级平均 loss，只做前向。"""
    model.eval()
    tot_loss, tot_tok = 0.0, 0.0
    for batch in val_loader:
        batch = {k: v.to(model.device) for k, v in batch.items()}
        logits = model(input_ids=batch["input_ids"],
                       attention_mask=batch["attention_mask"]).logits
        m = batch["loss_mask"][:, 1:].float()                        # [B, L-1]
        logp = torch.log_softmax(logits[:, :-1].float(), dim=-1)      # [B, L-1, V]
        tok_lp = logp.gather(-1, batch["input_ids"][:, 1:].unsqueeze(-1)).squeeze(-1)
        tot_loss += -(tok_lp * m).sum().item()
        tot_tok += m.sum().item()
    return tot_loss / max(tot_tok, 1.0)

def train_sft(model, train_loader, val_loader, val_samples, tokenizer, judge, cfg):
    """
    model:        AutoModelForCausalLM（可被 LoRA 包裹）
    train_loader: 产出 dict(input_ids [B,L], attention_mask [B,L], loss_mask [B,L])
    val_loader:   同结构，只做前向
    val_samples:  验证集原始样本，用于算意图正确率
    judge:        示意接口 judge(answer, intent) -> bool
    cfg:          含 epochs / lr / weight_decay / max_grad_norm / patience / out_dir
    """
    total_steps = cfg.epochs * len(train_loader)
    optim = torch.optim.AdamW(build_param_groups(model, cfg.weight_decay), lr=cfg.lr)
    sched = get_linear_schedule_with_warmup(
        optim, num_warmup_steps=int(0.03 * total_steps),
        num_training_steps=total_steps)

    best_score, best_state, bad_epochs = -1.0, None, 0
    for epoch in range(cfg.epochs):                      # 1~3，别贪多
        model.train()
        for batch in train_loader:
            batch = {k: v.to(model.device) for k, v in batch.items()}
            out = model(input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"])
            loss = masked_ce_loss(out.logits, batch["input_ids"], batch["loss_mask"])
            loss.backward()                              # ① 先反传求梯度
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optim.step()                                 # ② 再更新参数
            sched.step()
            optim.zero_grad(set_to_none=True)

        # ---- 验证 + 早停：追踪最优 epoch 并保存 best checkpoint ----
        val_loss = eval_token_loss(model, val_loader)
        score = intent_accuracy(model, val_samples, tokenizer, judge)
        if score > best_score + 1e-4:
            best_score, bad_epochs = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.save_pretrained(f"{cfg.out_dir}/best")  # 存 best，而不是最后一轮
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:               # 连续 patience 轮不涨就停
                break
    if best_state is not None:
        model.load_state_dict(best_state)                 # 回滚到 best
    return model, {"best_intent_acc": best_score, "last_val_loss": val_loss}
```

**早停与门禁是两件事**：早停看「指标还在不在涨」，门禁看「指标够不够高」。混成一个 `if score < gate: break` 既不追踪最优 epoch 也不存 best，实际交付的是最后一轮权重。正确做法：早停挑 best，门禁放行，分开判定。

```python
def intent_accuracy(model, val_samples, tokenizer, judge):
    """示意接口：逐条贪心生成（do_sample=False、max_new_tokens=256）后
    交给 judge(answer, intent) -> bool，返回命中比例。"""
    model.eval()
    hit = 0
    with torch.no_grad():
        for s in val_samples:
            enc = tokenizer(render_prompt(s["messages"][:-1], tokenizer, add_generation_prompt=True),
                            return_tensors="pt", add_special_tokens=False).to(model.device)
            out = model.generate(**enc, max_new_tokens=256, do_sample=False)
            answer = tokenizer.decode(out[0][enc["input_ids"].shape[-1]:], skip_special_tokens=True)
            hit += int(judge(answer, s["intent"]))
    return hit / len(val_samples)
```

### 4.6 NEFTune

NEFTune 在训练期给 embedding 输出加均匀噪声，相当于表示空间的数据增强，抑制小指令集过拟合。实现只有一层包装：

```python
class NEFTuneEmbedding(torch.nn.Module):
    """训练期在 embedding 输出上加均匀噪声；model.eval() 后自动关闭。"""

    def __init__(self, base, alpha=5.0):
        super().__init__()
        self.base, self.alpha = base, alpha

    def forward(self, input_ids):
        emb = self.base(input_ids)                        # [B, L, H]
        if not self.training or self.alpha <= 0:
            return emb
        dims = emb.size(-1) * emb.size(-2)
        mag = self.alpha / torch.sqrt(torch.tensor(float(dims), device=emb.device))
        return emb + torch.zeros_like(emb).uniform_(-mag, mag)
```

`self.training` 由 `nn.Module.train()` / `eval()` 自动维护，推理无需额外开关。TRL 侧对应 `SFTConfig(neftune_noise_alpha=5)`。

### 4.7 LoRA SFT 配置

LoRA 的 target 必须覆盖 attention 与 MLP 的全部线性层，只挂 q/v 会明显掉点，尤其在需要学新格式的场景。

```python
from peft import LoraConfig

lora_cfg = LoraConfig(
    r=32,                    # 基准区间 16~64
    lora_alpha=64,           # alpha = 2r
    lora_dropout=0.05,       # 基准区间 0~0.05
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
)
```

学习率随训练参数量变：全参 SFT 用 1e-5~2e-5，LoRA 用 1e-4~2e-4（只训新增参数，梯度尺度小）。epoch 全参 1~3、LoRA 2~3。

### 4.8 落到 TRL 现行 API

上面的伪代码对应真实脚本 `code/train_sft.py`（argparse 参数、内置 toy 数据、`--dry_run` 冒烟模式）。等价 TRL 配置：

```python
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

args = SFTConfig(
    output_dir="out-sft",
    max_length=2048,                # 现行参数名；默认 1024
    packing=False,                  # 关闭时逐条独立，mask 最直观
    completion_only_loss=True,      # prompt-completion 数据集：只算 completion
    assistant_only_loss=True,       # 多轮：只算 assistant 轮
    num_train_epochs=2,
    learning_rate=2e-5,             # 全参 1e-5~2e-5；LoRA 改 1e-4~2e-4
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    gradient_checkpointing=True,
    bf16=True,
    neftune_noise_alpha=5,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,    # 结束自动回滚到 best
    metric_for_best_model="eval_loss",
    greater_is_better=False,
)

trainer = SFTTrainer(
    model="Qwen/Qwen2.5-1.5B-Instruct",
    args=args,
    train_dataset=load_dataset("trl-lib/Capybara", split="train"),
    peft_config=lora_cfg,           # 全参训练时去掉这一行
)
trainer.train()
```

三处容易踩的 API 细节：

- `completion_only_loss` 默认 `None`，**按数据集类型自动决定**：prompt-completion 数据集只算 completion，language modeling 数据集算全序列。要显式控制就写 `True` / `False`。
- `assistant_only_loss=True` 要求 chat template 含 `{% generation %}` / `{% endgeneration %}`。TRL 会给已知模型族（Qwen3、Llama 3.x、DeepSeek、Gemma、GLM、SmolLM2、Phi-4 等）自动打补丁；其他模型要自查模板，缺标记时该参数会失效或报错。
- `packing=True` 隐含 `padding_free=True`，**需要 FlashAttention**；此时 `max_length` 从「单条样本上限」变成「块长」。

### 4.9 质检与五项 gate

| gate | 计算方式 | 放行阈值 |
| --- | --- | --- |
| 格式合规率 | 渲染成功 + role 合法 + token 层 EOS 校验通过数 / 总数 | ≥98%（G1） |
| 意图正确率 | 验证集抽检 200 条，人工判定是否解决该意图 | ≥90%（教学项目默认值） |
| 信息泄露率 | 正则 + 结构化抽取命中内部字段或隐私的样本数 / 总数 | 0 |
| 重复率 | 归一化后完全重复的样本数 / 总数 | ≤1% |
| 验证集泄漏 | train 与 val 的 prompt 归一化哈希交集 | 0 |

> 上表阈值是**教学项目默认值，换数据集/模型需重新标定**。意图正确率 90% 不属于八项门禁（G1~G8），是本篇为 SFT 单设的项目级门禁；G5 口径见 4.2。

---

## 5. 业务实战：客服 SFT 数据集 3000 条

**【教学模拟案例】以下数字为示例口径，用于演示方法，非真实实测。**

| 环节 | 具体做法 | 为什么 |
| --- | --- | --- |
| 意图分层 | 退换货、账单、账号、物流、售后、投诉、咨询、其他，各约 375 条（8×375=3000） | 防高频意图淹没长尾 |
| system 固化 | 「不承诺赔付、不索取密码、需要单号时主动询问」 | 合规前置，减轻 RL 负担 |
| 难度分层 | 单轮 60%、多轮 25%、含歧义或情绪化 15% | 真实工单不是标准问句 |
| 坏例集 | 200 条历史投诉与幻觉样例，外部来源，永久不进训练集 | 每阶段跑一遍回归 |
| 回放集 | 300 条通用指令与常识问答 | 守住通用能力，占比 10%（5%~15%） |

**【教学模拟案例】数据层 bad case**：SFT 后模型对「我要投诉」一律回「已为您提交工单」，但并未调用工单系统。定位发现专家改写样本里 40% 用了这句套话。处置：改写规范要求回答必须含**下一步可执行动作**（要单号 / 给查询入口 / 说明时效），补 400 条多轮样本重训，`rule_check` 加「有无可执行动作」。

这类问题在 PPO 阶段修的代价远高于在 SFT 阶段：奖励模型同样偏好这类听起来圆满的套话，无法区分「声称已提交」与「真的给了查询入口」。所以格式与合规类行为应在 SFT 阶段钉死，不留给 RL 兜底。

**关于「RL 教不会新技能」**：这个说法需要限定。偏好型奖励下，RL 主要在已有行为分布上重新分配概率——它能通过探索学到新行为，但噪声大、样本效率低，探索出的行为容易落在 RM 的漏洞上。只有奖励可由程序精确验证的场景（09 篇 RLVR）里，RL 才具备稳定学习新技能的条件。因此**格式、合规、话术边界这类行为**必须在 SFT 阶段用数据钉死。

---

## 6. 常见坑与排障清单

| # | 现象 | 根因 | 处置 |
| --- | --- | --- | --- |
| 1 | 模型复述用户问题 | loss 没 mask prompt | 修 loss mask，见 01 篇与本篇 4.1 |
| 2 | 线上远差于离线 | 训练与推理 chat template 不一致 | 统一 `render_prompt()`，加逐字比对单测 |
| 3 | 训 5 个 epoch 后回答僵化、通用能力掉 | 过拟合 + 灾难性遗忘 | epoch 降到 2~3、加 10% 回放、早停并回滚 best |
| 4 | 回答停不下来 | EOS 被截断，或模板没写结束符 | 检查拼接、`max_new_tokens` 与超长丢弃策略 |
| 5 | 评测分数虚高 | 评测题泄漏进训练集 | prompt 归一化哈希隔离，切分放在去重之后 |
| 6 | 泄露客户手机号 | 脱敏正则覆盖不全 | 加结构化字段抽取 + 抽检，泄露率必须为 0 |
| 7 | 长尾意图答得差 | 分层配额没做，数据偏科 | 按意图配额补齐，必要时合成 + 人工复核 |
| 8 | packing 后 loss 变乱、回答出现跨样本内容 | 跨样本注意力没阻断，或 mask 串段 | 块对角掩码 / FlashAttention `cu_seqlens`，确认 mask 随段搬运 |
| 9 | `assistant_only_loss=True` 不生效 | chat template 缺 `{% generation %}` | 检查模板，或改用 prompt-completion + `completion_only_loss` |
| 10 | 早停后交付的是最后一轮权重 | 只判 gate 不存 best | 追踪最优指标 + 存 best + 结束时 `load_state_dict` |

---

## 7. 实战任务与验收标准

| 级别 | 任务 | 验收标准 |
| --- | --- | --- |
| 必做 | 构建 3000 条数据集并输出质检报告 | 五项 gate 全达标，附意图分布图与坏例集来源说明 |
| 必做 | 实现 `masked_ce_loss`，证明 prompt 位梯度为 0 | 单测通过，能解释分母为何是有效 token 数 |
| 必做 | 跑通 `code/train_sft.py --dry_run` | 2 步训练 + 1 次验证，输出 loss 与参数分组统计 |
| 进阶 | 对比 epoch=2 与 epoch=5 的意图正确率与通用能力 | 提交对比表，给出早停依据与 best 选择理由 |
| 进阶 | 开/关 NEFTune 各训一次 | 提交两条验证集 loss 曲线与结论 |
| 挑战 | 设计「防模板不一致」的一致性测试 | 三处输入串逐字相同，CI 自动校验 |

**交付物**：`sft_dataset.jsonl`、质检报告、SFT 权重 tag、`code/train_sft.py` 运行记录。

---

## 8. 小结与自检题

**小结**

1. SFT 是数据工程：脱敏、去重、分层、改写、质检五步都有量化 gate，坏例集来自外部历史投诉且永久不进训练集。
2. 训练与推理必须共用同一个 chat template；loss 只算 assistant 段，分母是有效 token 数。
3. 多轮 mask 靠逐轮渲染加前缀校验；packing 必须阻断跨样本注意力，mask 随段搬运。
4. epoch 1~3、5%~15% 回放、验证集早停并回滚 best，是防过拟合与遗忘的标准组合；NEFTune 是低成本正则补充。
5. 格式与合规类行为应在 SFT 阶段用数据钉死，不留给 RL 兜底；RL 的能力边界见 06/09 篇。

**自检题**

1. 为什么 SFT 的 loss 要 mask 掉 prompt？
   > 要点：避免学「复述问题」，把梯度集中在回答行为上；分母换成有效 token 数。
2. 线上表现断崖下降，第一处该查什么？
   > 要点：训练与推理的 chat template（role 标记、EOS、换行、`add_generation_prompt`）是否逐字一致。
3. 回放集比例怎么定？
   > 要点：用通用能力验证集扫 5% / 10% / 15%，选业务不降且通用不掉的最小的那个。
4. 为什么评测集泄漏要在去重之后切分？
   > 要点：先切分再去重会让近似重复的 prompt 跨 train/val，离线分数虚高。
5. 「回答全是套话」该在哪一阶段修？
   > 要点：SFT 的改写规范与质检规则；RL 阶段 RM 也偏好套话，修起来代价高得多。

---

## 9. 参考资料

- [InstructGPT: Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) — SFT 数据构成、指令多样性与三阶段流程的原始出处。
- [LIMA: Less Is More for Alignment](https://arxiv.org/abs/2305.11206) — 1000 条精选样本的对照实验，支撑「数据质量优先于数据量」。
- [NEFTune: Noisy Embeddings Improve Instruction Finetuning](https://arxiv.org/abs/2310.05914) — 训练期 embedding 加噪正则的原始论文。
- [Efficient Sequence Packing without Cross-contamination](https://arxiv.org/abs/2107.02027) — 序列打包的装箱形式化与跨样本污染规避。
- [TRL — SFT Trainer 文档](https://huggingface.co/docs/trl/sft_trainer) — `SFTConfig` 现行参数与最小用法。
- [Transformers — Chat templates](https://huggingface.co/docs/transformers/chat_templating) — `apply_chat_template` 语义与 `add_generation_prompt` 约定。
