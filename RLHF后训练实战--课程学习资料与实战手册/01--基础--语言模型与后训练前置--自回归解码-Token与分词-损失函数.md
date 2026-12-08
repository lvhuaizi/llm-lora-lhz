# 语言模型与后训练前置：自回归解码、Token 与分词、损失函数

> 本篇补齐后训练真正会用到的三块前置：模型内部怎么把 logits 变成概率、训练时 loss 落在哪些 token 上、推理时 token 怎么一个个被采样出来。读完应能从模型里直接取出策略优化需要的 $\log\pi_\theta(a_t\mid s_t)$，并说清它在数值上为什么会出错。第 02 篇补齐梯度、KL 与优势估计，第 03 篇开始进入 SFT。

---

## 1. 学习目标与实战产出

| 目标 | 可验证动作 |
| --- | --- |
| 讲清自回归 | 能画出「prompt → logits → 采样 → 拼回输入」的循环，并说明 KV Cache 到底省了什么、省下的显存怎么算 |
| 算得出 logprob | 能从 logits 写出 `log_softmax → gather` 两步，并解释为什么必须在 log 空间算、为什么必须升到 fp32 |
| 分清三处 loss | 能指出预训练、SFT、策略优化各自对哪些 token 计算梯度，以及分母该用什么 |
| 会调解码参数 | 面对「事实型要稳 / 创意型要活 / 推理型要长 / 造候选要散」四类需求，给出 temperature、top_p、max_new_tokens 配置 |
| 讲得清分词 | 能演示 BPE 的合并过程，说明 BBPE 与 special token 的作用，以及 chat template 如何决定 mask |

**实战产出**：在配套代码目录的 `code/common.py` 中实现并验证 `sequence_logprob`（含 prompt / padding 双 mask）、`masked_mean` 等共享工具。第 03 篇的 SFT、第 06 篇的 PPO rollout、第 16 篇的工程脚本都复用同一份实现，避免各写各的导致口径漂移。本篇另交付一张业务语料的 token 长度分布表，用于设定 `max_new_tokens` 与成本预算。

---

## 2. 核心概念与术语表

| 术语 | 定义 | 工程里要注意 |
| --- | --- | --- |
| Token | 模型处理文本的最小单位，由 BPE / BBPE 等子词算法切出 | 中文常见 1 字 ≈ 1 token 量级，但数字串、emoji、罕见符号的切法差异极大，一律实测 |
| 词表 vocab | 全部 token 的集合，规模常见 3 万~15 万 | logits 最后一维就是它；它是长上下文显存的主要来源之一 |
| Logits | 模型对每个 token 打出的未归一化分数 $z\in\mathbb{R}^V$ | **不能**直接当概率用；数值范围可能很大 |
| 自回归 | $P(y)=\prod_t P(y_t\mid x,y_{<t})$，每步只依赖已生成内容 | 生成第 $t$ 个 token 时，前缀全部是已知输入 |
| Teacher Forcing | 训练时把标准答案直接喂进去，不喂模型自己的预测 | 训练与推理分布不一致（暴露偏差）的来源之一 |
| KV Cache | 缓存已算过的 Key / Value，避免每步重算整段前缀 | 显存随长度线性增长，长思维链必须先算这笔账 |
| logprob | $\log P(y_t\mid\cdot)$；策略优化里的 $\log\pi_\theta(a_t\mid s_t)$ 就是它 | log 域本身数值稳定，但升 fp32 才能保住差值精度 |
| 交叉熵 | $-\log P(\text{正确 token})$，语言建模的训练目标 | SFT 只对回答部分求平均，分母是有效 token 数 |
| BPE / BBPE | 反复合并语料中最高频的相邻符号对，直到词表装满 | BBPE 以 256 个字节为初始词表，天然无 OOV |
| Special token | 不参与 BPE 合并、在词表中占独立 id 的控制符 | 训练与推理的 `add_special_tokens` 必须一致 |
| Chat template | 把多轮 messages 渲染成单一字符串的确定性函数 | 训练与推理共用同一个函数，否则 mask 与格式全错 |

**一句话抓住**：**模型每一步输出的不是「字」，而是「词表上一整套概率」**；后训练做的所有事情，本质都是在调整这套概率分布。

---

## 3. 自回归解码与 logprob 计算链

```mermaid
sequenceDiagram
    participant U as 用户 prompt
    participant T as 分词器
    participant M as 模型 forward
    participant S as 采样器
    U->>T: "我的订单怎么还没到？"
    T->>M: input_ids [B, L]
    loop 每生成一个 token
        M->>M: logits [B, L, V]（KV Cache 复用前缀）
        M->>S: 取最后一位 logits → log_softmax
        S->>S: temperature / top_k / top_p 过滤 → 采样
        S->>M: new_token 拼回 input_ids
        S-->>U: 流式输出该 token
    end
    Note over M,S: 每步被选中 token 的 logprob 存下来 → 采样侧的 logπ_old
```

```mermaid
flowchart LR
    A["input_ids<br/>[B, L]"] --> B["模型 forward<br/>hidden [B, L, H]"]
    B --> C["lm_head<br/>logits [B, L, V]"]
    C --> D["log_softmax<br/>logp [B, L, V]"]
    D --> E["gather(选中 token id)<br/>logπ [B, L]"]
    E --> F["SFT 损失<br/>-sum(logπ·mask)<br/>/ sum(mask)"]
    E --> G["策略优化<br/>ρ = exp(logπ_new - logπ_old)"]
    E --> H["置信度与拒答<br/>序列平均 logprob"]
```

**三条支线是同一份 logprob**：SFT 拿它算监督损失，策略优化拿它算概率比，线上拿它做低置信度拒答。`code/common.py` 里把 `sequence_logprob` 写对，这三处都不用重写，也不会出现「训练用的 mask 和评测用的 mask 不一样」这类隐蔽 bug。

---

## 4. 推导与伪代码

### 4.1 从 logits 到损失

$$P(y_t\mid x,y_{<t})=\mathrm{softmax}(z_t)_{y_t}=\frac{e^{z_{t,y_t}}}{\sum_v e^{z_{t,v}}},\qquad
\mathcal{L}_{\text{LM}}=-\frac{1}{\sum_t m_t}\sum_t m_t\log P(y_t\mid x,y_{<t})$$

$m_t$ 是 mask：prompt 位置为 0，回答位置为 1，padding 位置为 0。**SFT 最常见的错误是忘了 mask prompt**，模型会把一半算力花在「复述用户问题」上。

```python
import torch

def sft_loss(logits, input_ids, answer_mask, attention_mask):
    """
    logits         : [B, L, V]  模型输出，未归一化
    input_ids      : [B, L]     完整序列
    answer_mask    : [B, L]     1=回答 token，0=prompt/padding
    attention_mask : [B, L]     1=真实 token，0=padding
    返回标量损失；分母是有效回答 token 数，不是 B*L。
    """
    logp_all = torch.log_softmax(logits[:, :-1].float(), dim=-1)      # [B, L-1, V]
    target = input_ids[:, 1:]                                        # [B, L-1]  错位对齐
    tok_lp = logp_all.gather(-1, target.unsqueeze(-1)).squeeze(-1)    # [B, L-1]
    valid = (answer_mask[:, 1:] * attention_mask[:, 1:]).to(tok_lp.dtype)  # [B, L-1]
    n_tok = valid.sum().clamp(min=1)
    return -(tok_lp * valid).sum() / n_tok
```

**为什么分母不能用 $B\times L$**：那样会让短回答样本的每个 token 权重被长序列稀释，等价于给不同样本施加了与长度相关的隐式权重。分母用有效 token 数，损失才与「每个回答 token 的平均对数似然」对应。

### 4.2 取出策略优化要的 logπ

策略优化要的是**只覆盖回答部分**的逐 token logprob。prompt 部分虽然也在序列里，但它们是条件而不是动作，不能进概率比；如果只 mask padding 而不 mask prompt，$\rho_t$ 会在 prompt 位置上被算成无意义值，并把 KL 统计整体抬高。

```python
def sequence_logprob(model, input_ids, attention_mask, answer_mask):
    """
    返回 tok_lp: [B, L-1]，仅在「回答 且 非 padding」位置保留 logπ，其余为 0。
    采样阶段调用时外层包 torch.no_grad()；训练阶段需要保留计算图，不要包。
    """
    out = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = out.logits.float()                                       # [B, L, V]  升 fp32
    logp_all = torch.log_softmax(logits[:, :-1], dim=-1)              # [B, L-1, V]
    target = input_ids[:, 1:]                                         # [B, L-1]
    tok_lp = logp_all.gather(-1, target.unsqueeze(-1)).squeeze(-1)     # [B, L-1]
    valid = (answer_mask[:, 1:] * attention_mask[:, 1:]).to(tok_lp.dtype)  # [B, L-1]
    return tok_lp * valid
```

`answer_mask` 的来源见 5.3 节；采样侧与训练侧必须用同一个函数生成，否则「同一个序列的 logπ_old 与 logπ_new 口径不同」会直接毁掉概率比。

### 4.3 数值精度：下溢的是概率，不是 logprob

原稿常见的错误说法是「fp16 下 logprob 会下溢」。这个机制讲反了：

- `log_softmax` 的标准实现是**先减去每行最大值**再计算 $\log\sum_v e^{z_v - \max}$，输出在 log 域，典型取值范围是 $[-30, 0]$，fp16 的可表示范围完全覆盖，**不会下溢**。
- 真正下溢的是**概率** $p=\exp(\log p)$。fp16 的最小正规数约 $6.1\times10^{-5}$，最小次正规数约 $6\times10^{-8}$；当 $p$ 低于这个量级时直接变成 0。此时 $p_{\text{new}}/p_{\text{old}}$ 会变成 $0/0$ 或 $x/0$，输出 nan / inf。
- bf16 的指数位与 fp32 相同（8 位），最小正规数约 $1.18\times10^{-38}$，几乎不会下溢；但它的尾数只有 8 位，$\log\pi$ 的**差值**精度严重不足。$\rho=\exp(\log\pi_{\text{new}}-\log\pi_{\text{old}})$ 在 $\rho\approx1$ 附近时，差值会被量化噪声淹没。

**结论**：取 logprob 一律 `.float()` 升到 fp32，在 log 空间相减，最后才 exp。另外，fp16 训练需要的 `GradScaler` 是针对**梯度**下溢的 loss scaling 机制，与 logprob 无关，不要把两者混为一谈。

### 4.4 核采样（top_p）的正确实现

top_p 的标准定义是「保留累积概率刚好达到或略超过 top_p 的最小集合」，也就是**保留跨过阈值的那一个 token**。判据必须用「不含自身的累积和」：

```python
def top_p_filter(logits, top_p):
    """
    logits : [B, V]  已做 temperature 缩放
    返回   : [B, V]  非保留位置置为 -inf
    """
    probs = torch.softmax(logits.float(), dim=-1)                        # [B, V]
    sorted_p, sorted_idx = torch.sort(probs, dim=-1, descending=True)    # [B, V]
    cum = sorted_p.cumsum(dim=-1)                                        # [B, V] 含自身的累积和
    keep_sorted = (cum - sorted_p) < top_p                               # [B, V] 不含自身的累积和
    keep_sorted[..., 0] = True                                           # 至少保留概率最大的一个
    # 逆置换：把「降序位置上的保留标记」scatter 回原始词表下标
    keep = torch.zeros_like(keep_sorted).scatter(-1, sorted_idx, keep_sorted)  # [B, V]
    return logits.masked_fill(~keep, float("-inf"))
```

**为什么不能写成 `keep = cum <= top_p`**：那样会漏掉跨阈值的那一个 token，实际保留的累积质量始终小于 top_p；当排名第一的 token 概率本身就大于等于 top_p 时会保留 0 个 token，只能靠 `keep[..., 0] = True` 兜底——而这个兜底正好掩盖了判据本身的错误。

生产环境不必手写：Hugging Face 提供了等价的 `TopPLogitsWarper`（升序排序后判定 `cumulative_probs <= 1 - top_p` 的位置需要移除，并强制保留 `min_tokens_to_keep` 个），两者的判定在数学上一致，行为对得上。手写版本只在需要把采样逻辑嵌进自定义训练循环时才用。

```python
from transformers import TopPLogitsWarper

warper = TopPLogitsWarper(top_p=0.9, min_tokens_to_keep=1)
logits = warper(input_ids=None, scores=logits)   # scores: [B, V]
```

### 4.5 解码参数与业务配置

| 业务场景 | temperature | top_p | max_new_tokens | 理由 |
| --- | --- | --- | --- | --- |
| 事实型问答 / 客服 | 0.1~0.3 | 0.8 | 256 | 答案要稳定可复现，便于回归与质检 |
| 营销文案 / 创意 | 0.8~1.0 | 0.95 | 512 | 需要多样性 |
| 数学推理 / 长思维链 | 0.6~0.8 | 0.95 | 4096 以上 | 采样多条做自洽性投票，长度预算要给足 |
| 生成偏好候选（供标注） | 0.9~1.1 | 0.95 | 512 | 故意拉开差异，标注才有信息量 |

**给奖励模型造候选用高温，给线上用户用低温**，这两处配置不能复用同一份参数文件。候选池如果温度太低，两条回答几乎一样，标注员无法区分，偏好对的信息量趋近于零。

### 4.6 KV Cache 显存公式

$$\text{KV Cache 字节数}=2\times n_{\text{layers}}\times n_{\text{kv\_heads}}\times d_{\text{head}}\times L\times B\times b$$

其中 $2$ 对应 Key 与 Value，$b$ 是每个元素的字节数（bf16 / fp16 为 2，fp32 为 4），$L$ 是序列长度，$B$ 是 batch size。分组注意力（GQA / MQA）通过减小 $n_{\text{kv\_heads}}$ 直接把这一项按比例压下来。

以 Qwen2.5-7B-Instruct 的公开配置为例（`num_hidden_layers=28`、`num_attention_heads=28`、`num_key_value_heads=4`、`hidden_size=3584`，故 $d_{\text{head}}=3584/28=128$）：

- 单条序列每个 token：$2\times28\times4\times128=28\,672$ 个元素，bf16 下 $57\,344$ 字节，约 56 KiB。
- $L=4096$、$B=8$ 时：$57\,344\times4096\times8\approx1.75\text{ GiB}$。

这条公式是长思维链任务做显存预算的起点。**另一个容易被忽略的大头是 logits 张量**：形状 $[B,L,V]$，在上面的配置里取 fp32 会占 $8\times4096\times152064\times4\approx18.6\text{ GiB}$，比 KV Cache 大一个数量级。训练时不要一次性 materialize 全序列 logits，应按 chunk 计算损失或使用融合交叉熵实现。

### 4.7 token 成本估算

$$\text{单次成本}\approx(L_{\text{prompt}}+L_{\text{answer}})\times\text{单价},\qquad L_{\text{中文}}\approx\text{字数}\times k$$

系数 $k$ 随分词器与文本类型（正文 / 表格 / 代码 / 数字串）变化很大，**不要用拍来的系数做预算**。做法是拿真实分词器跑一遍业务语料，出 P50 / P95 / P99 分布表，再按 P95 而不是均值做灰度预算，否则长会话会直接打穿成本与延迟。

系统提示词、few-shot 示例、工具返回内容都会计入 $L_{\text{prompt}}$，多轮场景下这部分会随轮数线性累积。

---

## 5. 分词、special token 与 chat template

### 5.1 BPE 的合并过程

BPE 的规则只有一句：**反复把语料中最高频的相邻符号对合并成新符号，直到词表达到目标规模**。用一个最小语料走一遍（已加词尾标记 `</w>`）：

| 词 | 词频 | 初始切分 |
| --- | --- | --- |
| low | 5 | `l o w </w>` |
| lower | 2 | `l o w e r </w>` |
| lowest | 1 | `l o w e s t </w>` |

初始词表 8 个符号：`{l, o, w, e, r, s, t, </w>}`。统计相邻对频率并逐轮合并：

| 轮次 | 最高频相邻对 | 次数 | 合并后新增符号 |
| --- | --- | --- | --- |
| 1 | (l, o) | 8 | `lo` |
| 2 | (o, w) | 8 | `ow` |
| 3 | (low, `</w>`) | 5 | `low</w>` |
| 4 | (low, e) | 3 | `lowe` |

四轮之后：low 编码为单个 token `low</w>`；lower 编码为 `lowe` + `r` + `</w>` 共 3 个 token。**合并顺序由语料频率决定，与语义无关**，这是子词切分一切「看起来没道理」的切法的根源。实际实现中并列频率需要确定性打破平局的规则（常见是按符号字典序或首次出现顺序），否则同一份语料可能训出不同词表。

### 5.2 BBPE 与预分词正则

字节级 BPE（BBPE，GPT-2 起成为主流）把初始词表从「Unicode 码点」换成 **256 个字节**。动机是：如果按码点起步，覆盖全部 Unicode 需要的初始符号数超过 13 万，远大于常见的 3 万~6 万词表规模；换成字节后初始词表恒为 256，且任何字符串都可表示，**天然没有 OOV**。

BBPE 还会配一条预分词正则，把文本先切成「不允许跨类合并」的片段（字母 / 数字 / 标点 / 空白各自成段，仅对空格开头的片段放行）。这条规则解释了两个常见现象：

- 同一个词带不带前导空格、后面跟句号还是问号，会被切成不同 token，因为预分词已经把它们分到不同片段。
- **数字串的切法完全由该分词器的正则决定**：有的实现把连续数字当一个片段，有的按 1~3 位分组，有的逐位切开。因此长单号、身份证号、订单号会被切成不规则片段。这类问题只能靠真实分词器实测确认，不能靠推测。

### 5.3 Special token

Special token 不参与 BPE 合并，在词表里占独立 id。常见的有：文本边界符（如 `<|endoftext|>`）、对话角色标记（如 `<|im_start|>` / `<|im_end|>`）、填充符 `<pad>`、以及工具调用与思考过程的结构化标记。

三条工程约束：

1. **训练与推理的 `add_special_tokens` 必须一致**。训练时不加、推理时加（或反过来），模型会在序列开头看到一个从未在训练中出现的偏移，输出质量下降且很难定位。
2. **不要用 eos 顶替 pad**。若确需复用，必须在 loss mask 与 attention mask 里把该位置排除；否则模型会学到「在任意位置输出结束符」。
3. **新增 special token 后必须 resize embedding**，并让新增行参与训练。

### 5.4 Chat template 构造实例

以 ChatML 风格为例，一条多轮样本渲染出来是：

```
<|im_start|>system
你是企业客服助手，只依据给定资料回答。<|im_end|>
<|im_start|>user
我的订单怎么还没到？<|im_end|>
<|im_start|>assistant
您好，请提供订单号，我帮您查询。<|im_end|>
```

生成 `answer_mask` 有两条路。**优先用模板自带的生成标记**（要求模板里写有 `{% generation %}` / `{% endgeneration %}` 块）：

```python
def build_example_with_template_mask(tokenizer, messages):
    enc = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,   # 训练样本是完整对话，不加生成提示
        return_dict=True,
        return_assistant_tokens_mask=True,
    )
    input_ids = enc["input_ids"]              # list[int]
    answer_mask = enc["assistant_masks"]      # list[int]，1 表示该 token 属于 assistant 回复
    return input_ids, answer_mask
```

**模板没有生成标记时，用逐轮前缀法兜底**。它的正确性依赖「渲染是前缀扩展的」这一性质，所以必须显式校验：

```python
def build_example_by_prefix(tokenizer, messages):
    ids, mask = [], []
    for i, msg in enumerate(messages):
        prefix = tokenizer.apply_chat_template(
            messages[:i], tokenize=True, add_generation_prompt=True
        )
        upto = tokenizer.apply_chat_template(
            messages[:i + 1], tokenize=True, add_generation_prompt=False
        )
        if upto[:len(prefix)] != prefix:
            raise ValueError(
                "chat template 不是前缀扩展的，逐轮掩码不可靠；"
                "请改用带 {% generation %} 标记的模板或手工构造掩码"
            )
        new = upto[len(prefix):]
        ids.extend(new)
        mask.extend([1] * len(new) if msg["role"] == "assistant" else [0] * len(new))
    return ids, mask
```

**推理时必须 `add_generation_prompt=True`**。训练用 `False`（样本已含完整回答）、推理用 `True`（末尾补上 assistant 起始标记）是标准做法；如果训练时漏加生成提示、推理时加上，模型在生成起点处会处于训练分布之外。

---

## 6. 业务实战：客服问答里的 token 决策

**【教学模拟案例】以下数字为示例口径，用于演示方法，非真实实测。**

| 决策点 | 做法 | 影响 |
| --- | --- | --- |
| 低置信度拒答 | 序列平均 logprob 低于阈值则转人工，阈值用验证集标定 | 减少幻觉投诉；阈值必须用业务坏例集标定，不能拍脑袋 |
| 长度控制 | 设定 `max_new_tokens` 并在提示词里约束条数 | 直接决定推理延迟与 token 成本 |
| 禁止复述问题 | SFT 模板与数据里不出现「让我重复一下您的问题」这类句式 | 减少无效输出 token，同时避免模型学到复述习惯 |
| 数字与单号 | 用固定分隔符包裹单号，避免与正文粘连 | 提升单号识别与抽取的稳定性 |
| 多轮上下文 | 超长会话做摘要压缩，只保留最近若干轮 + 结构化槽位 | 控制 KV Cache 显存与首字延迟 |

**一个教学模拟案例**：某次抽检发现模型把订单号读错一位。排查时先确认三件事——用真实分词器打印该单号的 token 切分、检查 SFT 数据中带单号样本的格式是否统一、确认推理时的 chat template 与训练一致。定位到原因是数据层缺少统一分隔符的样本，且切分方式与训练时看到的格式不一致。

处置顺序是：**先在数据层解决**（统一单号格式、补充带分隔符的样本、评测集加正则校验），再考虑是否需要动优化。分词与数据格式属于「输入表示」问题，RL 只能在模型已有的表示能力上重新分配概率，**可以部分缓解但不经济**——用策略优化去补一个数据格式缺口，成本远高于补数据，而且会把奖励信号消耗在无关方向上。

---

## 7. 常见坑与排障清单

| # | 现象 | 根因 | 处置 |
| --- | --- | --- | --- |
| 1 | SFT 后模型爱复述用户问题 | loss 没 mask prompt | 加 `answer_mask`，只算回答部分 |
| 2 | loss 数值异常小 | 除以了 $B\times L$ 而非有效 token 数 | 用 `valid.sum()` 作分母 |
| 3 | 概率比出现 nan / inf | 在 fp16 下对概率直接相除，低概率下溢为 0 | `log_softmax(logits.float())` + log 空间相减后 exp |
| 4 | logprob 差值精度不足、clip 比例异常 | bf16 尾数位太少，差值被量化噪声淹没 | 取 logprob 与算概率比前升到 fp32 |
| 5 | top_p 生效但候选集明显偏小 | 判据写成 `cum <= top_p`，漏掉跨阈值 token | 改用 `cum - p_i < top_p`，或直接用 `TopPLogitsWarper` |
| 6 | 生成重复循环 | 低温度 + 无重复惩罚，或长输出缺结束符 | 加 `repetition_penalty`，检查结束符是否被截断 |
| 7 | 中文 token 数估算偏差大 | 按「1 字 = 1 token」估 | 用真实分词器跑业务语料出分位数表 |
| 8 | 长会话显存暴涨 | KV Cache 随长度线性增长，logits 张量更大 | 摘要压缩 + 限制上下文窗口 + 分块算损失 |
| 9 | 训练与推理表现不一致 | chat template 不一致、生成提示漏加、teacher forcing 暴露偏差 | 训练与推理共用同一个渲染函数；加自生成样本回放 |
| 10 | 掩码算错但训练不报错 | 只 mask padding、没 mask prompt | 概率比与 KL 统计只覆盖回答位；单元测试覆盖三种位置 |

---

## 8. 实战任务与验收标准

| 级别 | 任务 | 验收标准 |
| --- | --- | --- |
| 必做 | 在 `code/common.py` 中实现 `sequence_logprob`，对同一条含 prompt、回答、padding 的序列验证：logp 全为非正、prompt 位与 padding 位为 0 | 单元测试通过；能解释为何要 `.float()` |
| 必做 | 对一批业务语料出 token 长度分布表（P50 / P95 / P99） | 给出分位数与据此设定的 `max_new_tokens` |
| 进阶 | 用高、低温度各生成一批候选，统计重复率与事实一致性 | 提交对比表，说明造候选与线上服务为何配置不同 |
| 进阶 | 用 `TopPLogitsWarper` 与手写实现跑同一批 logits，比对保留集合 | 两者保留集合完全一致 |
| 挑战 | 定位并修复一个由分词或模板导致的数字 / 单号错误 | 提交最小复现、数据修复方案与评测用例 |

**交付物**：`code/common.py` 中的 `sequence_logprob` / `masked_mean`，以及 `token_dist.md`（分布表与成本估算），供第 03、06、16 篇调用。

---

## 9. 小结与自检题

**小结**

1. 模型每步输出的是词表上的概率分布；自回归就是反复采样并把结果拼回输入。
2. SFT 的 loss 必须只算回答部分，分母是有效回答 token 数，不是 $B\times L$。
3. logprob 是 SFT、策略优化、线上拒答三处共用的中间量，一律 log 空间加 fp32。
4. fp16 下下溢的是概率 $p=\exp(\log p)$，不是 logprob；bf16 的问题是差值精度，不是范围。
5. top_p 必须保留跨阈值的那一个 token，判据是 `cumsum - p_i < top_p`。
6. 解码参数按场景分套：造候选高温、线上低温、推理给足长度预算。
7. 分词与模板层面的问题要在数据层解决；RL 可以部分缓解，但不经济。

**自检题**

1. 写出 $P(y)=\prod_t P(y_t\mid x,y_{<t})$，并说明 teacher forcing 为什么会造成训练与推理分布差异。
   > 要点：训练时前缀是标准答案，推理时前缀是模型自己的输出，误差会逐步累积；用自生成样本回放或在线策略采样缓解。
2. SFT loss 里把 prompt 也算进去，模型会出现什么行为？
   > 要点：学会复述或续写用户问题，指令跟随变差，回答部分的梯度被 prompt 部分稀释。
3. 为什么概率比要写成 `exp(logp_new - logp_old)` 而不是 `p_new / p_old`？
   > 要点：数值稳定。低概率 token 的概率在 fp16 下会下溢为 0，直接相除得到 nan；log 空间相减再 exp 规避了除零。
4. 客服场景把 temperature 设成 0.9 会有什么后果？
   > 要点：同类问题答案不稳定，事实型回答出现随机编造，无法做回归测试与质检。
5. 长思维链任务为什么要按 P95 而不是平均长度做显存预算？
   > 要点：KV Cache 与 token 成本随长度线性增长，长尾请求会打穿显存与延迟预算；logits 张量同样按 $B\times L\times V$ 增长。
6. 为什么 `keep = cumsum <= top_p` 是错的？
   > 要点：它漏掉跨过阈值的那一个 token，保留集合的累积质量始终小于 top_p；第一个 token 概率已超过阈值时保留数为 0，只能靠强制保留首位兜底。正确判据是 `cumsum - p_i < top_p`。
7. 为什么只 mask padding 不 mask prompt 会出问题？
   > 要点：prompt 位置不是动作，不应进概率比与 KL 统计；否则 $\rho_t$ 在这些位置无意义，并把 KL 整体抬高，触发误早停。

---

## 10. 参考资料

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — 自注意力与自回归解码的基础结构，KV Cache 的来源。
- [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) — BPE 引入 NLP 的原始论文，本篇 5.1 节合并过程的出处。
- [Language Models are Unsupervised Multitask Learners (GPT-2)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) — 字节级 BPE 与预分词正则的出处，解释 5.2 节的「无 OOV」与数字切分现象。
- [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) — 核采样（top_p）的原始论文，给出「保留累积概率达到阈值的最小集合」的定义。
- [Hugging Face Transformers — Generation strategies](https://huggingface.co/docs/transformers/generation_strategies) — 解码参数与 logits processor 的官方说明。
- [Hugging Face Transformers — Chat templates](https://huggingface.co/docs/transformers/chat_templates) — `apply_chat_template`、`return_assistant_tokens_mask` 与生成标记的官方文档。
- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) — KV Cache 的分页管理，用于理解长上下文显存压力的工程解法。
- [PyTorch — torch.nn.functional.log_softmax](https://pytorch.org/docs/stable/generated/torch.nn.functional.log_softmax.html) — 数值稳定实现的官方定义，核对 4.3 节关于 log 域不下溢的结论。
