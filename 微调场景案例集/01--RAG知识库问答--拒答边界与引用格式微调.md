# 案例 01 · RAG 知识库问答：拒答边界与引用格式微调

> 一句话场景：**企业知识库问答已经上了 RAG，检索没问题，但模型「没证据也敢答、引用了却张冠李戴」——用 LoRA SFT 把「无依据拒答 + 逐句规范引用」这套行为模式固化进权重。**
> 本案例是《什么时候做lora微调》决策链分水岭的最佳教具：**知识用 RAG，行为模式用 LoRA**，两者在同一个系统里各司其职。

---

## 1. 业务背景与痛点

某制造企业的内部制度问答助手（覆盖考勤、报销、采购、安全生产等制度），架构为标准 RAG：混合检索（BM25 + 向量）→ Reranker → top-k=5 片段注入 Prompt → Qwen3-8B 生成回答。

上线后的 Bad Case 集中在三类：

| # | Bad Case | 示例 |
| --- | --- | --- |
| 1 | 无证据编造 | 检索没有命中「陪产假天数」，模型凭预训练印象回答「15 天」，实际是另一地方法规的数字 |
| 2 | 引用张冠李戴 | 回答内容来自片段 [3]，却标注成 [1]，或引用的片段根本不支持该结论 |
| 3 | 引用格式不稳定 | 有时 `[1]`、有时「（来源：片段1）」、有时完全不标，前端无法解析做高亮跳转 |

团队已在 System Prompt 里写了「必须依据片段回答、逐句引用、否则拒答」并加了 few-shot。**简单问题有效，但检索片段变长、噪声变多、问题稍复杂时就不稳定**——这正是「任务模式不稳定」的信号。

## 2. 决策链判定

按《什么时候做lora微调》的决策链走一遍：

| 步骤 | 判定 |
| --- | --- |
| ① 根因归类 | 不是知识缺失（知识由 RAG 供给且检索质量已达标），而是**使用证据的行为模式不稳定** → 属于「任务模式」类 |
| ② 前端手段是否到位 | Prompt + few-shot 已做，有 Baseline（引用准确率、拒答率的现状数字）和 Bad Case 集 |
| ③ 是否简单格式问题 | 不是。引用格式只是表层，核心是「什么时候该拒答、哪句话对应哪条证据」的判断能力 |
| ④ 对应五类真需求 | **规则内化**：把「无依据不回答、逐句标注引用」这套规范内化进权重，让 Prompt 变短变稳 |

**结论：该训。** 训的是行为模式，知识仍然 100% 由 RAG 负责——微调数据里不背制度条文，只学「怎么用证据」。

## 3. 模型与工具选型

| 项 | 选择 | 理由 |
| --- | --- | --- |
| 基座 | Qwen/Qwen3-8B（Instruct） | 中文业务首选、Apache 2.0、已具备对话与指令遵循能力，几千条数据即可收敛（《哪些模型》第 2/3 节） |
| 训练 | ms-swift 4.7.0.dev0，`swift sft` + LoRA | 单卡 24GB 级可跑（官方 Qwen3-8B LoRA 示例约 22GB） |
| 部署 | `swift export --merge_lora` + vLLM | 单业务独占，合并后零额外推理开销 |

## 4. 数据工程

### 4.1 格式与样例

ShareGPT 消息格式，存为本地 `rag_citation_train.jsonl`。System 固定为引用规范，User 携带检索片段，Assistant 是带引用的标准回答：

```json
{"messages": [
  {"role": "system", "content": "你是企业制度问答助手。只能依据给定片段回答，每个关键结论后用[编号]标注引用；片段不足以回答时，只回答：根据现有资料无法回答该问题。"},
  {"role": "user", "content": "资料片段：\n[1] 《考勤管理制度》第12条：员工每年可享受带薪年假5-15天，按工龄核定。\n[2] 《考勤管理制度》第18条：员工申请事假须提前1个工作日提交审批。\n问题：事假需要提前几天申请？"},
  {"role": "assistant", "content": "根据《考勤管理制度》第18条，员工申请事假须提前1个工作日提交审批[2]。"}
]}
```

负样本（证据不足 → 拒答），这是本案例的灵魂：

```json
{"messages": [
  {"role": "system", "content": "你是企业制度问答助手。只能依据给定片段回答，每个关键结论后用[编号]标注引用；片段不足以回答时，只回答：根据现有资料无法回答该问题。"},
  {"role": "user", "content": "资料片段：\n[1] 《考勤管理制度》第12条：员工每年可享受带薪年假5-15天，按工龄核定。\n问题：陪产假有多少天？"},
  {"role": "assistant", "content": "根据现有资料无法回答该问题。"}
]}
```

边界样本（片段只够回答一半，回答已知部分并指出缺口）与干扰样本（片段含相似但不适用条款，如「分公司特殊规定」）也要覆盖。

### 4.2 数量与构造方法

| 项 | 建议 |
| --- | --- |
| 规模 | 1,000–5,000 条起步（《哪些模型》口径：垂类 SFT 少而精即可见效） |
| 配比（示例口径） | 正样本 : 拒答负样本 : 边界/干扰样本 ≈ 6 : 2 : 2，按线上 Bad Case 分布调 |
| 构造 | **必须用真实检索器产出的片段**（含噪声、含不相关片段）构造输入，回答由旗舰模型生成初稿 → 规则校验（引用编号是否出现、是否越界、拒答样本不得含引用）→ 人工抽检 |
| 防遗忘 | 混入 5%~15% 通用指令数据（如 `AI-ModelScope/alpaca-gpt4-data-zh#500`） |
| 纪律 | 坏例回归集永久不进训练集；训练/推理 System 与模板严格一致 |

> 关键提醒：如果只用「黄金片段」构造数据，模型上线后面对真实噪声检索结果仍然不会拒答——**训练分布必须对齐线上检索分布**。

### 4.3 数据校验脚本（训练前必跑）

构造完 `rag_citation_train.jsonl` 后，先用规则脚本把「引用编号越界、拒答样本带引用、非拒答样本零引用」三类脏数据拦下来：

```python
import json
import re
from pathlib import Path

REFUSAL = '根据现有资料无法回答该问题'


def check_file(path):
    errors = []
    for i, line in enumerate(Path(path).read_text(encoding='utf-8').splitlines(), 1):
        row = json.loads(line)
        msgs = row['messages']
        user, assistant = msgs[-2]['content'], msgs[-1]['content']
        n_chunks = len(re.findall(r'^\[\d+\]', user, re.M))   # user 里的片段数
        cited = {int(n) for n in re.findall(r'\[(\d+)\]', assistant)}
        if REFUSAL in assistant and cited:
            errors.append((i, '拒答样本不应包含引用'))
        if REFUSAL not in assistant:
            if not cited:
                errors.append((i, '非拒答样本必须至少引用一条片段'))
            elif max(cited) > n_chunks:
                errors.append((i, f'引用越界: 共{n_chunks}条片段, 引用了{sorted(cited)}'))
    return errors


if __name__ == '__main__':
    for lineno, msg in check_file('data/rag_citation_train.jsonl'):
        print(f'line {lineno}: {msg}')
```

注意：`n_chunks` 只能校验「编号是否越界」，校验不了「引用是否支持断言」——后者仍需强模型复核或人工抽检（见第 6 节）。

## 5. ms-swift 训练命令

命令骨架来源：[ms-swift/examples/train/lora_sft.sh](../ms-swift/examples/train/lora_sft.sh)，替换为本场景数据与统一超参口径：

```bash
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen3-8B \
    --tuner_type lora \
    --dataset data/rag_citation_train.jsonl \
              'AI-ModelScope/alpaca-gpt4-data-zh#500' \
    --torch_dtype bfloat16 \
    --num_train_epochs 2 \
    --per_device_train_batch_size 1 \
    --learning_rate 1e-4 \
    --lora_rank 16 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --gradient_accumulation_steps 16 \
    --max_length 4096 \
    --save_steps 50 \
    --warmup_ratio 0.05 \
    --output_dir output
```

逐参数要点：
- `--dataset data/rag_citation_train.jsonl`：v4.7 直接给本地 jsonl 路径即可，无需注册 dataset_info.json；后面跟通用数据防遗忘。
- `--max_length 4096`：必须覆盖「5 条片段 + 问题 + 回答」的真实长度，截断会把证据截没。
- `--lora_rank 16 --lora_alpha 32 --target_modules all-linear`：统一口径起步（alpha=2r，覆盖 attention+MLP 全部线性层）。
- `--per_device_train_batch_size 1 --gradient_accumulation_steps 16`：显存有限时用梯度累积模拟大 batch——单卡每次前反向只算 1 条，累积 16 步的梯度再更新一次权重，等效 batch = 1 × 16。
- `--warmup_ratio 0.05`：前 5% 步数线性预热（0.03~0.1 内按训练步数微调）；`lr_scheduler_type` 与 `weight_decay` 未显式传，用 ms-swift 默认值 `cosine` 余弦退火与 `0.1`（[trainers/arguments.py:146-148](../ms-swift/swift/trainers/arguments.py#L146-L148)），LoRA 场景一般不动。
- 训练后冒烟：`swift infer --adapters output/vx-xxx/checkpoint-xxx --stream true`（命令骨架见《ms-swift实战》5.4 节）。

### 5.2 源码透视：这条命令在 ms-swift 里对应什么

**① 子命令路由**：`swift sft` 并不是独立二进制，而是被路由到 `swift.cli.sft` 模块。来源 [ms-swift/swift/cli/main.py:14-27](../ms-swift/swift/cli/main.py#L14)：

```python
ROUTE_MAPPING: Dict[str, str] = {
    'pt': 'swift.cli.pt',
    'sft': 'swift.cli.sft',
    'infer': 'swift.cli.infer',
    'merge-lora': 'swift.cli.merge_lora',
    'web-ui': 'swift.cli.web_ui',
    'deploy': 'swift.cli.deploy',
    'rollout': 'swift.cli.rollout',
    'rlhf': 'swift.cli.rlhf',
    'sample': 'swift.cli.sample',
    'export': 'swift.cli.export',
    'eval': 'swift.cli.eval',
    'app': 'swift.cli.app',
}
```

**② LoRA 参数定义与默认值**：来源 [ms-swift/swift/arguments/tuner_args.py:126-140](../ms-swift/swift/arguments/tuner_args.py#L126)：

```python
# tuners
target_modules: List[str] = field(default_factory=lambda: ['all-linear'])
target_regex: Optional[str] = None
target_parameters: Optional[List[str]] = None
modules_to_save: List[str] = field(default_factory=list)

# lora
lora_rank: int = 8
lora_alpha: float = 32.0
lora_dropout: float = 0.05
lora_bias: Literal['none', 'all'] = 'none'
lora_dtype: Literal['float16', 'bfloat16', 'float32', None] = None
use_rslora: bool = False
use_dora: bool = False
```

三个值得记住的细节：
- `target_modules` **默认就是 `all-linear`**，不用手写 `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`；想只挂部分层时用 `--target_modules` 显式覆盖，或用 `--target_regex` 正则选择。
- 默认 `lora_rank=8 / lora_alpha=32` 是「跑通演示」口径，本案例按统一超参表提到 `16/32`；`lora_dropout` 默认 0.05。LoRA 参数量演算（单层 4096×4096 线性层举例）：原矩阵约 1677 万参数，r=8 时 `4096×8 + 8×4096 ≈ 6.55 万`，约为原矩阵的 0.4%——r 越大可训练参数越多、表达能力越强，但收益递减，起步 8~16、按评估结果上调。
- `use_rslora`（rank-stabilized LoRA）与 `use_dora`（方向/幅度分解）是开关参数，先跑标准 LoRA 基线再对比变体。

**③ 本地数据集解析规则**：来源 [ms-swift/swift/arguments/base_args/data_args.py:16-26](../ms-swift/swift/arguments/base_args/data_args.py#L16)（docstring 原文）：

```text
Format for each dataset: 'dataset_id_or_path:subset#count'. Both subset and count are optional.
- Sampling Count: By default, the full dataset is used. Use '#count' to sample...
- Local datasets: Supports formats like jsonl, csv, json, and folders.
```

配套要点：
- `--split_dataset_ratio` **当前版本默认 0**（docstring 注明 `ms-swift<3.6` 时默认 0.01），意味着不显式设置就没有验证集。本案例建议追加 `--split_dataset_ratio 0.01` 或用 `--val_dataset` 单独指定。
- 已有数据若不是 messages 格式，可用 `--columns` 做列名映射（`data_args.py:57-58`：`Example: '{"text1": "query", "text2": "response"}'`），不必先离线转换。
- 调试脏数据时加 `--strict true`（`data_args.py:59-60`），让问题行直接报错而不是被静默丢弃。

**④ 「loss 只算回答部分」的可视化证据**：ms-swift 官方文档把编码后的 `input_ids` 和 `labels` 直接打印了出来（[Agent-support.md](../ms-swift/docs/source_en/Instruction/Agent-support.md) Sample One）：prompt、user 问题、tool_response 位置的 labels 全是 `[-100 * N]`（不计算 loss），只有 assistant 输出段保留真实 token id。本案例的 RAG 数据走同一套机制——**检索片段在 user 消息里，天然不参与 loss**，模型只学「怎么回答」。

## 6. 评测与门禁：从训练监控到放行

### 6.1 训练时监控（本场景读法）

| 监控项 | 本场景读法 |
| --- | --- |
| 训练 Loss | 缓慢下降、2~3 epoch 内收敛为正常；**骤降到趋近 0 是背模板信号**（对应第 9 节坑 5），此时按引用/拒答指标早停选点 |
| 验证 Loss | 本案例第 5.2③ 节提醒过默认没有验证集，需显式开（`--split_dataset_ratio` 按数据量取 0.01~0.05，或 `--val_dataset` 单独指定）。**验证集必须含拒答负样本与边界样本**，纯正例的 val loss 没有鉴别力；看 log 刻度——log 是单调函数，只改刻度不改大小关系，拐点位置不变 |
| Gradient Norm | 本场景高发源是**超长输入**：检索片段超长导致某 batch 异常，先查 `max_length` 截断策略；偶发尖峰回落可接受，持续飙升或 NaN 才报警 |
| 困惑度 PPL | PPL = exp(平均 loss)，与验证 Loss 是同一信息的两种刻度；SFT 场景盯 val loss 即可，GRPO 场景才单独看 `training_ppl`（案例 04） |
| KL 散度 | SFT+LoRA 没有显式 KL 约束，本场景不适用；「分布漂移」由 6.2 的 G7 通用能力护栏替代监控 |
| 选点 | **按任务指标选点，不按 val loss 最低点**：对每个 checkpoint 批量推理（checkpoint 自带 args.json），再跑 6.2 的评测脚本画「checkpoint → 引用准确率」曲线 |

checkpoint 批量评测命令（`--val_dataset` 推理并保存结果，官方文档 [Inference-and-deployment.md:92-100](../ms-swift/docs/source/Instruction/Inference-and-deployment.md#L92-L100)）：

```bash
for ckpt in output/vx-xxx/checkpoint-*; do
  swift infer --model Qwen/Qwen3-8B --adapters "$ckpt" \
      --val_dataset data/rag_citation_test.jsonl \
      --result_path "preds/$(basename $ckpt).jsonl"
done
```

### 6.2 三层评测

**通用能力层（防遗忘，对应 G7）**：本场景的退化风险是**过度拒答**——侧重 IFEval + 通用对话指令集，并把「有证据也拒答」的误拒率作为本场景专属护栏同步监控。命令（通用基准统一入口，vLLM 加速评测；LoRA 不用先合并，`--adapters` 直接评，[eval_args.py:15](../ms-swift/swift/arguments/eval_args.py#L15)）：

```bash
CUDA_VISIBLE_DEVICES=0 swift eval \
    --model Qwen/Qwen3-8B --adapters output/vx-xxx/checkpoint-xxx \
    --eval_backend OpenCompass --infer_backend vllm \
    --eval_dataset gsm8k --eval_limit 100
```

`--eval_limit 100` 是抽样：100 题上 1pp 差异在噪声内，G7 判定要加题量。

**业务能力层（对应 G8 与业务门禁）**：三个集合分开测——有证据集（测引用正确与误拒）、无证据集（测拒答与幻觉，用真实检索器噪声构造）、边界集（部分可答）。引用准确率的计算 = 程序初筛（编号存在/未越界，4.3 节脚本同款）+ 人工复核「引用片段是否支持该句断言」，**不能只看格式合法**；人工抽检双人背靠背打分、一致率 ≥80% 才可信。

**专项能力层（对应 G1 与任务指标）**：

| 指标 | 计算与比对规则（必须声明） |
| --- | --- |
| 引用准确率 | 逐句断言级：引用的 `[n]` 必须真实支持所在句断言 |
| 拒答正确率 / 误拒率 | 无证据集上正确拒答比例；有证据集上误拒比例——两者分开报 |
| 幻觉率 | 有/无证据两集合上编造内容的比例 |
| 引用格式合规率 | 前端正则可解析比例，对齐 G1 ≥98% |

### 6.3 前后对比与放行

对比协议五步：同集（四份独立测试集不因模型换题）、同参（同模板/温度 0/同 max_tokens）、四问（G7 退化 ≤1pp？业务显著提升？G1 ≥98%？G5 坏例 100% 不复发？）、稳定性（同集跑 3 次，准确率波动 >2pp 先查配置再下结论）、成本（`InferStats` 统计 Base 与 FT 的 token 差值，[metrics/utils.py:59-70](../ms-swift/swift/metrics/utils.py#L59-L70)）。

**Base vs FT 对比表（教学模拟数字，写简历须替换为实测）**：

| 维度 | Base | FT | Δ | 判定 |
| --- | --- | --- | --- | --- |
| 引用准确率 | 70% | 93% | +23pp | 显著提升 ✅ |
| 无证据幻觉率 | 35% | 6% | −29pp | 显著提升 ✅ |
| 有证据误拒率 | 2% | 3% | +1pp | 可接受（≤自设阈值 5%）✅ |
| 通用指令遵循 | A | A−0.5 | −0.5pp | G7 通过 ✅ |
| 平均输出 token | 210 | 230（多出的引用标记） | +9.5% | 成本换可信度，报给业务方 |

放行规则：G1 格式合规 ≥98%、G5 坏例回归 100% 不复发、G7 下降 ≤1pp、G8 成本不劣化，四门全过才放量；误拒率超过自设阈值时回查负样本配比（第 9 节坑 2）。所有数值目标为教学项目默认值，需按业务重新标定；门禁完整口径见 `RLHF后训练实战--课程学习资料与实战手册/_修编基准.md`。

## 7. 部署：vLLM 链路、参数与容量估算

### 7.1 部署链路与命令

**链路 A（单业务独占，默认）**：合并后部署，RAG 服务照常注入检索片段，检索链路零改动：

```bash
# 1. 合并（merge_lora 后目录即完整模型，含 tokenizer 与 config）
swift export \
    --adapters output/vx-xxx/checkpoint-xxx \
    --merge_lora true \
    --output_dir output/merged

# 2. vLLM 部署（骨架来源：examples/deploy/vllm.sh）
CUDA_VISIBLE_DEVICES=0 swift deploy \
    --model output/merged \
    --infer_backend vllm \
    --served_model_name my-rag-model
```

**链路 B（多部门口径不同时）**：财务/人事各有拒答口径与引用模板，保留各自 Adapter 用 Multi-LoRA 共享基座（[examples/deploy/lora/server.sh](../ms-swift/examples/deploy/lora/server.sh) 全文）：

```bash
CUDA_VISIBLE_DEVICES=0 swift deploy \
    --host 0.0.0.0 --port 8000 \
    --adapters lora1=swift/test_lora lora2=swift/test_lora2 \
    --infer_backend vllm
```

客户端按 `model` 名切换 Adapter（`engine.models` 返回 `[基座, lora1, lora2]`）。路由原理：`DeployArguments._init_adapters` 解析 `lora1=path`（[deploy_args.py:59-74](../ms-swift/swift/arguments/deploy_args.py#L59-L74)），每个请求经 `_add_adapter` 换成 vLLM 的 `LoRARequest` 按请求路由（[vllm_engine.py:452-473](../ms-swift/swift/infer_engine/vllm_engine.py#L452-L473)）——基座只加载一份。**最大坑**：`vllm_max_lora_rank` 默认 16（[args_mixin.py:46](../ms-swift/swift/rlhf_trainers/args_mixin.py#L46)），训练 rank >16 必须显式 `--vllm_max_lora_rank` 对齐，否则部署失败。

服务默认监听 `0.0.0.0:8000`（[deploy_args.py:37-38](../ms-swift/swift/arguments/deploy_args.py#L37-L38)），OpenAI 兼容接口；业务系统把 OpenAI SDK 的 `base_url` 指到 `http://<host>:8000/v1` 即完成替换。`swift deploy` 默认开启 vLLM 异步引擎（[deploy_args.py:52-56](../ms-swift/swift/arguments/deploy_args.py#L52-L56)），并发请求无需手动配置。

### 7.2 本场景关键参数与原理速览

vLLM 不换权重、只改同一组权重的执行方式——换引擎不用重训，但要重测性能。机制 → 指标 → 参数对照（全部机制一览）：

| 机制 | 消灭的浪费 | 直接受益指标 | ms-swift 参数 |
| --- | --- | --- | --- |
| PagedAttention | KV 预留与碎片 | 并发上限、吞吐 | 自动生效 |
| FlashAttention | 整块注意力矩阵的显存与访存浪费 | 长序列吞吐、显存 | 后端内核自动生效（分块计算，不整块落显存） |
| 连续批处理 | 批次内互相等待 | 吞吐、QPS | `--vllm_max_num_seqs` |
| Chunked prefill | 长 prefill 阻塞 decode | TTFT、ITL 抖动 | `--vllm_engine_kwargs` 传 `max_num_batched_tokens` |
| 前缀缓存 APC | 重复前缀的 prefill | TTFT | `--vllm_enable_prefix_caching` |
| CUDA Graph | kernel 下发开销 | TPOT | `--vllm_enforce_eager`（反向开关） |
| 异步引擎 | 网络/调度空等 | 并发下的有效吞吐 | 部署默认开启 |
| TP/PP/DP | 单卡装不下/产能不足 | 可部署性、总产能 | `--vllm_tensor_parallel_size` 等 |
| 量化 | 权重字节过多 | TPOT、并发、成本 | 第 6 章导出（本案例可选） |
| 投机采样 | decode 串行等待 | TPOT | `--vllm_speculative_config` |

**本场景最深相关的两个机制**：

- **前缀缓存（APC）**：系统提示 + 引用格式模板是每请求共享的固定长前缀，开缓存后只有第一个请求做整段 prefill，后续请求复用 KV 块跳过共享部分。两个要点：前缀必须**逐 token 一致**（模板里塞时间戳/随机 ID 缓存即失效）；复用以块为粒度，末尾不满一块的部分仍重算。
- **Chunked prefill + 长上下文**：RAG 的 prompt 是「长检索片段 + 问题」，prefill 计算量大（TTFT 大头），且一次性 prefill 会卡住同批正在 decode 的请求（表现为 ITL 抖动）。decode 优先 + 长 prefill 切块是默认策略；每步 token 预算 `max_num_batched_tokens` 调小 decode 更顺滑、调大长 prompt 首 token 更快（经 `--vllm_engine_kwargs '{"max_num_batched_tokens": 8192}'` 传入）。

**核心调优参数表**（默认值引自 [args_mixin.py:37-56](../ms-swift/swift/rlhf_trainers/args_mixin.py#L37-L56)；`vllm_` 前缀由 `get_vllm_engine_kwargs()` 剥掉后传给引擎）：

| CLI 参数 | 默认 | 什么时候动它 |
| --- | --- | --- |
| `--vllm_gpu_memory_utilization` | 0.9 | 同卡还跑别的进程要调低；OOM 时先确认不是被挤占 |
| `--vllm_max_model_len` | None（读模型 config） | **本场景必调**：按线上 P95「prompt + 检索片段」长度收紧，与训练侧 `max_length` 同一条纪律的两端；过长撑爆 KV cache |
| `--vllm_max_num_seqs` | 256 | 单批最大并发序列数；显存紧调小，显存富余调大 |
| `--vllm_tensor_parallel_size` | 1 | 单卡放不下时上 TP；有卡间通信开销，能单卡就别 TP |
| `--vllm_pipeline_parallel_size` | 1 | 跨节点流水线并行，单机一般用不到 |
| `--vllm_enforce_eager` | False | True 关闭 CUDA Graph，省显存、慢一些；OOM 兜底手段 |
| `--vllm_enable_prefix_caching` | None | **本场景建议开**：复用系统提示与引用模板前缀，降首 token 延迟 |
| `--vllm_limit_mm_per_prompt` | None | 多模态限制单请求图片数（案例 05 用） |
| `--vllm_max_lora_rank` | 16 | Multi-LoRA 时必须 ≥ 训练 `lora_rank`（7.1 已讲） |
| `--vllm_quantization` | None | 量化模型从 config 自动识别，一般不用手传 |
| `--vllm_speculative_config` | None | 投机采样配置（JSON），进阶提速手段 |
| `--vllm_engine_kwargs` | None | 兜底通道：任何未封装的 vLLM 引擎参数以 JSON 透传 |

**OOM 处置顺序（官方口径，[Inference-and-deployment.md:116](../ms-swift/docs/source/Instruction/Inference-and-deployment.md#L116)）**：降 `max_model_len` → 降 `max_num_seqs` → 查 `gpu_memory_utilization` → `enforce_eager true` → 上 TP 多卡。

### 7.3 压测与容量估算

**指标定义**（一个流式请求的时间轴）：

```text
发出请求 ──────── 收到第一个 token ──────────────────── 收到最后一个 token
        |<-- TTFT（首token时间） -->|<---- 逐token输出（解码） ---->|
        |<----------------------- E2E（端到端延迟） ---------------------->|
                          TPOT = (E2E − TTFT) / (输出token数 − 1)
```

- TTFT：排队 + prefill 整段 prompt 的时间，**prompt 越长越大**——本场景长检索上下文的 TTFT 与短问答完全不是一个量级；
- TPOT：每 token 平均间隔，约 50ms（20 tok/s）阅读体验就够；
- E2E = TTFT + 输出 token 数 × TPOT，报表看 P50/P99 不看均值（均值掩盖长尾）。

服务级指标：并发（in-flight）是你施加的压力；QPS 是每秒**完成**的请求数（不是并发数）；输出吞吐是随并发变化的曲线。三者由 Little 定律绑定：

```text
并发 ≈ QPS × 平均E2E延迟(秒)        所需输出吞吐(tok/s) = 目标QPS × 平均输出token数
```

**压测五步**（脚本 [scripts/vllm_bench.py](scripts/vllm_bench.py)，依赖仅 openai）：① 环境隔离（只压测试环境、客户端服务端分机）；② 两组 prompt 对齐线上分布——短输入（P50 长度）+ 长输入（P95 长度，即「问题 + 全部检索片段」真实拼接），长度用 tokenizer 数 token；③ 固定输出侧变量（`--max-tokens`、温度 0）；④ 档位 1,2,4,8,16,32,64 翻倍扫，每档请求数 ≥ 4×并发且 ≥32，先热身再计量；⑤ 交叉验证服务端日志（`swift deploy` 默认每 20 秒打印 tokens/s，[deploy_args.py:30-31](../ms-swift/swift/arguments/deploy_args.py#L30-L31)）与客户端吞吐同量级。

**业界工具对照**：vLLM 官方 `benchmark_serving.py` / `vllm bench serve`（随 vLLM 源码分发）与 Locust（通用 HTTP 压测，可压 OpenAI 兼容接口）也能完成同样扫描；本案例集统一用 [scripts/vllm_bench.py](scripts/vllm_bench.py) 自足（依赖仅 openai，不要求 vLLM 源码环境），三方数字可互相对照。

```bash
python scripts/vllm_bench.py --model my-rag-model --prompt-file prompts_p95.txt \
    --concurrency 1,4,8,16 --num-requests 64 --max-tokens 256
```

**读表找饱和点**（教学演算示意；表内数字按平均输出约 60 token 构造，可自行验算「吞吐 ≈ QPS × 平均输出」「平均 E2E ≈ 并发 / QPS」）：

| 并发 | QPS | 输出tok/s | TTFT P50 | TPOT P50 | E2E P99 | 失败 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.8 | 50 | 0.20s | 16ms | 5.1s | 0 |
| 8 | 5.1 | 305 | 0.25s | 22ms | 9.0s | 0 |
| 16 | 7.6 | 457 | 0.30s | 30ms | 16s | 0 |
| 32 | 8.1 | 488 | 0.45s | 58ms | 33s | 0 |
| 64 | 7.9 | 474 | 0.90s | 120ms | 70s | 3 |

读法：并发 1→16 吞吐近似线性涨（之前在「一遍权重读取只服务一个请求」的浪费区，加并发是赚的）；16→32 吞吐只涨约 7% 但 E2E P99 翻倍——**饱和点（knee）在 16 附近**，生产取饱和点前一档，并把 `max_num_seqs` 设到该量级；若业务要求 P99 ≤ 10s，本例容量只到并发 8 那一档——**容量由「满足延迟底线的档位」决定，不是最大吞吐档位**。

**调优闭环四步**（与压测五步配套）：① 建立基准（TTFT/TPOT/吞吐/显存占用）；② 定位瓶颈——计算瓶颈、显存带宽瓶颈、KV Cache 瓶颈还是请求调度瓶颈；③ 调参（量化 / 批与调度参数 / 前缀缓存 / 并行策略，对应 7.2 参数表逐行）；④ 重新压测，对比前后吞吐、时延、显存与稳定性。

**不压测时的粗估公式（立项选型用，教学演算，不用于承诺）**：

① 显存 → 理论并发（KV 口径）：`每token KV = 2(K和V) × 层数 × KV头数 × head_dim × 每元素字节数`，五个因子全部在模型 `config.json` 可查。Qwen3-8B（36 层、8 KV 头、head_dim 128、bf16）：`2 × 36 × 8 × 128 × 2 ≈ 147 KiB/token`；4096 token 请求 ≈ 590 MiB。40GB 卡 × 0.9 − 权重约 16GB − 激活/余量约 4GB → KV 可用约 16GB → **理论并发 ≈ 27 个长上下文请求**。这就是「RAG 长上下文并发被 KV 显存吃掉」的定量解释，也是 OOM 第一刀砍 `max_model_len` 的原因；启动日志会打印 KV 可容纳 token 总数，用它验证演算，并与 `max_num_seqs` 取较小值。（业界粗估口径：7B~8B 级每 token 约 128KB 量级，属快速心算；精确值用本公式按 config 算。显存总账 = 权重 + KV + 激活值 + CUDA 框架开销，本公式只算 KV 一项）

② 单流解码上限（带宽口径）：`单流 tok/s ≈ 显存带宽 / 权重字节数`。8B bf16 ≈ 16GB 权重、1500GB/s 卡 → 上限约 94 tok/s，实际按 3~6 折 ≈ 30~55 tok/s。

③ 长 prompt TTFT（prefill 算力口径）：`prefill FLOPs ≈ 2 × 参数量 × prompt token`。8B 模型、8192 token prompt → `2 × 8e9 × 8192 ≈ 1.3e14 FLOPs`；100 TFLOPS 有效算力下纯计算约 1.3s。**开前缀缓存省掉重复前缀的 prefill，收益就来自这里**。

④ 卡数合成：`卡数 = ceil(所需输出吞吐 / 单卡延迟底线档位吞吐)`，再按「并发 ≈ QPS × 平均 E2E」校验在飞数不超饱和点，最后留 20%~30% 冗余。卡数算出来离谱时，正确动作是回去调参/量化/降需求，而不是把粗估当采购单。

**四个最常见误读**：拿并发当 QPS；拿饱和吞吐当容量（P99 已不可接受）；拿均值当体验（生产 SLO 用 P95/P99）；拿通用 prompt 数字当业务数字（简历性能数字必须注明模型/卡型/输入输出长度/并发档位/是否量化五要素）。

### 7.4 上线检查清单（本场景）

1. 合并产物在目标引擎能加载（QLoRA 产物先合并再部署）；2. `max_model_len ≥` 线上 P95 输入长度 + 输出预算；3. 训练/推理 System 与模板严格一致；4. 开前缀缓存后确认模板无时间戳等变动前缀；5. 目标机器实测吞吐与 P99（7.3 节），压测数字才可写简历。

## 8. 微调与 RAG 工程的边界

| 问题 | 归谁管 |
| --- | --- |
| 检索不到相关制度（召回差） | RAG 工程：混合检索、Reranker、索引质量 |
| 片段里有答案但模型不用 / 乱引用 | **微调**（本案例） |
| 制度更新 | RAG 工程：重建索引，分钟级，不动权重 |
| 引用格式前端解析 | 工程约束（正则/Schema）+ 微调保证格式稳定 |
| 无证据时编造 | **微调**（拒答行为） |

**排障顺序纪律**：线上出问题先查召回，再查行为。召回差时开微调，等于让模型在垃圾输入上学拒答，越训越保守。

## 9. 常见坑与排障

| # | 现象 | 根因 | 处置 |
| --- | --- | --- | --- |
| 1 | 上线后仍不拒答 | 训练数据只用黄金片段，没见过噪声检索结果 | 用真实检索器产出构造训练输入 |
| 2 | 过度拒答，有证据也说无法回答 | 负样本比例过高或拒答样本太简单 | 调配比，加「部分可答」边界样本 |
| 3 | 引用编号乱标 | 校验环节没查「引用-断言对齐」 | 构造数据时加规则校验 + 人工抽检 |
| 4 | 长问题被截断 | max_length 小于真实检索上下文长度 | 按线上 P95 长度设 max_length |
| 5 | 微调后回答变模板化、啰嗦 | epoch 过多、loss 刷到趋近 0 | 2~3 epoch 内早停，按 checkpoint 评测选点 |
| 6 | 通用对话能力退化 | 没混通用数据 | 混 5%~15% 通用指令数据，跑 G7 护栏 |

## 10. 简历写法与面试问答

**简历条目示例（STAR，数字需替换为实测）**：

> 企业知识库问答助手（RAG + LoRA 行为对齐）：针对 RAG 系统「无证据编造、引用张冠李戴」问题，构造 N 条基于真实检索分布的引用/拒答训练样本（含 M% 负样本与边界样本），基于 ms-swift 对 Qwen3-8B 做 LoRA SFT（r=16, all-linear）；引用准确率从 A% 提升至 B%，无证据场景幻觉率从 C% 降至 D%，通用能力护栏下降 <1pp；合并 Adapter 后经 vLLM 部署上线。

**高频面试问答**：

1. **这个场景为什么不用纯 RAG？** 知识检索就是 RAG 做的，微调解决的是 RAG 管不了的行为层问题：拒答时机与引用规范。两者是协同不是替代。
2. **负样本怎么构造？** 用真实检索器对「知识库不存在的问题」跑一遍，把检索到的噪声片段 + 拒答回答作为负样本，保证训练分布对齐线上。
3. **引用准确率怎么评估？** 程序初筛（编号存在、未越界）+ 人工/强模型复核「引用片段是否支持该句断言」，不能只看格式合法。
4. **微调后制度更新了怎么办？** 不用重训——知识在索引里，重建索引即可；这正是「知识归 RAG、行为归权重」架构的价值。
5. **换基座模型呢？** LoRA 绑定基座，换基座 = 重训 + 重评测，成本要在选型时计入。
