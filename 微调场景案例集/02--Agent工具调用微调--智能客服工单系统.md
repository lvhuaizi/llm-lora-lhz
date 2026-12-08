# 案例 02 · Agent 工具调用微调：智能客服工单系统

> 一句话场景：**客服 Agent 的工具编排（LangGraph）已经正确，但模型本身「选错工具、参数生成错、多轮调用断链」——用 ms-swift 的 agent_template + loss_scale 做工具调用 SFT，把「选工具、填参数、根据工具结果作答」的能力训进模型。**
> 本案例对应《什么时候做lora微调》根因表中的「复杂工具调用、参数生成 → 必要时微调」，也是 Agent 方向求职的差异化项目。

---

## 1. 业务背景与痛点

某电商智能客服 Agent：LangGraph 编排 + 5 个业务工具（订单查询 `query_order`、物流查询 `query_logistics`、创建工单 `create_ticket`、退款申请 `refund_apply`、知识库检索 `knowledge_search`），模型负责决策「调哪个工具、传什么参数」。

Prompt + Function Calling 约束上线后的 Bad Case：

| # | Bad Case | 示例 |
| --- | --- | --- |
| 1 | 选错工具 | 用户问「我的订单到哪了」，该调 `query_logistics` 却调了 `query_order`，拿到订单状态就编造物流信息 |
| 2 | 参数生成错误 | `order_id` 缺参、把手机号填进 `order_id`、`refund_apply` 的 `amount` 单位搞错 |
| 3 | 多轮断链 | 第一轮查到 `order_id=1024`，第二轮创建工单时丢了 `order_id`，或把上一轮工具结果张冠李戴 |
| 4 | 该调工具时直接答 | 不调用任何工具，凭印象回答「您的退款已到账」 |

编排层（重试、超时、状态机）没有问题——**问题在模型的工具使用能力本身**。

## 2. 决策链判定

| 步骤 | 判定 |
| --- | --- |
| ① 根因归类 | 不是流程问题（LangGraph 编排正常），是「复杂工具调用、参数生成」能力问题 |
| ② 前端手段是否到位 | Function Calling Schema 约束、Prompt 示例已做；有 Baseline（工具选择/参数准确率）与 Bad Case 集 |
| ③ 是否简单格式问题 | 不是。Schema 只能约束单次调用格式，管不了「选哪个工具、多轮上下文怎么传参」 |
| ④ 对应五类真需求 | 复杂工具调用适配（Agent 工具调用微调），《哪些模型》第 7 节推荐实战项目之一 |

**结论：该训。** 微调管「工具使用能力」，LangGraph 继续管「流程正确性」，两者不越界。

## 3. 模型与工具选型

| 项 | 选择 | 理由 |
| --- | --- | --- |
| 基座 | Qwen/Qwen3-8B（或 4B，Instruct） | 中文 Tool Calling 稳健、Apache 2.0（《哪些模型》第 2 节） |
| 训练 | ms-swift `swift sft` + `--agent_template hermes` + `--loss_scale hermes` | agent_template 把工具数据格式与模型实现解耦，换模型不用改数据 |
| 起步数据 | 自建客服工具轨迹 + `AI-ModelScope/function-calling-chatml` | 官方 Agent 示例同款数据集，先跑通再换业务数据 |
| 编排 | LangGraph（保持不变） | 流程控制归工程层 |

## 4. 数据工程

### 4.1 格式与样例

ms-swift 统一 Agent 数据格式：`tools` 为 JSON 字符串，`messages` 中工具调用/返回用 `tool_call` / `tool_response` 角色（content 也是 JSON 字符串）。格式定义来源：[ms-swift/docs/source_en/Instruction/Agent-support.md](../ms-swift/docs/source_en/Instruction/Agent-support.md) 第 4~20 行。

单轮工具调用样例（`agent_train.jsonl`）：

```json
{"tools": "[{'type':'function','function':{'name':'query_logistics','description':'查询订单物流轨迹','parameters':{'type':'object','properties':{'order_id':{'type':'string','description':'订单号'}},'required':['order_id']}}}, {'type':'function','function':{'name':'create_ticket','description':'创建客服工单','parameters':{'type':'object','properties':{'order_id':{'type':'string'},'issue':{'type':'string','description':'问题描述'}},'required':['order_id','issue']}}}]", "messages": [
  {"role": "user", "content": "我的订单1024到哪了？"},
  {"role": "tool_call", "content": "{'name': 'query_logistics', 'arguments': {'order_id': '1024'}}"},
  {"role": "tool_response", "content": "{'order_id': '1024', 'status': '运输中', 'last_node': '杭州转运中心'}"},
  {"role": "assistant", "content": "您的订单1024目前正在运输中，最新物流节点为杭州转运中心。"}
]}
```

多轮轨迹样例（第二轮依赖第一轮结果，专治「多轮断链」）：

```json
{"tools": "[...同上...]", "messages": [
  {"role": "user", "content": "帮我查下订单1024的物流"},
  {"role": "tool_call", "content": "{'name': 'query_logistics', 'arguments': {'order_id': '1024'}}"},
  {"role": "tool_response", "content": "{'order_id': '1024', 'status': '运输中', 'last_node': '杭州转运中心'}"},
  {"role": "assistant", "content": "订单1024在运输中，已到杭州转运中心。"},
  {"role": "user", "content": "都三天没动了，帮我建个工单催一下"},
  {"role": "tool_call", "content": "{'name': 'create_ticket', 'arguments': {'order_id': '1024', 'issue': '物流三天未更新，催促配送'}}"},
  {"role": "tool_response", "content": "{'ticket_id': 'T8891', 'status': 'created'}"},
  {"role": "assistant", "content": "已为您创建工单T8891，客服会跟进催促配送。"}
]}
```

**模板渲染机制**（面试常考）：训练时 `agent_template=hermes` 会把 `tools` 拼进 system、把 `tool_call` 转成 `<tool_call>` XML 格式的 assistant 输出；`tool_response` 转成 user 侧内容且**不参与 loss**——模型只学「自己该说什么」，不学背工具返回。

### 4.2 构造要点

| 项 | 建议 |
| --- | --- |
| 规模 | 1,000–5,000 条业务轨迹起步；可先用 `function-calling-chatml` 跑通流程 |
| 覆盖 | 每个工具的正样本、易混工具对比样本（query_order vs query_logistics）、多轮依赖样本、**工具报错恢复样本**（工具返回错误时模型应换参重试或如实告知，而不是编造） |
| 负样本 | 无需工具就能答的问题（如「退货政策是什么」走 knowledge_search 或直答），防止过度调用 |
| 构造方法 | 用旗舰模型在真实工具沙箱里跑轨迹 → 校验（工具名在 Schema 内、参数类型正确、order_id 跨轮一致）→ 人工抽检 |
| 纪律 | 训练与推理的工具 Schema、agent_template 必须 100% 一致；混 5%~15% 通用指令数据 |

### 4.3 轨迹校验脚本（训练前必跑）

工具轨迹数据最容易混入「调了不存在的工具、参数 JSON 非法、缺必填参数」三类脏数据。训练前用脚本全量校验：

```python
import json
from pathlib import Path


def check_row(row, lineno):
    errors = []
    tools = {t['function']['name']: t['function'] for t in json.loads(row['tools'])}
    for msg in row['messages']:
        if msg['role'] != 'tool_call':
            continue
        try:
            call = json.loads(msg['content'])          # tool_call 的 content 必须是 JSON 字符串
        except json.JSONDecodeError:
            errors.append((lineno, 'tool_call content 不是合法 JSON'))
            continue
        name, args = call.get('name'), call.get('arguments', {})
        if name not in tools:
            errors.append((lineno, f'调用了未声明的工具: {name}'))
            continue
        required = tools[name].get('parameters', {}).get('required', [])
        missing = [k for k in required if k not in args]
        if missing:
            errors.append((lineno, f'{name} 缺必填参数: {missing}'))
    return errors


def check_file(path):
    all_errors = []
    for i, line in enumerate(Path(path).read_text(encoding='utf-8').splitlines(), 1):
        all_errors += check_row(json.loads(line), i)
    return all_errors


if __name__ == '__main__':
    for lineno, msg in check_file('data/agent_train.jsonl'):
        print(f'line {lineno}: {msg}')
```

多轮轨迹建议再加一条业务校验：跨轮出现的 `order_id` 等关键参数必须与首轮工具返回一致（防「多轮断链」样本被错误标注）。

## 5. ms-swift 训练命令

来源：[ms-swift/examples/train/agent/loss_scale/train.sh](../ms-swift/examples/train/agent/loss_scale/train.sh)（官方示例 Qwen2.5-3B + LoRA，约 20GB），替换模型与数据：

```bash
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen3-8B \
    --tuner_type lora \
    --dataset data/agent_train.jsonl \
              'AI-ModelScope/function-calling-chatml#3000' \
    --agent_template hermes \
    --loss_scale hermes \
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
- `--agent_template hermes`：把统一工具数据渲染成 hermes 格式；换模型（如 GLM4）时模板可复用，见 [examples/train/agent/glm4.sh](../ms-swift/examples/train/agent/glm4.sh)。
- `--loss_scale hermes`：调整输出各段的 loss 权重，强化工具调用部分的学习。ms-swift 也内置 `react` 配置（ReACT 格式下 `Action:`/`Action Input:` 权重为 2、`Thought:`/`Final Answer:` 为 1、工具返回内容权重为 0），语义见 Agent-support.md「Usage of loss_scale」一节。
- 官方全参版见 [examples/train/agent/qwen2_5.sh](../ms-swift/examples/train/agent/qwen2_5.sh)（35GiB），显存充足时可对比全参与 LoRA 差距。
- 训练后冒烟：`swift infer --adapters output/vx-xxx/checkpoint-xxx`，或参考官方 [infer_lora.py](../ms-swift/examples/train/agent/loss_scale/infer_lora.py)。

### 5.2 源码透视一：hermes 模板如何渲染工具数据

`--agent_template hermes` 的核心是 [ms-swift/swift/agent_template/hermes.py](../ms-swift/swift/agent_template/hermes.py) 中的 `HermesAgentTemplate`，四个方法讲清训练与推理全流程：

**① `_format_tools`（hermes.py:92-109）**：把你数据里的 `tools` JSON 渲染成 system 里的 `<tools>` XML 段，并附上「用 `<tool_call>` 返回 JSON」的指令——这就是「换模型不用改数据」的原因，渲染逻辑全在模板里：

```python
def _format_tools(self, tools, system=None, user_message=None) -> str:
    tool_descs = [json.dumps(self.wrap_tool(tool), ensure_ascii=False) for tool in tools]
    system = system or ''
    return f"""{system}

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
""" + '\n'.join(tool_descs) + """
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>"""
```

**② `_format_tool_calls`（hermes.py:111-116）**：训练时把 `tool_call` 角色消息转成 assistant 输出里的 `<tool_call>` XML——模型要学的就是生成这一段：

```python
def _format_tool_calls(self, tool_call_messages):
    tool_calls = []
    for message in tool_call_messages:
        tool_call = self._parse_tool_call(message['content'])
        tool_calls.append(f'<tool_call>\n{json.dumps(tool_call, ensure_ascii=False)}\n</tool_call>')
    return self._get_tool_calls(tool_calls)
```

**③ `_get_tool_responses`（hermes.py:25-30）**：工具返回被包成 `<tool_response>` 放进 user 侧，结合 loss mask 不参与训练：

```python
def _get_tool_responses(self, tool_messages):
    res_tool = []
    for tool_message in tool_messages:
        tool_content = tool_message['content']
        res_tool.append(f'<tool_response>\n{tool_content}\n</tool_response>')
    return '\n'.join(res_tool)
```

**④ `get_toolcall`（hermes.py:13-23）**：推理/部署时的逆过程——用正则从模型输出里解析工具调用，解析不到还会回退尝试 ReAct 格式：

```python
def get_toolcall(self, response: str) -> List[Function]:
    res_list = re.findall(r'<tool_call>(.+?)</tool_call>', response, re.DOTALL)
    functions = []
    for res in res_list:
        res = self._parse_json(res)
        if isinstance(res, dict) and 'name' in res and 'arguments' in res:
            functions.append(Function(name=res['name'], arguments=res['arguments']))
    if len(functions) == 0:
        # compat react_en
        return super().get_toolcall(response)
    return functions
```

另外基类 [base.py:131-139](../ms-swift/swift/agent_template/base.py#L131) 的 `_parse_tool_call` 同时兼容 `arguments` 与 `parameters` 两种键名——构造数据时两种写法都能被正确解析。

### 5.3 源码透视二：loss_scale 加权机制

`--loss_scale hermes` 的实现只有几行（[ms-swift/swift/loss_scale/agent.py:19-28](../ms-swift/swift/loss_scale/agent.py#L19)），真正的逻辑在 JSON 配置里：

```python
class REACTLossScale(ConfigLossScale):
    loss_scale_config = 'react.json'

class QwenLossScale(ConfigLossScale):
    loss_scale_config = 'qwen.json'

class HermesLossScale(ConfigLossScale):
    loss_scale_config = 'hermes.json'
```

[config/hermes.json](../ms-swift/swift/loss_scale/config/hermes.json) 全文——用正则匹配整个工具调用段，loss 权重翻倍：

```json
{
    "<tool_call>.+?</tool_call>": [2.0]
}
```

[config/react.json](../ms-swift/swift/loss_scale/config/react.json) 全文——两元素列表分别表示「匹配串本身的权重」和「匹配串之后内容的权重」：

```json
{
    "Action:": [2.0, 2.0],
    "Action Input:": [2.0, 2.0],
    "Thought:": [1.0, 1.0],
    "Final Answer:": [1.0, 1.0],
    "Observation:": [2.0, 0.0]
}
```

**一句话记住**：`Action:`/`Action Input:`（工具名与参数）权重 2，`Thought:`（思考）权重 1，`Observation:` 之后的内容（工具返回）权重 0。加权的设计意图是让模型把容量花在「决策与参数」上，而不是背工具返回。你也可以仿照这两个 JSON 写自己的 loss_scale 配置。

### 5.4 官方 LoRA Agent 脚本全文（20GB 起步基线）

[examples/train/agent/loss_scale/train.sh](../ms-swift/examples/train/agent/loss_scale/train.sh) 原文，适合先原样跑通再换业务数据：

```bash
# 20GB
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen2.5-3B \
    --tuner_type lora \
    --dataset AI-ModelScope/function-calling-chatml#10000 \
    --load_from_cache_file true \
    --split_dataset_ratio 0.01 \
    --loss_scale hermes \
    --agent_template hermes \
    --torch_dtype bfloat16 \
    --num_train_epochs 2 \
    --per_device_train_batch_size 1 \
    --learning_rate 1e-4 \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --modules_to_save embed_tokens lm_head \
    --gradient_accumulation_steps 16 \
    --max_length 2048 \
    --use_liger_kernel true \
    --output_dir output \
    --warmup_ratio 0.05
```

与第 5 节本案例命令的差异只有三处：模型换成 Qwen3-8B、数据换成自建业务轨迹、rank 提到 16。`--modules_to_save embed_tokens lm_head`（同时训练词嵌入与输出头）是官方针对工具调用的可选增强，业务工具名包含大量新 token 时再考虑开启。

## 6. 评测与门禁：从训练监控到放行

### 6.1 训练时监控（本场景读法）

| 监控项 | 本场景读法 |
| --- | --- |
| 训练 Loss | 多轮轨迹占比高时整体 loss 偏高是正常的；**单轮样本会拉低均值掩盖「多轮没学会」——按单轮/多轮分桶记 loss 分别观察** |
| 验证 Loss | **按轨迹切，不按条切**：同一条多轮轨迹的不同轮次分到训练/验证两侧 = 数据泄漏，val loss 虚低。切法：以整条轨迹为单位分层抽样 |
| Gradient Norm | 高发源是**多轮轨迹超长**（轮次叠加超出 `max_length`），先查截断策略；偶发尖峰回落可接受，持续飙升或 NaN 才报警 |
| 困惑度 PPL | PPL = exp(平均 loss)，与验证 Loss 是同一信息的两种刻度；SFT 场景盯 val loss 即可，GRPO 场景才单独看 `training_ppl`（案例 04） |
| KL 散度 | SFT+LoRA 没有显式 KL 约束，本场景不适用；「分布漂移」由 6.2 的 G7 通用能力护栏替代监控 |
| 选点 | 多轮轨迹评测需要工具沙箱，训练中不宜高频跑，**按 epoch 跑**即可；离线对每个 checkpoint 批量推理（checkpoint 自带 args.json）后跑 6.2 的沙箱评测选点 |

checkpoint 批量评测命令（`--val_dataset` 推理并保存结果，官方文档 [Inference-and-deployment.md:92-100](../ms-swift/docs/source/Instruction/Inference-and-deployment.md#L92-L100)）：

```bash
for ckpt in output/vx-xxx/checkpoint-*; do
  swift infer --model Qwen/Qwen3-8B --adapters "$ckpt" \
      --val_dataset data/agent_test.jsonl \
      --result_path "preds/$(basename $ckpt).jsonl"
done
```

### 6.2 三层评测

**通用能力层（防遗忘，对应 G7）**：本场景的退化风险是**背工具格式导致自由文本能力退化**——侧重 IFEval + 通用对话指令集，重点看「不需要工具的问题」能否正常直答（这是「不该调工具时不调」在通用层的镜像）。命令（通用基准统一入口，vLLM 加速评测；LoRA 不用先合并，`--adapters` 直接评）：

```bash
CUDA_VISIBLE_DEVICES=0 swift eval \
    --model Qwen/Qwen3-8B --adapters output/vx-xxx/checkpoint-xxx \
    --eval_backend OpenCompass --infer_backend vllm \
    --eval_dataset gsm8k --eval_limit 100
```

**业务能力层（对应 G8 与业务门禁）**：在工具沙箱里**完整执行多轮轨迹到任务完成/失败**；单独统计「单轮成功率」与「多轮成功率」——只看单次格式合规会漏掉多轮断链；还需「不该调工具时不调」的负样本集。人工评分（回答完整性）双人背靠背打分、一致率 ≥80% 才可信。

**专项能力层（对应 G1 与任务指标）**：

| 指标 | 计算与比对规则（必须声明） |
| --- | --- |
| Tool Selection Accuracy | 「该调的工具是否调对」，含不该调时不调的负样本 |
| Argument Accuracy | 逐字段比对参数名/类型/值；多轮场景加**跨轮参数一致率**（前轮 order_id 后轮不能丢） |
| Tool Success Rate（任务成功率） | 沙箱中端到端执行到任务完成的比例 |
| 工具调用格式合规率 | `<tool_call>` 可被解析器解析的比例，对齐 G1 ≥98% |

### 6.3 前后对比与放行

对比协议五步：同集（四份独立测试集不因模型换题）、同参（同 agent_template/温度 0/同 max_tokens）、四问（G7 退化 ≤1pp？业务显著提升？G1 ≥98%？G5 坏例 100% 不复发？）、稳定性（同集跑 3 次，准确率波动 >2pp 先查配置再下结论）、成本（`InferStats` 统计 Base 与 FT 的多轮轨迹 token 差值）。

**Base vs FT 对比表（教学模拟数字，写简历须替换为实测）**：

| 维度 | Base | FT | Δ | 判定 |
| --- | --- | --- | --- | --- |
| Tool Selection Accuracy | 78% | 95% | +17pp | ✅ |
| Argument Accuracy | 71% | 92% | +21pp | ✅ |
| Tool Success Rate（多轮） | 55% | 86% | +31pp | ✅ |
| 通用对话（直答场景） | A | A−0.8 | −0.8pp | G7 通过 ✅ |
| 平均轨迹 token（多轮合计） | 820 | 760（少走弯路） | −7% | 成本不劣化 ✅ |

放行规则：G1 格式合规 ≥98%、G5 四类 Bad Case 100% 不复发、G7 下降 ≤1pp、G8 成本不劣化，四门全过才放量。门禁完整口径见 `RLHF后训练实战--课程学习资料与实战手册/_修编基准.md`。

## 7. 部署：vLLM 链路、参数与容量估算

### 7.1 部署链路与命令

官方 Agent 部署脚本 [ms-swift/examples/deploy/agent/server.sh](../ms-swift/examples/deploy/agent/server.sh) 全文如下，**部署时也必须带 `--agent_template hermes`**（与训练一致，否则工具调用解析对不上）：

```bash
CUDA_VISIBLE_DEVICES=0 swift deploy \
    --model Qwen/Qwen2.5-7B-Instruct \
    --infer_backend vllm \
    --vllm_gpu_memory_utilization 0.9 \
    --vllm_max_model_len 8192 \
    --max_new_tokens 2048 \
    --agent_template hermes \
    --served_model_name Qwen2.5-7B-Instruct
```

微调产物把 `--model` 换成 `--adapters output/vx-xxx/checkpoint-xxx` 即可（checkpoint 自带 `args.json` 会读出基座，无需重复指定）。配套 [client.py](../ms-swift/examples/deploy/agent/client.py) 演示 OpenAI 兼容调用；离线调试可用 [infer_lora.py](../ms-swift/examples/train/agent/loss_scale/infer_lora.py)，它演示了两个关键细节：`stop` 设为 `Observation:`（兼容 ReAct，让模型在工具调用处停下），以及把工具结果以 `{'role': 'tool', 'content': ...}` 追加回对话再发起第二次推理——这正是多轮工具调用的最小闭环。LangGraph 节点内把模型调用换成该服务即可（OpenAI SDK 改 `base_url` 指到 `http://<host>:8000/v1`），编排逻辑不变。

多业务线（客服/售后/物流各有工具集与口径）：每线一个 Adapter，Multi-LoRA 共享基座（[examples/deploy/lora/server.sh](../ms-swift/examples/deploy/lora/server.sh) 全文）：

```bash
CUDA_VISIBLE_DEVICES=0 swift deploy \
    --host 0.0.0.0 --port 8000 \
    --adapters lora1=swift/test_lora lora2=swift/test_lora2 \
    --infer_backend vllm
```

客户端按 `model` 名切换 Adapter。路由原理：`DeployArguments._init_adapters` 解析 `lora1=path`（[deploy_args.py:59-74](../ms-swift/swift/arguments/deploy_args.py#L59-L74)），每个请求经 `_add_adapter` 换成 vLLM 的 `LoRARequest` 按请求路由（[vllm_engine.py:452-473](../ms-swift/swift/infer_engine/vllm_engine.py#L452-L473)）——基座只加载一份。**最大坑**：`vllm_max_lora_rank` 默认 16（[args_mixin.py:46](../ms-swift/swift/rlhf_trainers/args_mixin.py#L46)），训练 rank >16 必须显式 `--vllm_max_lora_rank` 对齐。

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
| 量化 | 权重字节过多 | TPOT、并发、成本 | 导出后部署（可选） |
| 投机采样 | decode 串行等待 | TPOT | `--vllm_speculative_config` |

**本场景最深相关的两个机制**：

- **异步引擎（默认开启）**：`DeployArguments.__post_init__` 中 `vllm_use_async_engine` 为 None 时置 True（[deploy_args.py:52-56](../ms-swift/swift/arguments/deploy_args.py#L52-L56)）——HTTP 收发、请求调度、token 流式返回与 GPU 计算重叠进行。Agent 场景一轮对话 = 多次请求（每轮工具调用各一次推理），请求频次高，异步引擎让调度间隙不再空等 GPU。
- **连续批处理 + 前缀缓存**：调度以「每一步 decode」为单位，完成的请求即时下车、新请求即时补位（`max_num_seqs` 限批内序列数，不是总请求数）；工具 Schema（`<tools>` 块）是每请求共享的固定长前缀，开 `--vllm_enable_prefix_caching` 后只有第一个请求做整段 prefill，后续请求复用 KV 块——**多轮对话每一轮都省一遍 Schema 前缀的 prefill**。前缀必须逐 token 一致（Schema 里塞时间戳/随机 ID 缓存即失效）。

**核心调优参数表**（默认值引自 [args_mixin.py:37-56](../ms-swift/swift/rlhf_trainers/args_mixin.py#L37-L56)；`vllm_` 前缀由 `get_vllm_engine_kwargs()` 剥掉后传给引擎）：

| CLI 参数 | 默认 | 什么时候动它 |
| --- | --- | --- |
| `--vllm_gpu_memory_utilization` | 0.9 | 同卡还跑别的进程要调低；OOM 时先确认不是被挤占 |
| `--vllm_max_model_len` | None（读模型 config） | **本场景必调**：要覆盖**多轮轨迹累计长度**（Schema + 各轮 tool_call/tool_response + 回答），不是单轮问题长度 |
| `--vllm_max_num_seqs` | 256 | 单批最大并发序列数；显存紧调小，显存富余调大 |
| `--vllm_tensor_parallel_size` | 1 | 单卡放不下时上 TP；有卡间通信开销，能单卡就别 TP |
| `--vllm_enforce_eager` | False | True 关闭 CUDA Graph，省显存、慢一些；OOM 兜底手段 |
| `--vllm_enable_prefix_caching` | None | **本场景建议开**：复用 `<tools>` Schema 前缀，多轮场景收益叠加 |
| `--vllm_max_lora_rank` | 16 | Multi-LoRA 时必须 ≥ 训练 `lora_rank`（7.1 已讲） |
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

- TTFT：排队 + prefill 整段 prompt 的时间——本场景多轮请求的 prompt 含前轮工具结果，轮数越深 TTFT 越大；
- TPOT：每 token 平均间隔，约 50ms（20 tok/s）阅读体验就够；
- E2E = TTFT + 输出 token 数 × TPOT，报表看 P50/P99 不看均值（均值掩盖长尾）。

服务级指标：并发（in-flight）是你施加的压力；QPS 是每秒**完成**的请求数（不是并发数）；输出吞吐是随并发变化的曲线。三者由 Little 定律绑定：

```text
并发 ≈ QPS × 平均E2E延迟(秒)        所需输出吞吐(tok/s) = 目标QPS × 平均输出token数
```

**本场景业务目标反推（教学演算）**：客服并发峰值 10 QPS、每轮回答平均输出约 240 token → 需要 2400 tok/s 输出产能；若平均 E2E 6s，在飞请求 ≈ 60。这两个数是压测档位与卡数的输入。

**压测五步**（脚本 [scripts/vllm_bench.py](scripts/vllm_bench.py)，依赖仅 openai）：① 环境隔离（只压测试环境、客户端服务端分机）；② prompt 对齐线上分布——本场景用**多轮轨迹中段**的真实输入（含工具结果），短/长两组（P50/P95 长度），长度用 tokenizer 数 token；③ 固定输出侧变量（`--max-tokens` 按回答长度取 512、温度 0）；④ 档位 1,2,4,8,16,32,64 翻倍扫，每档请求数 ≥ 4×并发且 ≥32，先热身再计量；⑤ 交叉验证服务端日志（`swift deploy` 默认每 20 秒打印 tokens/s，[deploy_args.py:30-31](../ms-swift/swift/arguments/deploy_args.py#L30-L31)）与客户端吞吐同量级。

**业界工具对照**：vLLM 官方 `benchmark_serving.py` / `vllm bench serve`（随 vLLM 源码分发）与 Locust（通用 HTTP 压测，可压 OpenAI 兼容接口）也能完成同样扫描；本案例集统一用 [scripts/vllm_bench.py](scripts/vllm_bench.py) 自足（依赖仅 openai，不要求 vLLM 源码环境），三方数字可互相对照。

```bash
python scripts/vllm_bench.py --model my-agent-model --prompt-file agent_p95.txt \
    --concurrency 1,4,8,16 --num-requests 64 --max-tokens 512
```

**读表找饱和点**（教学演算示意；表内数字按平均输出约 60 token 构造，可自行验算「吞吐 ≈ QPS × 平均输出」「平均 E2E ≈ 并发 / QPS」）：

| 并发 | QPS | 输出tok/s | TTFT P50 | TPOT P50 | E2E P99 | 失败 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.8 | 50 | 0.20s | 16ms | 5.1s | 0 |
| 8 | 5.1 | 305 | 0.25s | 22ms | 9.0s | 0 |
| 16 | 7.6 | 457 | 0.30s | 30ms | 16s | 0 |
| 32 | 8.1 | 488 | 0.45s | 58ms | 33s | 0 |
| 64 | 7.9 | 474 | 0.90s | 120ms | 70s | 3 |

读法：并发 1→16 吞吐近似线性涨（之前在「一遍权重读取只服务一个请求」的浪费区，加并发是赚的）；16→32 吞吐只涨约 7% 但 E2E P99 翻倍——**饱和点（knee）在 16 附近**，生产取饱和点前一档，并把 `max_num_seqs` 设到该量级；若业务要求 P99 ≤ 10s，本例容量只到并发 8 那一档——**容量由「满足延迟底线的档位」决定，不是最大吞吐档位**。多轮输出更长时各档 E2E 整体右移，饱和点可能提前，以实测为准。

**调优闭环四步**（与压测五步配套）：① 建立基准（TTFT/TPOT/吞吐/显存占用）；② 定位瓶颈——计算瓶颈、显存带宽瓶颈、KV Cache 瓶颈还是请求调度瓶颈；③ 调参（量化 / 批与调度参数 / 前缀缓存 / 并行策略，对应 7.2 参数表逐行）；④ 重新压测，对比前后吞吐、时延、显存与稳定性。

**不压测时的粗估公式（立项选型用，教学演算，不用于承诺）**：

① 显存 → 理论并发（KV 口径）：`每token KV = 2(K和V) × 层数 × KV头数 × head_dim × 每元素字节数`，五个因子全部在模型 `config.json` 可查。Qwen3-8B（36 层、8 KV 头、head_dim 128、bf16）：`2 × 36 × 8 × 128 × 2 ≈ 147 KiB/token`。**多轮轨迹 4096 token 请求 ≈ 590 MiB**；40GB 卡 × 0.9 − 权重约 16GB − 余量约 4GB → KV 可用约 16GB → 理论并发 ≈ 27。这就是「多轮累计长度把并发吃掉」的定量解释；启动日志会打印 KV 可容纳 token 总数，用它验证演算，并与 `max_num_seqs` 取较小值。（业界粗估口径：7B~8B 级每 token 约 128KB 量级，属快速心算；精确值用本公式按 config 算。显存总账 = 权重 + KV + 激活值 + CUDA 框架开销，本公式只算 KV 一项）

② 单流解码上限（带宽口径）：`单流 tok/s ≈ 显存带宽 / 权重字节数`。8B bf16 ≈ 16GB 权重、1500GB/s 卡 → 上限约 94 tok/s，实际按 3~6 折 ≈ 30~55 tok/s。

③ 多轮输入 TTFT（prefill 算力口径）：`prefill FLOPs ≈ 2 × 参数量 × prompt token`。prompt 含工具结果越长 TTFT 越大；**开前缀缓存省掉 `<tools>` Schema 共享前缀的 prefill，多轮每一轮都受益**。

④ 卡数合成：`卡数 = ceil(所需输出吞吐 / 单卡延迟底线档位吞吐)`，再按「并发 ≈ QPS × 平均 E2E」校验在飞数不超饱和点，最后留 20%~30% 冗余。卡数算出来离谱时，正确动作是回去调参/量化/降需求，而不是把粗估当采购单。

**四个最常见误读**：拿并发当 QPS；拿饱和吞吐当容量（P99 已不可接受）；拿均值当体验（生产 SLO 用 P95/P99）；拿通用 prompt 数字当业务数字（简历性能数字必须注明模型/卡型/输入输出长度/并发档位/是否量化五要素）。

### 7.4 上线检查清单（本场景）

1. **部署命令带 `--agent_template hermes`，与训练一致**（最常见翻车点，第 9 节坑 1）；2. `max_model_len ≥` 多轮轨迹累计长度 + 输出预算；3. 工具 Schema 与训练完全一致且无变动前缀（时间戳等），否则前缀缓存失效；4. Multi-LoRA 时 `vllm_max_lora_rank ≥` 训练 rank；5. 微调后工具侧权限与参数二次校验一个都不能撤（第 8 节边界）；6. 目标机器实测吞吐与 P99（7.3 节），压测数字才可写简历。

## 8. 微调与 Agent 工程的边界

| 问题 | 归谁管 |
| --- | --- |
| 选哪个工具、参数怎么填、根据工具结果作答 | **微调**（本案例） |
| 工具超时/重试/降级、循环检测、人工介入 | LangGraph 编排 + 状态管理 |
| 工具权限、参数二次校验、幂等 | 工具治理（工程层，微调后仍必须保留） |
| 业务知识（退货政策原文） | RAG / knowledge_search 工具 |

**一句话**：微调让模型「会用工具」，工程让系统「不出事故」。微调后工具侧的权限与校验一个都不能撤。

## 9. 常见坑与排障

| # | 现象 | 根因 | 处置 |
| --- | --- | --- | --- |
| 1 | 训练后工具调用格式全错 | 推理时没开同一个 agent_template，或 Schema 变了 | 训练/推理模板与工具 Schema 严格一致 |
| 2 | 模型背出了训练里的工具返回内容 | tool_response 被算进 loss | 用 agent_template 标准格式，确认 tool_response 不参与 loss |
| 3 | 工具一报错模型就编造结果 | 训练轨迹只有成功样本 | 补工具报错恢复样本 |
| 4 | 多轮还是丢 order_id | 训练数据全是单轮 | 构造多轮依赖轨迹，评测跨轮参数一致率 |
| 5 | 什么问题都调工具 | 缺「不需要工具」的负样本 | 加直答/知识检索负样本 |
| 6 | 只挂 q_proj/v_proj 效果差 | target_modules 覆盖不足 | `--target_modules all-linear`（《哪些模型》第 4 节） |

## 10. 简历写法与面试问答

**简历条目示例（STAR，数字需替换为实测）**：

> 智能客服工单 Agent（工具调用微调 + LangGraph）：针对通用模型「选错工具、参数错误、多轮断链」问题，构造 N 条客服工具调用轨迹（5 个业务工具，含多轮依赖与工具报错恢复样本），基于 ms-swift agent_template(hermes) + loss_scale 对 Qwen3-8B 做 LoRA SFT；工具选择准确率 A%→B%、参数准确率 C%→D%、端到端 Tool Success Rate 提升 E 个百分点；经 vLLM 部署接入 LangGraph，编排层保留重试与权限校验。

**高频面试问答**：

1. **为什么不用 Function Calling 约束就够了？** Schema 只能约束单次调用格式，管不了工具选择策略与多轮上下文传参；这些「任务模式」问题靠轨迹数据微调。
2. **agent_template 解决什么问题？** 把工具数据格式与模型实现解耦：同一份 `tools + tool_call/tool_response` 数据，换模型换模板（hermes/react）不用改数据；且自动处理 tool_response 不参与 loss。
3. **loss_scale 是干什么的？** 给输出不同段配不同 loss 权重，如 ReACT 配置里 Action/Action Input 权重 2、工具返回内容权重 0，让模型聚焦学「决策与参数」而非背返回。
4. **怎么评测？** 三层：工具选择准确率、逐字段参数准确率（含跨轮一致率）、沙箱端到端 Tool Success Rate；只看格式合规会漏掉多轮断链。
5. **微调之后 LangGraph 还需要吗？** 必须保留。微调管能力，编排管流程正确性与安全（重试、超时、权限、人工介入），两者边界不能混。
