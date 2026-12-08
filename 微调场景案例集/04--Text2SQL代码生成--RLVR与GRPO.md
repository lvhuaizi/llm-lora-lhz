# 案例 04 · Text-to-SQL：RLVR 与 GRPO（可验证奖励微调）

> 一句话场景：**企业数据问答（ChatBI）里，模型生成的 SQL「语法对但执行结果错」——因为对错可以被程序判定（在数据库里跑一遍比对结果），所以不用人工标偏好对，直接用 GRPO + 自定义执行判题器做 RLVR。**
> 本案例对应《什么时候做lora微调》自检题第 6 题（算力受限、奖励可程序判定 → RLVR + GRPO），接 RLHF 课程第 09 讲主线。

---

## 1. 业务背景与痛点

某零售企业数据问答助手：业务人员用自然语言提问（「上个月华东区各门店的客单价排名」），系统生成 SQL 到数据仓库执行并返回答案。

已做的前端手段：把相关表的 Schema、字段中文注释、示例值注入 Prompt（上下文工程），外加 SQL 语法校验。Bad Case 集中在**能力层**：

| # | Bad Case | 示例 |
| --- | --- | --- |
| 1 | 多表关联错 | 该 JOIN 门店表取区域，模型漏 JOIN 直接用订单表里的冗余字段，口径不一致 |
| 2 | 聚合口径错 | 「客单价」应为 销售额/订单数，模型算成 销售额/客户数 |
| 3 | 语法对、结果错 | SQL 能执行，但 WHERE 条件写错（如日期区间、状态过滤），返回错误结果 |

这类问题的关键特性：**每条样本的对错都能由程序无噪声判定**——把生成的 SQL 和标准 SQL 都在数据库里执行，比对结果集。这正是 RLVR（可验证奖励强化学习）的适用条件。

## 2. 决策链判定

| 步骤 | 判定 |
| --- | --- |
| ① 根因归类 | 不是知识问题（Schema 已注入 Prompt），是「查询生成」任务能力问题 |
| ② 前端手段是否到位 | Schema 注入、语法校验、few-shot 已做；有 Baseline（执行准确率）与 Bad Case |
| ③ 对齐路线选择 | **没有人工偏好对，但有程序判题器** → 不选 DPO，选 **GRPO**（《ms-swift实战》第 3 节路线表：奖励可程序验证 → GRPO） |
| ④ 对应五类真需求 | 算力受限下的对齐与 RL 底座：LoRA/QLoRA + GRPO 是低成本路径 |

**结论：该训，且用 GRPO 而非 DPO。** 先用案例 03 同款方法做 SFT 冷启动（可选但推荐），再上 GRPO。

## 3. 模型与工具选型

| 项 | 选择 | 理由 |
| --- | --- | --- |
| 基座 | Qwen/Qwen2.5-3B/7B-Instruct（或 Qwen3 同档） | 官方 GRPO 示例同款系列；代码/SQL 底座强 |
| 训练 | ms-swift `swift rlhf --rlhf_type grpo` + `--use_vllm true` | vLLM 做组内采样 rollout |
| 判题器 | 自定义 ORM 插件（SQLite 只读执行比对） | 仿官方 `CountdownORM` 插件模式 |
| 起步数据集 | `AI-ModelScope/texttosqlv2_25000_v2` 或自建业务 SQL 集 | 先跑通再换私有 Schema 数据 |
| 显存 | 全参官方示例 8×80GB；QLoRA 版 4 卡起步 | 见第 5 节两个来源脚本 |

## 4. 数据工程与判题器

### 4.1 数据形态

GRPO 数据只需 **prompt + 判题所需字段**，不需要人工写「好答案」当唯一目标——但要有标准 SQL 与可执行数据库供判题：

```json
{"messages": [{"role": "user", "content": "数据库Schema如下：...（表结构+字段注释）...\n问题：上个月华东区各门店的客单价排名"}],
 "sql": "SELECT s.store_name, SUM(o.amount)/COUNT(o.id) AS aov FROM orders o JOIN stores s ON o.store_id=s.id WHERE s.region='华东' AND o.pay_time >= '2026-11-01' AND o.pay_time < '2026-12-01' GROUP BY s.store_name ORDER BY aov DESC",
 "db_path": "data/retail.db"}
```

要点：覆盖单表/多表 JOIN/聚合/嵌套查询的难度分层；业务私有 Schema 的表名字段注释必须与线上一致；混少量通用数据防遗忘。

### 4.2 自定义判题器（教学示意）

仿官方插件 [ms-swift/examples/train/grpo/plugin/plugin.py](../ms-swift/examples/train/grpo/plugin/plugin.py) 中 `CountdownORM` 的模式：实现 `__call__` 返回每条 completion 的奖励，注册进 `orms`，命令行用 `--external_plugins` 挂载。数据集列（`sql`、`db_path`）会作为 kwargs 传入：

```python
import re
import sqlite3
from typing import List
from swift.rewards import ORM, orms


class Text2SQLExecORM(ORM):

    def __call__(self, completions, sql, db_path, **kwargs) -> List[float]:
        rewards = []
        for completion, gold_sql, db in zip(completions, sql, db_path):
            pred_sql = self.extract_sql(completion)
            if pred_sql is None:
                rewards.append(0.0)          # 格式不符，0 奖励
                continue
            rewards.append(1.0 if self.exec_compare(db, gold_sql, pred_sql) else 0.0)
        return rewards

    @staticmethod
    def extract_sql(completion):
        match = re.findall(r'```sql\n(.*?)```', completion, re.DOTALL)
        return matches[-1].strip() if match else None

    @staticmethod
    def exec_compare(db, gold_sql, pred_sql):
        # 教学示意：生产必须加只读账号、语句白名单(仅SELECT)、超时与行数上限、沙箱隔离
        try:
            conn = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
            gold = conn.execute(gold_sql).fetchall()
            pred = conn.execute(pred_sql).fetchall()
            conn.close()
            return gold == pred
        except Exception:
            return False


orms['text2sql_exec'] = Text2SQLExecORM
```

**判题器质量 = GRPO 的上限**：结果集比对要考虑行序（必要时排序后比对）、浮点容差、NULL 处理；严禁模型能利用的捷径（如对任意问题都返回常量结果碰巧命中）。奖励黑客的对策见第 9 节。

## 5. ms-swift 训练命令

**QLoRA 版（算力受限首选）**：骨架来源 [ms-swift/examples/train/grpo/internal/qlora.sh](../ms-swift/examples/train/grpo/internal/qlora.sh)（官方为 Qwen2.5-3B-Instruct、4 卡、gsm8k 判题器），替换数据集与判题器：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
NPROC_PER_NODE=4 \
swift rlhf \
    --rlhf_type grpo \
    --model Qwen/Qwen2.5-3B-Instruct \
    --external_plugins my_plugins/text2sql_plugin.py \
    --reward_funcs text2sql_exec \
    --use_vllm true \
    --vllm_mode colocate \
    --vllm_gpu_memory_utilization 0.4 \
    --vllm_enable_lora true \
    --tuner_type lora \
    --quant_method bnb \
    --quant_bits 4 \
    --bnb_4bit_quant_type nf4 \
    --torch_dtype bfloat16 \
    --dataset data/text2sql_train.jsonl \
    --max_length 2048 \
    --max_completion_length 1024 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --learning_rate 1e-5 \
    --num_generations 8 \
    --temperature 1.0 \
    --beta 0.04 \
    --deepspeed zero2 \
    --log_completions true \
    --output_dir output
```

逐参数要点：
- `--num_generations 8`：组内采样数 K，GRPO 用组内均值做基线、省掉 value model；**K 直接放大 rollout 显存与耗时**。
- `--vllm_mode colocate` + `--vllm_enable_lora true`：训练与 rollout 同卡复用、LoRA 权重同步给 vLLM；全参外部服务模式（先 `swift rollout` 起服务再训练）见 [examples/train/grpo/external/grpo_7b.sh](../ms-swift/examples/train/grpo/external/grpo_7b.sh)。
- `--learning_rate 1e-5`：GRPO 用 LoRA 时学习率低于 SFT（《哪些模型》口径：DPO/GRPO 约 5e-6~2e-5）。
- `--beta 0.04`：KL 刹车；`--log_completions true` 必须开，人工抽查生成样本防奖励黑客。

### 5.2 源码透视：GRPO 参数与奖励注册表

**① 算法入口**：`--rlhf_type` 的全部合法值定义在 [ms-swift/swift/arguments/rlhf_args.py:233](../ms-swift/swift/arguments/rlhf_args.py#L233)：

```python
rlhf_type: Literal['dpo', 'orpo', 'simpo', 'kto', 'cpo', 'rm', 'ppo', 'grpo', 'gkd'] = 'dpo'
```

**② GRPO 专属参数**：来源 [rlhf_args.py:164-172](../ms-swift/swift/arguments/rlhf_args.py#L164)：

```python
num_generations: int = 8  # G in the GRPO paper
reward_funcs: List[str] = field(default_factory=list)
reward_weights: List[float] = None
log_completions: bool = False

# multi step
num_iterations: int = 1
```

- `num_generations` 就是 GRPO 论文里的 **G**（组内采样数）；docstring 明确要求「总生成 batch size 必须能被它整除」，报整除错误时先查这里。
- `reward_weights` 与 `reward_funcs` 等长，可做**多奖励加权**。例如本案例想同时约束输出格式与执行正确性：

```bash
    --reward_funcs text2sql_exec format \
    --reward_weights 1.0 0.2
```

- `log_completions` 开启后，若不接 wandb/swanlab，completions 会保存到 checkpoint 目录的 `completions.jsonl`——离线人工抽查就靠它。

**③ `beta` 的算法相关默认值**：来源 [rlhf_args.py:356-357, 487-491, 515-520](../ms-swift/swift/arguments/rlhf_args.py#L356-L357)：不传时 GRPO 默认 **0.04**、DPO 等默认 **0.1**、SimPO 默认 **2.0**。这解释了为什么「DPO 的 β 经验值不能套到 GRPO 上」。

**④ 参考模型的自动设置逻辑**：来源 [rlhf_args.py:292-299](../ms-swift/swift/arguments/rlhf_args.py#L292)：

```python
if self.rlhf_type == 'grpo' and self.beta == 0.0:
    self.ref_model = None
elif self.rlhf_type in ['dpo', 'kto', 'ppo', 'grpo'] and self.tuner_type == 'full':
    self.ref_model = self.ref_model or self.model
    ...
elif self.ref_model is not None:
    raise ValueError('CPO/ORPO or LoRA training does not require a ref_model to be passed in.')
```

读这段能回答两个常见疑问：全参 GRPO 会自动加载一份参考模型（所以显存比 SFT 多一份）；**LoRA/QLoRA 下不需要单独传 ref_model**（参考策略通过关闭 Adapter 得到）；`--beta 0` 可彻底省掉参考模型，但失去 KL 刹车，需自担跑偏风险。

**⑤ 内置奖励注册表**：来源 [ms-swift/swift/rewards/orm.py:462-471](../ms-swift/swift/rewards/orm.py#L462)：

```python
orms = {
    'toolbench': ReactORM,
    'math': MathORM,
    'accuracy': MathAccuracy,
    'format': Format,
    'react_format': ReActFormat,
    'cosine': CosineReward,
    'repetition': RepetitionPenalty,
    'soft_overlong': SoftOverlong,
}
```

本案例的 `text2sql_exec` 就是通过 `orms['text2sql_exec'] = Text2SQLExecORM` 往这张表里加一行（插件机制见 4.2 节）。

**⑥ 数据集额外列如何传到判题器**：`--columns '{"answer": "solution"}'` 这类列映射定义在 [data_args.py:57-58](../ms-swift/swift/arguments/base_args/data_args.py#L57)；且 `remove_unused_columns` **在 GRPO 下默认 False**（data_args.py:61-63 注明），所以 `sql`、`db_path` 这些非标准列会原样保留并作为 kwargs 传给 `__call__`——这就是 4.2 节判题器能直接拿到 `sql, db_path` 参数的原因。

### 5.3 官方全参脚本对照（8×80GB 的完整形态）

[examples/train/grpo/external/grpo_7b.sh](../ms-swift/examples/train/grpo/external/grpo_7b.sh) 原文，注意顶部注释里的 **rollout 服务要先启动**：

```bash
# 8 * 80 G (6 for training, 2 for rollout)
# CUDA_VISIBLE_DEVICES=6,7 \
# swift rollout \
#     --model Qwen/Qwen2.5-7B-Instruct \
#     --data_parallel_size 2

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
    --dataset AI-MO/NuminaMath-TIR#1000 \
    --max_completion_length 2048 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 2 \
    --learning_rate 1e-6 \
    --num_generations 8 \
    --temperature 1.0 \
    --top_p 0.9 \
    --top_k 50 \
    --deepspeed zero2 \
    --log_completions true \
    --num_iterations 1 \
    --beta 0.04
```

两种部署形态对照：`vllm_mode server`（本脚本，rollout 独立占卡，适合全参大模型）vs 第 5 节 QLoRA 脚本的 `vllm_mode colocate`（训练与 rollout 同卡复用，`vllm_gpu_memory_utilization 0.4` 限制 rollout 显存占比，适合算力受限场景）。

## 6. 评测与门禁：从训练监控到放行

### 6.1 GRPO 训练时监控仪表盘（本场景的训练监控全集）

**先说概念边界**：RL 阶段**没有训练 loss 这个指标**（拿 SFT 习惯套 GRPO 是概念错误）；只有 SFT 冷启动阶段才看 loss。GRPO 训练日志逐 step 记录（[grpo_trainer.py:415-420, 793-815](../ms-swift/swift/rlhf_trainers/grpo_trainer.py#L415-L420)）：

| 字段 | 看什么 | 异常处置 |
| --- | --- | --- |
| `reward` / `reward_std` | 总奖励与组内标准差；std 趋 0 = 组内全对或全错，优势信号消失 | 检查判题器是否太松/太紧、组大小 K |
| `rewards/<函数名>/mean` | 各奖励分项曲线 | format 涨而 exec 不涨 = 在学格式没学能力，重调 `reward_weights` |
| `completions/mean_length`、`clipped_ratio` | 输出膨胀 / 大量触顶截断 | 奖励变相鼓励长度或 `max_completion_length` 太小 |
| `training_ppl`、`training_log_ppl` | 策略语言建模健康度（log 刻度，[grpo_trainer.py:2502-2509](../ms-swift/swift/rlhf_trainers/grpo_trainer.py#L2502-L2509)） | 暴涨 = 策略被训坏，查学习率与 KL |
| `--log_completions` | 生成样本人工抽查，抓判题器漏洞 | 无 tracker 时自动落盘 checkpoint 目录 `completions.jsonl`（[rlhf_args.py:150-152](../ms-swift/swift/arguments/rlhf_args.py#L150-L152)） |

**两种 KL，分别对应两种「跑偏」**：

| KL | 谁和谁比 | 作用 | 出处 |
| --- | --- | --- | --- |
| 策略 vs **参考模型** | 当前策略 vs 冻结 ref model | `beta`（GRPO 默认 0.04，[rlhf_args.py:356-357](../ms-swift/swift/arguments/rlhf_args.py#L356-L357)）惩罚约束，防跑偏 | 第 5.2③ 节已讲：LoRA 免传 ref_model、`beta 0` 失去刹车 |
| 训练策略 vs **rollout 策略** | 更新后的训练分布 vs 采样分布 | off-policy 诊断：`kl`、`k3_kl`、`ppl_ratio`、`chi2`，监控采样数据「过期」程度 | [grpo_trainer.py:2512-2554](../ms-swift/swift/rlhf_trainers/grpo_trainer.py#L2512-L2554) |

读法：第一种 KL 持续增大 = 离原始能力越来越远，配合 G7 判断是否训过头；第二种异常增大 = rollout 与训练脱节，查同步频率与每批更新步数。

**训练中的业务指标（双轨）**：每 N 个 epoch 对**当前 checkpoint 离线跑一次独立测试集 EX**（checkpoint 自带 args.json，批量推理命令同案例 03 第 6.1 节，换成本场景 `--val_dataset data/text2sql_test.jsonl`），画「checkpoint → EX」曲线——与 reward 曲线对照，reward 涨而 EX 不涨就是判题器被黑的第一个信号。

### 6.2 三层评测

**通用能力层（防遗忘，对应 G7）**：本场景的退化风险是**输出风格收窄影响代码/数学推理**——侧重 HumanEval + GSM8K。命令（通用基准统一入口，vLLM 加速评测；LoRA 不用先合并，`--adapters` 直接评）：

```bash
CUDA_VISIBLE_DEVICES=0 swift eval \
    --model Qwen/Qwen2.5-3B-Instruct --adapters output/vx-xxx/checkpoint-xxx \
    --eval_backend OpenCompass --infer_backend vllm \
    --eval_dataset gsm8k --eval_limit 100
```

**业务能力层（对应 G8 与业务门禁）**：

| 指标 | 说明 |
| --- | --- |
| 执行准确率（EX） | 独立测试集上生成 SQL 执行结果与标准一致的比例 |
| 可执行率 / 格式合规率 | SQL 能跑通且按约定格式输出（对齐 G1） |
| 难度分层 | 单表/多表/嵌套**分档各报一个 EX**，防止简单查询刷分掩盖复杂查询退化 |

判题器执行比对的行序/NULL/浮点归一化与防黑清单见第 9 节坑 1——**判题器防黑是评测可信度的前提**。

**专项能力层**：EX 比的是执行结果相等，**不是文本相似度**——语法对但结果错不算对；「只比对最终答案还是含过程」这类判分口径要先声明。

### 6.3 前后对比与放行

对比协议五步：同集（四份独立测试集不因模型换题）、同参（同模板/温度/同 max_tokens）、四问（G7 退化 ≤1pp？业务显著提升？G1 ≥98%？G5 坏例 100% 不复发？）、稳定性（同集跑 3 次，EX 波动 >2pp 先查判题器与配置再下结论）、成本（`InferStats` 统计 SQL 输出 token 差值）。

**Base vs FT 对比表（教学模拟数字，写简历须替换为实测）**：

| 维度 | Base（SFT冷启动前） | FT（GRPO后） | Δ | 判定 |
| --- | --- | --- | --- | --- |
| EX（总） | 52% | 71% | +19pp | ✅ |
| EX（多表分档） | 38% | 61% | +23pp | 复杂场景真提升 ✅ |
| GSM8K | A | A−0.9 | −0.9pp | G7 通过 ✅ |
| 输出 SQL 长度 | 120 | 115 | — | token 成本不劣化 ✅ |

**门禁口径**：**GRPO 分数上涨本身不是放行依据**——以独立测试集 EX + 人工抽检为准（G6 的胜率口径不适用于本场景，本场景用 EX 替代偏好胜率）；G5 坏例回归 100% 不复发、G7 下降 ≤1pp 全过才放量。门禁完整口径见 `RLHF后训练实战--课程学习资料与实战手册/_修编基准.md`。

## 7. 部署：vLLM 链路、参数与容量估算

### 7.1 部署链路与命令

合并后 vLLM 部署；ChatBI 服务链路不变：生成 SQL → **工程层只读校验与执行** → 返回答案：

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
    --served_model_name chatbi-sql
```

服务默认监听 `0.0.0.0:8000`（[deploy_args.py:37-38](../ms-swift/swift/arguments/deploy_args.py#L37-L38)），OpenAI 兼容接口；业务系统把 OpenAI SDK 的 `base_url` 指到 `http://<host>:8000/v1` 即完成替换。`swift deploy` 默认开启 vLLM 异步引擎（[deploy_args.py:52-56](../ms-swift/swift/arguments/deploy_args.py#L52-L56)）。

**微调后工程校验仍不可撤**：SQL 白名单（仅 SELECT）、行列权限、超时与行数上限都是安全底线，与模型能力无关（第 8 节边界）。

### 7.2 辨析：训练里的 vLLM ≠ 这里的 vLLM

第 5 节 GRPO 命令里也出现了 vLLM，两处不要混淆：

| 维度 | 训练期 rollout（本案例第 5 节） | 生产部署（本节） |
| --- | --- | --- |
| 入口 | `swift rlhf --rlhf_type grpo` 内嵌，或 `swift rollout` 起独立服务 | `swift deploy` |
| 作用 | 训练中批量采样 K 条回答给判题器打分 | 对业务方提供 OpenAI 兼容推理 |
| 生命周期 | 随训练任务启停，权重每步同步刷新 | 长期在线，权重固定 |
| 形态 | colocate（与训练同卡，省卡但互相挤显存）/ server（独立服务） | 独占部署，追求稳定吞吐 |
| LoRA | `vllm_enable_lora` 用于加速 LoRA 训练的权重同步（[deploy_args.py:106-107](../ms-swift/swift/arguments/deploy_args.py#L106-L107)） | Multi-LoRA 按请求路由 Adapter |

设备数约束（`RolloutArguments._check_device_count`，[deploy_args.py:142-161](../ms-swift/swift/arguments/deploy_args.py#L142-L161)）：rollout 时 `vllm_data_parallel_size × vllm_tensor_parallel_size` 不能超过本机 GPU 数——训练脚本报这个错时先查这两个 rollout 参数，**不是去调生产部署参数**。两边的并行参数、显存配比不要互相抄。

### 7.3 本场景关键参数与原理速览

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

**本场景最深相关的机制：前缀缓存（APC）**。Schema 注入 Prompt 是每请求共享的固定长前缀（表结构 + 字段注释通常几十到几百 token），开缓存后只有第一个请求做整段 prefill，后续请求复用 KV 块跳过共享部分——**TTFT 的 prefill 大头被省掉**。两个要点：前缀必须**逐 token 一致**（模板里塞时间戳/随机 ID 缓存即失效）；复用以块为粒度，末尾不满一块的部分仍重算。Schema 检索式注入（按问题只注入相关表）会让前缀随问题变化，缓存命中率下降——固定全量 Schema 与检索式注入之间是缓存收益与上下文长度的权衡。

**核心调优参数表**（默认值引自 [args_mixin.py:37-56](../ms-swift/swift/rlhf_trainers/args_mixin.py#L37-L56)；`vllm_` 前缀由 `get_vllm_engine_kwargs()` 剥掉后传给引擎）：

| CLI 参数 | 默认 | 什么时候动它 |
| --- | --- | --- |
| `--vllm_gpu_memory_utilization` | 0.9 | 同卡还跑别的进程要调低；OOM 时先确认不是被挤占 |
| `--vllm_max_model_len` | None（读模型 config） | 按线上 P95「Schema 注入 + 问题」长度收紧，与训练侧 `max_length` 同一条纪律 |
| `--vllm_max_num_seqs` | 256 | 单批最大并发序列数；显存紧调小，显存富余调大 |
| `--vllm_tensor_parallel_size` | 1 | 单卡放不下时上 TP；有卡间通信开销，能单卡就别 TP |
| `--vllm_enforce_eager` | False | True 关闭 CUDA Graph，省显存、慢一些；OOM 兜底手段 |
| `--vllm_enable_prefix_caching` | None | **本场景建议开**：复用 Schema 注入前缀 |
| `--vllm_engine_kwargs` | None | 兜底通道：任何未封装的 vLLM 引擎参数以 JSON 透传 |

**OOM 处置顺序（官方口径，[Inference-and-deployment.md:116](../ms-swift/docs/source/Instruction/Inference-and-deployment.md#L116)）**：降 `max_model_len` → 降 `max_num_seqs` → 查 `gpu_memory_utilization` → `enforce_eager true` → 上 TP 多卡。

### 7.4 压测与容量估算

**指标定义**（一个流式请求的时间轴）：

```text
发出请求 ──────── 收到第一个 token ──────────────────── 收到最后一个 token
        |<-- TTFT（首token时间） -->|<---- 逐token输出（解码） ---->|
        |<----------------------- E2E（端到端延迟） ---------------------->|
                          TPOT = (E2E − TTFT) / (输出token数 − 1)
```

- TTFT：排队 + prefill 整段 prompt 的时间——本场景 prompt 是「Schema + 问题」，Schema 越长 TTFT 越大（前缀缓存直接砍这块）；
- TPOT：每 token 平均间隔，约 50ms（20 tok/s）阅读体验就够；
- E2E = TTFT + 输出 token 数 × TPOT，报表看 P50/P99 不看均值（均值掩盖长尾）。

服务级指标：并发（in-flight）是你施加的压力；QPS 是每秒**完成**的请求数（不是并发数）；输出吞吐是随并发变化的曲线。三者由 Little 定律绑定：

```text
并发 ≈ QPS × 平均E2E延迟(秒)        所需输出吞吐(tok/s) = 目标QPS × 平均输出token数
```

**本场景业务目标反推（教学演算）**：ChatBI 峰值 8 QPS、每条 SQL 平均输出约 120 token → 需要约 960 tok/s 输出产能；若平均 E2E 3s，在飞请求 ≈ 24。SQL 输出短，吞吐瓶颈通常不在输出侧而在 prefill（Schema 长）——所以本场景压测要**重点看 TTFT 分位**。

**压测五步**（脚本 [scripts/vllm_bench.py](scripts/vllm_bench.py)，依赖仅 openai）：① 环境隔离（只压测试环境、客户端服务端分机）；② prompt 对齐线上分布——短/长 Schema 两组（P50/P95 长度，即「表结构 + 字段注释 + 问题」真实拼接），长度用 tokenizer 数 token；③ 固定输出侧变量（`--max-tokens` 按 SQL 长度取 256、温度 0）；④ 档位 1,2,4,8,16,32,64 翻倍扫，每档请求数 ≥ 4×并发且 ≥32，先热身再计量（热身同时完成前缀缓存预热）；⑤ 交叉验证服务端日志（`swift deploy` 默认每 20 秒打印 tokens/s，[deploy_args.py:30-31](../ms-swift/swift/arguments/deploy_args.py#L30-L31)）与客户端吞吐同量级。

**业界工具对照**：vLLM 官方 `benchmark_serving.py` / `vllm bench serve`（随 vLLM 源码分发）与 Locust（通用 HTTP 压测，可压 OpenAI 兼容接口）也能完成同样扫描；本案例集统一用 [scripts/vllm_bench.py](scripts/vllm_bench.py) 自足（依赖仅 openai，不要求 vLLM 源码环境），三方数字可互相对照。

```bash
python scripts/vllm_bench.py --model chatbi-sql --prompt-file schema_p95.txt \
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

读法：并发 1→16 吞吐近似线性涨（之前在「一遍权重读取只服务一个请求」的浪费区，加并发是赚的）；16→32 吞吐只涨约 7% 但 E2E P99 翻倍——**饱和点（knee）在 16 附近**，生产取饱和点前一档，并把 `max_num_seqs` 设到该量级；若业务要求 P99 ≤ 10s，本例容量只到并发 8 那一档——**容量由「满足延迟底线的档位」决定，不是最大吞吐档位**。**前缀缓存的开/关对比单独压一遍**：同并发档位下 TTFT P50/P99 的差值就是缓存收益，写简历时用这个对比数字。

**调优闭环四步**（与压测五步配套）：① 建立基准（TTFT/TPOT/吞吐/显存占用）；② 定位瓶颈——计算瓶颈、显存带宽瓶颈、KV Cache 瓶颈还是请求调度瓶颈；③ 调参（量化 / 批与调度参数 / 前缀缓存 / 并行策略，对应 7.2 参数表逐行）；④ 重新压测，对比前后吞吐、时延、显存与稳定性。

**粗估公式（立项选型用，教学演算，不用于承诺）**：① KV 口径 `每token KV = 2 × 层数 × KV头数 × head_dim × 字节数`（因子全部在模型 config.json 可查；业界粗估口径 7B~8B 级每 token 约 128KB 量级，精确值用本公式算；显存总账 = 权重 + KV + 激活值 + CUDA 框架开销，本公式只算 KV 一项）；② 带宽口径 `单流 tok/s ≈ 显存带宽 / 权重字节数`（3B bf16 ≈ 6GB 权重、1500GB/s 卡 → 上限约 250 tok/s，实际 3~6 折）；③ prefill 口径 `FLOPs ≈ 2 × 参数量 × prompt token`——Schema 越长 TTFT 越大，**前缀缓存省掉共享部分的 prefill，收益就来自这里**；④ 卡数合成 `卡数 = ceil(所需输出吞吐 / 单卡延迟底线档位吞吐)` + Little 定律校验在飞数 + 20%~30% 冗余。

**四个最常见误读**：拿并发当 QPS；拿饱和吞吐当容量（P99 已不可接受）；拿均值当体验（生产 SLO 用 P95/P99）；拿通用 prompt 数字当业务数字（简历性能数字必须注明模型/卡型/输入输出长度/并发档位/是否量化五要素）。

### 7.5 上线检查清单（本场景）

1. 合并产物在目标引擎能加载（QLoRA 产物先合并）；2. `max_model_len ≥` Schema 注入 + 问题 + 输出预算；3. 开前缀缓存后确认 Schema 模板无变动前缀；4. 工程层 SQL 白名单/只读/超时校验全部保留；5. 目标机器实测吞吐与 P99（7.4 节），压测数字才可写简历。

## 8. 微调与工程的边界

| 问题 | 归谁管 |
| --- | --- |
| 多表 JOIN、聚合口径、复杂查询生成能力 | **GRPO 微调**（本案例） |
| Schema/字段业务注释供给 | 上下文工程（Prompt 注入、Schema 检索） |
| SQL 权限、只读、超时、行列级安全 | 工程层强制执行 |
| 「客单价」等指标口径频繁变更 | 指标语义层（如 Headless BI），变更不进权重 |

## 9. 常见坑与排障

| # | 现象 | 根因 | 处置 |
| --- | --- | --- | --- |
| 1 | 训练奖励猛涨、EX 不涨 | 判题器被黑（如排序/NULL 漏洞、常量命中） | 收紧判题器，`--log_completions` 人工抽查 |
| 2 | 显存爆 | K=8 组内采样 + vLLM 同卡 | 降 num_generations、调 vllm_gpu_memory_utilization、上 QLoRA |
| 3 | 外部模式训练连不上 rollout | 没先起 vLLM 服务 | 先 `swift rollout` 起服务再跑训练（见《ms-swift实战》5.3 节） |
| 4 | 简单查询越训越好、复杂查询退化 | std 归一化引入难度偏置 | 参考官方 qlora.sh 的 `--scale_rewards none`，了解 Dr.GRPO/DAPO 修正（RLHF 课程 09 篇） |
| 5 | 生成越来越长/复读 | 缺乏长度与重复控制 | 检查奖励是否变相鼓励长度，必要时加 format/repetition 类奖励 |
| 6 | 上线后指标口径变了模型不会 | 口径硬学进权重 | 可变口径放指标语义层，微调只学通用查询能力 |

## 10. 简历写法与面试问答

**简历条目示例（STAR，数字需替换为实测）**：

> ChatBI 数据问答（Text-to-SQL + GRPO/RLVR）：针对生成 SQL「语法对但执行结果错」的问题，设计基于 SQLite 只读执行比对的自定义判题器（ms-swift ORM 插件），对 Qwen2.5-3B 做 QLoRA + GRPO 训练（K=8 组内采样、vLLM colocate rollout、KL β=0.04）；独立测试集执行准确率（EX）从 A% 提升至 B%，多表 JOIN 分档 EX 提升 C 个百分点；训练期通过 completions 抽检修复 N 类判题器漏洞，上线保留工程层 SQL 只读与权限校验。

**高频面试问答**：

1. **为什么用 GRPO 不用 DPO？** 有程序判题器能无噪声判定对错，在线可验证奖励信号强于离线偏好对；且组内基线省掉 value model，不需要人工标 chosen/rejected。
2. **GRPO 的组内基线是什么？** 同一 prompt 采 K 条回答，用组内均值（可去 std）做优势估计的基线，省掉 PPO 的价值网络；代价是 K 倍采样开销。
3. **判题器怎么写、怎么防黑？** ORM 插件注册 + 执行比对；防黑靠行序/浮点/NULL 归一化、白名单执行、人工抽查 completions——判题器质量就是训练上限。
4. **显存怎么省？** QLoRA（4-bit 基座 + LoRA）、vLLM colocate 同卡复用、控制 K 与 max_completion_length；官方 QLoRA 示例 4 卡可跑 3B。
5. **SFT 和 GRPO 怎么配合？** 先 SFT 冷启动学会基本格式与 Schema 用法，再 GRPO 拉高复杂查询正确率；直接对弱基座上 GRPO，采不到正样本时奖励全 0、学不动。
