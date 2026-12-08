# 案例 05 · 多模态非标票据解析：Qwen-VL 垂类 LoRA

> 一句话场景：**通用视觉大模型能识别标准发票，却搞不定企业里的非标票据（快递面单、手写签收单、老旧扫描件）——用 Qwen2.5-VL + LoRA 做垂类多模态微调，把「按业务 Schema 稳定抽字段」的能力训出来。**
> 本案例对应《什么时候做lora微调》五类真需求之「特定垂类的多模态与版面解析适配」：通用视觉大模型对非标票据有盲区，垂类 LoRA 在视觉特征对齐与结构化提取上往往立竿见影。

---

## 1. 业务背景与痛点

某物流企业的单据数字化系统：每天数万张非标票据（各网点快递面单、手写签收单、褶皱/反光的扫描件）需要抽取成结构化字段（运单号、收寄件人、电话、地址、金额、日期）入库。

通用 Qwen2.5-VL + Prompt 的 Bad Case：

| # | Bad Case | 示例 |
| --- | --- | --- |
| 1 | 字段角色混淆 | 把寄件人电话填进收件人电话字段；面单上多个号码时乱选 |
| 2 | 手写体/低质图像识别差 | 手写签收单的签名日期、潦草数字识别错误 |
| 3 | 输出 Schema 不稳定 | 字段名有时中文有时英文、日期格式五花八门，无法直接入库 |
| 4 | 非标版面定位错 | 各网点面单模板不同，通用模型按「标准发票经验」找字段，张冠李戴 |

图像预处理（旋转矫正、去噪）已做，问题主要在模型的垂类识别与对齐能力。

## 2. 决策链判定

| 步骤 | 判定 |
| --- | --- |
| ① 根因归类 | 垂类多模态盲区：非标版面 + 手写体 + 业务 Schema 对齐，属「任务模式」类 |
| ② 前端手段是否到位 | 通用 VL + Prompt/few-shot 已试，图像预处理已做；有 Baseline（字段 F1）与 Bad Case 集 |
| ③ 是否简单格式问题 | 不是。字段角色混淆与手写识别是视觉-语言对齐能力问题，不是输出语法问题 |
| ④ 对应五类真需求 | **垂类多模态适配**：对开源多模态模型做垂类 LoRA |

**结论：该训。** 注意顺序：先用通用 VL 模型实测确认盲区，再微调；不要连通用模型都没试就开训。

## 3. 模型与工具选型

| 项 | 选择 | 理由 |
| --- | --- | --- |
| 基座 | Qwen/Qwen2.5-VL-7B-Instruct | 官方 OCR 微调示例同款；文档理解能力强、中文友好 |
| 训练 | ms-swift `swift sft` + LoRA（冻结视觉塔） | 官方示例约 20GB 显存 |
| 工程配套 | 图像预处理（矫正/去噪）+ 字段校验（正则/Schema） | 预处理与校验始终归工程层 |

## 4. 数据工程

### 4.1 格式与样例

多模态 ShareGPT 格式：`<image>` 标签标记图片位置，`images` 字段给图片路径，assistant 输出固定 Schema 的 JSON（`ticket_train.jsonl`）：

```json
{
    "messages": [
        {"role": "user", "content": "<image>请抽取该面单的字段，输出JSON：{\"waybill_no\":运单号,\"sender_name\":寄件人,\"sender_phone\":寄件人电话,\"receiver_name\":收件人,\"receiver_phone\":收件人电话,\"receiver_address\":收件地址,\"date\":日期(YYYY-MM-DD)}。只输出JSON。"},
        {"role": "assistant", "content": "{\"waybill_no\":\"SF3100887765\",\"sender_name\":\"张伟\",\"sender_phone\":\"138****2201\",\"receiver_name\":\"李芳\",\"receiver_phone\":\"139****8873\",\"receiver_address\":\"浙江省杭州市西湖区文三路100号\",\"date\":\"2026-11-28\"}"}
    ],
    "images": ["images/waybill_0001.jpg"]
}
```

### 4.2 构造要点

| 项 | 建议 |
| --- | --- |
| 规模 | 1,000–5,000 张标注票据起步（官方 OCR 示例用 2 万条 LaTeX_OCR 数据，可按垂类难度增减） |
| 覆盖 | 各网点面单模板分层配额；手写/褶皱/反光/低分辨率等困难样本必须足量，只收「干净样本」上线必翻车 |
| 标注 | 强模型预标 + 人工校对（电话、金额、日期等关键字段 100% 人核） |
| 归一化 | 日期统一 `YYYY-MM-DD`、金额统一数值口径，**归一化规则在数据里一致执行**，否则模型学成随机格式 |
| 合规 | 票据含个人信息，训练前脱敏；图片与标注的存储权限按数据合规要求管理 |
| 防遗忘 | 混 5%~15% 通用指令数据（文本即可） |

## 5. ms-swift 训练命令

来源：[ms-swift/examples/train/multimodal/ocr.sh](../ms-swift/examples/train/multimodal/ocr.sh)（官方：Qwen2.5-VL-7B-Instruct + LaTeX_OCR，LoRA，约 20GB），替换数据与统一超参：

```bash
CUDA_VISIBLE_DEVICES=0 \
MAX_PIXELS=1003520 \
swift sft \
    --model Qwen/Qwen2.5-VL-7B-Instruct \
    --dataset data/ticket_train.jsonl \
    --tuner_type lora \
    --torch_dtype bfloat16 \
    --num_train_epochs 2 \
    --per_device_train_batch_size 1 \
    --learning_rate 1e-4 \
    --lora_rank 16 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --freeze_vit true \
    --freeze_aligner true \
    --gradient_accumulation_steps 16 \
    --max_length 4096 \
    --save_steps 50 \
    --warmup_ratio 0.05 \
    --output_dir output
```

逐参数要点：
- `--freeze_vit true --freeze_aligner true`：冻结视觉塔与对齐层，只训语言侧 LoRA——垂类 Schema 对齐场景的标准起点，显存与数据需求都低。
- `MAX_PIXELS=1003520`：限制图像 token 数，控制显存；票据上小字识别差时可调高，但显存同步上涨。
- 若 Bad Case 表明问题出在**视觉特征本身**（手写体完全认不出，而非字段对不齐），可尝试解冻视觉塔或采用官方 `lora_llm_full_vit` 方案（[examples/train/multimodal/lora_llm_full_vit](../ms-swift/examples/train/multimodal/lora_llm_full_vit)），代价是显存与数据量要求显著上升。
- 冒烟：`swift infer --adapters output/vx-xxx/checkpoint-xxx`，上传票据图实测。

### 5.2 源码透视：冻结开关与分层学习率

**① 冻结参数的默认值**：来源 [ms-swift/swift/arguments/tuner_args.py:121-124](../ms-swift/swift/arguments/tuner_args.py#L121)：

```python
# lora or full
freeze_llm: bool = False
freeze_vit: bool = True
freeze_aligner: bool = True
```

注意 **`freeze_vit` 和 `freeze_aligner` 默认就是 True**——多模态 LoRA 场景下即使不显式写，视觉塔与对齐层也默认冻结；命令里写出来是为了可读性与防歧义。想解冻视觉塔做对比实验时，必须显式 `--freeze_vit false`。

**② 解冻视觉塔的官方方案**：`lora_llm` 是一种「LLM 走 LoRA、ViT/Aligner 全参但用更小学习率」的混合 tuner。[examples/train/multimodal/lora_llm_full_vit/sft.sh](../ms-swift/examples/train/multimodal/lora_llm_full_vit/sft.sh) 关键片段：

```bash
# 4 * 22GiB
# vit/merger lr 1e-5; llm lora lr 1e-4
NPROC_PER_NODE=4 \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
MAX_PIXELS=1003520 \
swift sft \
    --model Qwen/Qwen2.5-VL-7B-Instruct \
    --dataset 'AI-ModelScope/coco#20000' \
    --tuner_type lora_llm \
    --learning_rate 1e-4 \
    --vit_lr 1e-5 \
    --aligner_lr 1e-5 \
    --lora_rank 16 \
    --lora_alpha 32 \
    --max_length 8192 \
    --deepspeed zero2
```

分层学习率的直觉：预训练视觉特征很「脆」，用 1e-5 小步挪动；LoRA 增量从 0 开始学，用 1e-4 正常步长。手写体识别类 Bad Case 走到这一步时，显存从单卡 20GB 升到 4×22GB 量级，**先用小数据集验证「解冻是否真的有收益」再扩量**。

**③ `MAX_PIXELS` 的作用**：它是 ms-swift 约定的环境变量，限制图像 patch 数量上限，直接决定视觉 token 数与显存。票据小字识别差时调高（如 `MAX_PIXELS=2007040`）或先做版面裁剪，都是「显存换精度」的取舍。

**④ 导出与推理**：官方同目录 [merge_lora.sh](../ms-swift/examples/train/multimodal/lora_llm_full_vit/merge_lora.sh) 与 [infer.sh](../ms-swift/examples/train/multimodal/lora_llm_full_vit/infer.sh) 给出完整链路，与纯文本一致：

```bash
swift export \
    --adapters output/vx-xxx/checkpoint-xxx \
    --merge_lora true

swift infer \
    --adapters output/vx-xxx/checkpoint-xxx \
    --stream true \
    --load_data_args true \
    --temperature 0 \
    --max_new_tokens 2048
```

`--load_data_args true` 会带上训练时的数据参数（含 agent_template、system 等），保证训练/推理口径一致；抽取任务建议 `--temperature 0` 降低输出抖动。

## 6. 评测与门禁：从训练监控到放行

### 6.1 训练时监控（本场景读法）

| 监控项 | 本场景读法 |
| --- | --- |
| 训练 Loss | 图像 token 占比变化带来波动是正常的；**确认 MAX_PIXELS 恒定后，波动多半是样本难度差异**，不要误判为发散 |
| 验证 Loss | `--split_dataset_ratio` 自动切，但**按票面模板分层**——防止某种模板全部落进训练集，验证集对模板没有代表性。看 log 刻度（log 是单调函数，只改刻度不改大小关系） |
| Gradient Norm | 高发源是**视觉 token 变化**导致某 batch 显存/计算峰值异常；先查 MAX_PIXELS 与 batch 构成 |
| 困惑度 PPL | PPL = exp(平均 loss)，与验证 Loss 是同一信息的两种刻度；SFT 场景盯 val loss 即可，GRPO 场景才单独看 `training_ppl`（案例 04） |
| KL 散度 | SFT+LoRA 没有显式 KL 约束，本场景不适用；「分布漂移」由 6.2 的 G7 通用能力护栏替代监控 |
| 选点 | 按任务指标（整单准确率）选点，不按 val loss 最低点；离线对每个 checkpoint 批量推理（checkpoint 自带 args.json）再打分 |

checkpoint 批量评测命令（`--val_dataset` 推理并保存结果，官方文档 [Inference-and-deployment.md:92-100](../ms-swift/docs/source/Instruction/Inference-and-deployment.md#L92-L100)）：

```bash
for ckpt in output/vx-xxx/checkpoint-*; do
  swift infer --model Qwen/Qwen2.5-VL-7B-Instruct --adapters "$ckpt" \
      --val_dataset data/ticket_test.jsonl \
      --result_path "preds/$(basename $ckpt).jsonl"
done
```

### 6.2 三层评测

**通用能力层（防遗忘，对应 G7）**：本场景的退化风险是**视觉任务挤掉纯文本能力**——侧重 MMLU/IFEval 的纯文本子集，文本理解不能陪葬。多模态基准评测脚本见 [examples/eval/vlm/eval.sh](../ms-swift/examples/eval/vlm/eval.sh)。

**业务能力层（对应 G8 与业务门禁）**：

| 指标 | 说明 |
| --- | --- |
| 整单准确率 | 一张票所有关键字段全对的比例——**入库场景的真正业务指标**（比字段 F1 更严格，见下方提醒） |
| 困难子集 | 手写/低质图像子集**单独统计**，防干净样本刷分 |

**专项能力层（对应 G1 与任务指标）**：

| 指标 | 计算与比对规则（必须声明） |
| --- | --- |
| 字段级 F1 | 逐字段与人工标注比对：电话/运单号 **exact match**，地址**归一化后**比对（去空格、全半角统一），宏平均——不声明规则的 F1 无法复现 |
| JSON 合法率、字段完整率 | 对齐 G1 ≥98%；`json.loads` 失败的样本计入坏例集 |
| 坏例回归 | 四类 Bad Case 100% 不复发（G5） |

**评测脚本示例**（字段级 F1 + 整单准确率，一次算清两个口径）：

```python
import json
from pathlib import Path

KEY_FIELDS = ['waybill_no', 'sender_name', 'sender_phone',
              'receiver_name', 'receiver_phone', 'receiver_address', 'date']


def evaluate(pred_path, gold_path):
    tp = fp = fn = 0
    n_doc_ok = n_total = 0
    for pred_line, gold_line in zip(Path(pred_path).read_text(encoding='utf-8').splitlines(),
                                    Path(gold_path).read_text(encoding='utf-8').splitlines()):
        gold = json.loads(gold_line)
        n_total += 1
        try:
            pred = json.loads(pred_line)
        except json.JSONDecodeError:
            pred = {}
        doc_ok = True
        for field in KEY_FIELDS:
            p, g = str(pred.get(field, '')).strip(), str(gold.get(field, '')).strip()
            if p == g and g:
                tp += 1
            elif p and not g or p != g:
                if p:
                    fp += 1
                if g:
                    fn += 1
                doc_ok = False
        n_doc_ok += doc_ok
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    return {
        'field_precision': precision,
        'field_recall': recall,
        'field_f1': 2 * precision * recall / (precision + recall) if precision + recall else 0,
        'doc_exact_rate': n_doc_ok / n_total,        # 整单全对率：业务真正关心的指标
    }
```

生产扩展：地址类字段先做归一化再比对；困难子集（手写/低质）单独跑一遍本函数。

> **整单准确率比字段 F1 更严格**：字段 F1=95% 时，8 个字段的整单全对率可能只有六成多，汇报指标时别拿字段 F1 冒充业务可用性。

### 6.3 前后对比与放行

对比协议五步：同集（四份独立测试集不因模型换题）、同参（同模板/温度 0/同 max_tokens/**图像预处理与 MAX_PIXELS 同口径**）、四问（G7 退化 ≤1pp？业务显著提升？G1 ≥98%？G5 坏例 100% 不复发？）、稳定性（同集跑 3 次，准确率波动 >2pp 先查配置再下结论）、成本（图像 token 数 = 显存与延迟成本，对比必须同 MAX_PIXELS 口径）。

**Base vs FT 对比表（教学模拟数字，写简历须替换为实测）**：

| 维度 | Base | FT | Δ | 判定 |
| --- | --- | --- | --- | --- |
| 字段级 F1 | 81% | 94% | +13pp | ✅ |
| 整单准确率 | 45% | 78% | +33pp | 业务指标 ✅ |
| 手写子集 F1 | 52% | 71% | +19pp | 困难子集不塌 ✅ |
| 纯文本通用 | A | A−0.4 | −0.4pp | G7 通过 ✅ |
| 图像 token 成本 | 同口径对比 | — | — | 与训练同 MAX_PIXELS 口径 ✅ |

放行规则：G1 格式合规 ≥98%、G5 四类 Bad Case 100% 不复发、G7 下降 ≤1pp、G8 成本不劣化，四门全过才放量；所有数值目标为教学项目默认值，需按业务重新标定。门禁完整口径见 `RLHF后训练实战--课程学习资料与实战手册/_修编基准.md`。

## 7. 部署：vLLM 链路、多模态参数与容量估算

### 7.1 部署链路与命令

**单票种独占（默认链）**：合并 → vLLM 部署多模态服务，业务系统上传图片调用。多模态部署完整命令（官方文档 [Inference-and-deployment.md:222-235](../ms-swift/docs/source/Instruction/Inference-and-deployment.md#L222-L235)）：

```bash
# 1. 合并（merge_lora 后目录即完整模型，含 tokenizer 与 config）
swift export \
    --adapters output/vx-xxx/checkpoint-xxx \
    --merge_lora true \
    --output_dir output/merged-vl

# 2. 多模态 vLLM 部署
CUDA_VISIBLE_DEVICES=0 \
MAX_PIXELS=1003520 \
VIDEO_MAX_PIXELS=50176 \
FPS_MAX_FRAMES=12 \
swift deploy \
    --model output/merged-vl \
    --infer_backend vllm \
    --vllm_gpu_memory_utilization 0.9 \
    --vllm_max_model_len 8192 \
    --max_new_tokens 2048 \
    --vllm_limit_mm_per_prompt '{"image": 5, "video": 2}' \
    --served_model_name receipt-vl
```

**多票种（面单/签收单/回单各有 Schema）**：每票种一个 Adapter，Multi-LoRA 共享基座（[examples/deploy/lora/server.sh](../ms-swift/examples/deploy/lora/server.sh) 全文）：

```bash
CUDA_VISIBLE_DEVICES=0 swift deploy \
    --host 0.0.0.0 --port 8000 \
    --adapters lora1=swift/test_lora lora2=swift/test_lora2 \
    --infer_backend vllm
```

客户端按 `model` 名切换 Adapter（`engine.models` 返回 `[基座, lora1, lora2]`）。路由原理：`DeployArguments._init_adapters` 解析 `lora1=path`（[deploy_args.py:59-74](../ms-swift/swift/arguments/deploy_args.py#L59-L74)），每个请求经 `_add_adapter` 换成 vLLM 的 `LoRARequest` 按请求路由（[vllm_engine.py:452-473](../ms-swift/swift/infer_engine/vllm_engine.py#L452-L473)）——基座只加载一份，新票种只需训新 Adapter。**最大坑**：`vllm_max_lora_rank` 默认 16（[args_mixin.py:46](../ms-swift/swift/rlhf_trainers/args_mixin.py#L46)），训练 rank >16 必须显式 `--vllm_max_lora_rank` 对齐。

**量化降本**走多模态专属示例 [examples/export/quantize/mllm/](../ms-swift/examples/export/quantize/mllm/)（AWQ/GPTQ/FP8 命令结构同案例 03 第 7.1 节，换多模态目录与数据）；两条纪律同样成立：校准数据用本业务票据分布，量化后重跑字段 F1 与整单准确率门禁。

**入库前字段校验**（电话正则、日期合法性、运单号校验位）始终保留在工程层——微调不替代校验。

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
| 量化 | 权重字节过多 | TPOT、并发、成本 | 7.1 节 `quantize/mllm/` 导出 |
| 投机采样 | decode 串行等待 | TPOT | `--vllm_speculative_config` |

**本场景最深相关的机制：多模态输入的 token 预算控制**。图像被切成 patch 转成视觉 token，token 数直接决定 prefill 计算量、KV 显存与显存峰值，且与文本 token 抢同一批 KV 预算：

- `MAX_PIXELS` 等环境变量**与训练同口径**：推理分辨率变了等于换了输入分布，第 9 节「小字识别差」的排查在部署侧同样成立；
- `--vllm_limit_mm_per_prompt '{"image": 5, "video": 2}'`：vLLM 默认限制单请求图片数，多图票据（正反面、联页）必须按业务上限放开，否则请求被拒；
- **多模态 OOM 的处置顺序不同**：先收 `MAX_PIXELS / VIDEO_MAX_PIXELS / FPS_MAX_FRAMES`（官方建议 [Inference-and-deployment.md:117-118](../ms-swift/docs/source/Instruction/Inference-and-deployment.md#L117-L118)），再按通用顺序降 `max_model_len` → 降 `max_num_seqs` → 查 `gpu_memory_utilization` → `enforce_eager true` → 上 TP。

**核心调优参数表**（默认值引自 [args_mixin.py:37-56](../ms-swift/swift/rlhf_trainers/args_mixin.py#L37-L56)；`vllm_` 前缀由 `get_vllm_engine_kwargs()` 剥掉后传给引擎）：

| CLI 参数 | 默认 | 什么时候动它 |
| --- | --- | --- |
| `--vllm_gpu_memory_utilization` | 0.9 | 同卡还跑别的进程要调低；OOM 时先确认不是被挤占 |
| `--vllm_max_model_len` | None（读模型 config） | 要覆盖「图像视觉 token + prompt + 输出」总长度，多图场景容易超 |
| `--vllm_max_num_seqs` | 256 | 单批最大并发序列数；显存紧调小，显存富余调大 |
| `--vllm_tensor_parallel_size` | 1 | 单卡放不下时上 TP；VL 模型显存大，7B 级可单卡、更大模型再考虑 |
| `--vllm_enforce_eager` | False | True 关闭 CUDA Graph，省显存、慢一些；OOM 兜底手段 |
| `--vllm_limit_mm_per_prompt` | None | **本场景必调**：放开到业务图片上限（见上） |
| `--vllm_max_lora_rank` | 16 | Multi-LoRA 时必须 ≥ 训练 `lora_rank`（7.1 已讲） |
| `--vllm_engine_kwargs` | None | 兜底通道：任何未封装的 vLLM 引擎参数以 JSON 透传 |

### 7.3 压测与容量估算

**指标定义**（一个流式请求的时间轴）：

```text
发出请求 ──────── 收到第一个 token ──────────────────── 收到最后一个 token
        |<-- TTFT（首token时间） -->|<---- 逐token输出（解码） ---->|
        |<----------------------- E2E（端到端延迟） ---------------------->|
                          TPOT = (E2E − TTFT) / (输出token数 − 1)
```

- TTFT：排队 + prefill 整段 prompt 的时间——**本场景 prompt 含图像视觉 token**，图像分辨率（MAX_PIXELS）直接决定 prefill 量，多模态的 TTFT 对分辨率非常敏感；
- TPOT：每 token 平均间隔，约 50ms（20 tok/s）阅读体验就够；
- E2E = TTFT + 输出 token 数 × TPOT，报表看 P50/P99 不看均值（均值掩盖长尾）。

服务级指标：并发（in-flight）是你施加的压力；QPS 是每秒**完成**的请求数（不是并发数）；输出吞吐是随并发变化的曲线。三者由 Little 定律绑定：

```text
并发 ≈ QPS × 平均E2E延迟(秒)        所需输出吞吐(tok/s) = 目标QPS × 平均输出token数
```

**压测五步**（脚本 [scripts/vllm_bench.py](scripts/vllm_bench.py)，依赖仅 openai）：① 环境隔离（只压测试环境、客户端服务端分机）；② prompt 对齐线上分布——本场景**必须用真实票据图 + 训练同款预处理**构造请求，单图/多图两组（对齐业务上限）；③ 固定输出侧变量（`--max-tokens` 按 JSON 输出长度取 512、温度 0）；④ 档位 1,2,4,8,16,32,64 翻倍扫，每档请求数 ≥ 4×并发且 ≥32，先热身再计量；⑤ 交叉验证服务端日志（`swift deploy` 默认每 20 秒打印 tokens/s，[deploy_args.py:30-31](../ms-swift/swift/arguments/deploy_args.py#L30-L31)）与客户端吞吐同量级。

**业界工具对照**：vLLM 官方 `benchmark_serving.py` / `vllm bench serve`（随 vLLM 源码分发）与 Locust（通用 HTTP 压测，可压 OpenAI 兼容接口）也能完成同样扫描；本案例集统一用 [scripts/vllm_bench.py](scripts/vllm_bench.py) 自足（依赖仅 openai，不要求 vLLM 源码环境），三方数字可互相对照。

**本场景特有条目：MAX_PIXELS 两档对比压测（教学演算）**——同一压测脚本、同一并发档位，只改环境变量：

| 口径 | MAX_PIXELS=1003520 | MAX_PIXELS=2007040 | 说明 |
| --- | --- | --- | --- |
| 单请求视觉 token | 少（分辨率低） | 多（分辨率高） | prefill 与 KV 同步上涨 |
| TTFT P50 | 低（演算） | 高（演算） | prefill 计算量正比 token 数 |
| 理论并发 | 高 | 低 | 视觉 token 挤 KV cache |
| 小字段识别（业务 F1） | 基线 | **必须实测对比** | 分辨率提了识别是否真涨，涨多少 |

这是「显存/延迟换精度」的直接量化：小字识别差时调高 MAX_PIXELS，但要有这张表证明收益覆盖成本。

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

**粗估公式（立项选型用，教学演算，不用于承诺）**：① KV 口径 `每token KV = 2 × 层数 × KV头数 × head_dim × 字节数`（因子全部在模型 config.json 可查；业界粗估口径 7B~8B 级每 token 约 128KB 量级，精确值用本公式算；显存总账 = 权重 + KV + 激活值 + CUDA 框架开销；**视觉 token 与文本 token 按同一公式占 KV**，多图请求要把视觉 token 数加进总长度）；② 带宽口径 `单流 tok/s ≈ 显存带宽 / 权重字节数`（7B bf16 ≈ 14GB 权重、1500GB/s 卡 → 上限约 107 tok/s，实际 3~6 折）；③ prefill 口径 `FLOPs ≈ 2 × 参数量 × prompt token`——**图像 token 是 prompt token 的大头**，TTFT 对 MAX_PIXELS 敏感的原因就在这；④ 卡数合成 `卡数 = ceil(所需输出吞吐 / 单卡延迟底线档位吞吐)` + Little 定律校验在飞数 + 20%~30% 冗余。

**四个最常见误读**：拿并发当 QPS；拿饱和吞吐当容量（P99 已不可接受）；拿均值当体验（生产 SLO 用 P95/P99）；拿通用 prompt 数字当业务数字（简历性能数字必须注明模型/卡型/输入输出长度/并发档位/是否量化五要素，多模态再加 MAX_PIXELS 口径）。

### 7.4 上线检查清单（本场景）

1. 合并产物在目标引擎能加载；2. **MAX_PIXELS 与训练同口径**，训练/推理图像预处理管线一致（第 9 节坑 5）；3. `vllm_limit_mm_per_prompt` 放开到业务多图上限；4. Multi-LoRA 时 `vllm_max_lora_rank ≥` 训练 rank；5. 量化后重跑字段 F1 与整单准确率门禁；6. 入库前字段校验保留在工程层；7. 目标机器实测吞吐与 P99（7.3 节），压测数字才可写简历。

## 8. 微调与工程的边界

| 问题 | 归谁管 |
| --- | --- |
| 非标版面字段定位、字段角色区分、手写识别、Schema 对齐 | **多模态微调**（本案例） |
| 旋转矫正、去噪、切边、分辨率归一 | 图像预处理工程 |
| 字段格式校验、必填校验、人工复核流 | 业务系统 |
| 票据关联的业务知识（如运费规则） | RAG / 业务库，不属于本微调范围 |

## 9. 常见坑与排障

| # | 现象 | 根因 | 处置 |
| --- | --- | --- | --- |
| 1 | 干净样本准、手写单全错 | 训练集困难样本不足 | 按线上分布补手写/低质样本，困难子集单独评测 |
| 2 | 小字识别差 | MAX_PIXELS 太低，图像被压缩 | 调高 MAX_PIXELS（显存换精度），或先做版面裁剪 |
| 3 | 冻视觉塔怎么训都认不出手写体 | 瓶颈在视觉特征而非对齐 | 解冻 ViT 或用 lora_llm_full_vit，准备更多数据与显存 |
| 4 | 字段值对但格式乱 | 数据归一化不一致 | 统一日期/金额/电话口径后重训；工程层加归一化兜底 |
| 5 | 训练/线上效果差距大 | 预处理管线不一致 | 训练图与线上图走同一套预处理 |
| 6 | 只挂 q/v 层效果差 | target_modules 覆盖不足 | `all-linear`，必要时解冻 aligner 做对比实验 |

## 10. 简历写法与面试问答

**简历条目示例（STAR，数字需替换为实测）**：

> 物流非标票据数字化（多模态 LoRA 微调）：针对通用视觉大模型在非标面单/手写签收单上「字段角色混淆、手写识别差」的问题，构建 N 张分层配额的标注票据集（覆盖 M 种面单模板与手写/低质困难子集），基于 ms-swift 对 Qwen2.5-VL-7B 做冻结视觉塔的 LoRA SFT；字段级 F1 从 A% 提升至 B%，整单准确率 C%→D%，手写子集 F1 提升 E 个百分点；合并后经 vLLM 部署，多票种以 Multi-LoRA 共享基座。

**高频面试问答**：

1. **为什么冻结视觉塔？** 垂类 Schema 对齐场景瓶颈多在「语言侧怎么组织输出」，冻 ViT 显存低、数据需求小、不易过拟合；只有视觉特征本身不行（如手写体）才解冻，且要付出更多数据与算力。
2. **和传统 OCR + 规则方案比呢？** OCR+规则对固定模板成本低，但非标多模板 + 手写下规则维护爆炸；VLM 微调一套模型覆盖多模板，代价是标注数据与算力。工程上常见混合：VLM 抽取 + 规则校验兜底。
3. **字段 F1 95% 为什么还不能上线？** 看整单准确率：多字段全对才入库，单字段 95% 意味着整单可能只有六成；还要看困难子集。
4. **多模态数据和纯文本 SFT 有什么区别？** 多 `<image>` 标签与 images 路径；图像 token 数（MAX_PIXELS）直接影响显存；训练/推理预处理必须一致。
5. **新来一种票据模板怎么办？** 少量新模板样本训一个新 Adapter，Multi-LoRA 挂载即可，不用动基座和其他票种——这是选 LoRA 而非全参的部署侧红利。
