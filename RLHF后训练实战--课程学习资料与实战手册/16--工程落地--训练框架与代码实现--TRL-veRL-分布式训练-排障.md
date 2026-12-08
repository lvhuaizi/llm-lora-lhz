# 工程落地：把配方变成可复现、可续训、可排障的训练工程

> 本篇把第 15 篇的配方落成可运行的训练工程：框架与现行 API、四模型显存摆法、分布式切分、断点续训、OOM 与通信瓶颈定位。它是第 17 篇端到端项目的运行底座。

---

## 1. 学习目标与产出

| 目标 | 可验证动作 |
| --- | --- |
| 选得对框架 | 能按团队规模与算法路线在 TRL / veRL / LLaMA-Factory / 自研之间选型，说出各自的现行 API |
| 摆得下四模型 | 能用显存估算公式算出 policy / ref / reward / value 的分区，并给出 offload 方案 |
| 跑得起分布式 | 能说清 DP / TP / PP / ZeRO 各切什么、通信代价是什么、什么场景用哪种 |
| 排得了故障 | 能定位 OOM、通信瓶颈、加载慢、续训丢状态四类问题 |

**产出**：《训练工程手册》。配套代码落在 `code/` 下：`common.py`、`train_sft.py`、`train_rm.py`、`train_dpo.py`、`train_ppo.py`、`train_grpo.py`、`best_of_n.py`、`eval_winrate.py`。

## 2. 核心概念与术语

| 术语 | 定义 | 选型提示 |
| --- | --- | --- |
| TRL | 上层训练库，SFT / RM / DPO / GRPO / RLOO 接口齐全 | 教学与中小规模首选；**经典 PPO 已不在其中** |
| veRL | 面向 RL 的分布式引擎，rollout 与训练解耦 | 大规模 PPO / GRPO，吞吐优先 |
| LLaMA-Factory | 配置化微调，LoRA / QLoRA 方便 | SFT 与 LoRA 快速起步 |
| ZeRO / FSDP | 把优化器状态、梯度、参数切片到多卡 | 全参训练必备 |
| TP / PP | 张量并行 / 流水线并行 | 单卡放不下一层时用，通信代价高 |
| 梯度检查点 | 用重算换激活显存 | 长序列必开；不省权重/梯度/优化器 |
| Offload | 把冻结模型或优化器状态放 CPU | 四模型常驻的救命手段 |
| 断点续训 | 权重 + 优化器 + 调度器 + 采样器 + RNG 一起存 | 只存权重会丢训练状态 |

### 2.1 现行 TRL API（必须以此为准）

**现行 TRL 已移除经典 PPO 的训练器类与配置类**：检索 TRL 源码与文档时明确返回「PPOTrainer was removed」，最新版本为 v1.19.0（2026-11-25 发布）；移除发生在哪个具体版本未核实，**不要写版本号**。因此经典四模型 PPO（带 value model）走 **veRL** 或 OpenRLHF；TRL 内的在线 RL 是 **RLOOTrainer / GRPOTrainer / AsyncGRPO**；教学实现用 `code/train_ppo.py`（transformers 手写最小 PPO 循环）。

现行 trainer：`SFTTrainer`、`RewardTrainer`、`DPOTrainer`、`GRPOTrainer`、`KTOTrainer`、`RLOOTrainer`、`DistillationTrainer`。实验性 API 在 `trl.experimental`（OnlineDPO、ORPO、CPO、GKD 等），接口不稳定，不写进生产配置。

---

## 3. 框架与真实 API

### 3.1 SFT：SFTTrainer / SFTConfig

数据格式四种：`{"text": ...}`、`{"messages": [...]}`（会话式语言建模）、`{"prompt": ..., "completion": ...}`、会话式 prompt-completion。`max_length` 默认 1024；`packing=True`（默认 BFD，隐含 `padding_free`，需要 FlashAttention）。`completion_only_loss: bool | None = None`：None 时 prompt-completion 数据集只算 completion，language modeling 数据集算全序列。`assistant_only_loss: bool = False` 只对会话数据的 assistant 轮算 loss，**要求 chat template 含 `{% generation %}` / `{% endgeneration %}`**；TRL 会为 Qwen3、Llama 3.x、DeepSeek、Gemma、GLM、SmolLM2、Phi-4 等自动打补丁。用法：`SFTTrainer(model=..., args=SFTConfig(output_dir="out-sft", max_length=1024, completion_only_loss=True), train_dataset=...)`。

### 3.2 奖励模型：RewardTrainer / RewardConfig

偏好数据四种格式：标准 / 会话式 × 隐式 / 显式 prompt（`chosen` / `rejected`，可选 `prompt`），会话式自动套 chat template。奖励模型必须用 `AutoModelForSequenceClassification.from_pretrained(..., num_labels=1)` 加载。损失为 Bradley-Terry：$\mathcal{L}=-\mathbb{E}\big[\log\sigma\big(r_\theta(x,y^+)-r_\theta(x,y^-)\big)\big]$。`center_rewards_coefficient` 把分数拉回零均值（BT 模型全体加常数不变，欠定），来自 arXiv:2312.09244，推荐 `1e-2`。

### 3.3 DPO：DPOTrainer / DPOConfig

`loss_type` **是列表**，默认 `["sigmoid"]`，可选 `sigmoid` / `hinge` / `ipo` / `exo_pair` / `nca_pair` / `robust` / `bco_pair` / `sppo_hard` / `aot` / `aot_unpaired` / `apo_zero` / `apo_down` / `discopop` / `sft` / `sigmoid_norm` / `udpo`（**没有 `kto_pair`**，KTO 走独立的 `KTOTrainer`），`loss_weights` 与之配对。`beta` 默认 `0.1`（官方 help：Higher β means less deviation from the reference model）；`loss_type="ipo"` 时 beta 即论文的 τ。`precompute_ref_log_probs`（默认 False）与 `precompute_ref_batch_size`；`max_length` 默认 1024；`truncation_mode="keep_start"`；`learning_rate` 默认 1e-6；`label_smoothing` 默认 0；`f_divergence_type="reverse_kl"`。**当前 DPOConfig 中不存在 `rpo_alpha` 与 `use_logits_to_keep`**。示例：`DPOConfig(loss_type=["sigmoid"], beta=0.1, learning_rate=1e-6, precompute_ref_log_probs=True)`。

### 3.4 GRPO：GRPOTrainer / GRPOConfig

- reward 函数签名必须用 `**kwargs` 兜底（`prompts`、`completions`、`completion_ids`、`trainer_state`、`log_extra`、`log_metric`，以及数据集除 `prompt` 外的所有列），**返回 `list[float]`**；多个 reward 函数按 `reward_weights` 加权求和（None = 等权 1.0）。
- `loss_type` 默认 **`"dapo"`**；可选 `grpo` / `dr_grpo` / `dapo` / `bnpo` / `cispo` / `sapo` / `luspo` / `vespo`。官方说明：`grpo` 按序列长度归一化，有长度偏置，不推荐；`dapo` 按全局累积 batch 的活跃 token 数归一化；`dr_grpo` 按全局常数（= `max_completion_length`）归一化。
- `scale_rewards` 默认 **`"group"`**（组内除以 std）；可选 `"batch"`（PPO Lite）、`False` / `"none"`。Dr. GRPO 建议不做缩放，**除以 std 会引入题目难度偏置**。
- `beta` 默认 `0.0`（不加载参考模型，省显存），DeepSeek-R1 用 0.001；`num_generations` 默认 8（有效 batch 必须能被它整除）；`max_completion_length` 默认 512；`num_iterations` 默认 1。
- `importance_sampling_level`：`"token"`（默认）或 `"sequence"`（GSPO）；`mask_truncated_completions`（DAPO 建议开启）。vLLM：`use_vllm=True`、`vllm_mode="colocate" | "server"`。Agentic：`GRPOTrainer` 构造参数 `tools` / `environment_factory` / `rollout_func` 配合 `GRPOConfig.max_tool_calling_iterations`；另有 `AsyncGRPO`。

```python
def reward_len(completions, **kwargs):          # **kwargs 兜底是硬要求
    return [-abs(20 - len(c[0]["content"])) for c in completions]

GRPOTrainer(model="Qwen/Qwen2.5-0.5B-Instruct", reward_funcs=reward_len,
            args=GRPOConfig(output_dir="out-grpo", max_completion_length=512),
            train_dataset=load_dataset("trl-lib/DeepMath-103K", split="train"))
```

### 3.5 RLOO：RLOOTrainer / RLOOConfig（0.22.0 起改名）

`rloo_k` / `cliprange` / `kl_coef` / `num_ppo_epochs` / `num_mini_batches` / `normalize_reward` / `response_length` 现已改为 `num_generations` / `epsilon` / `beta` / `num_iterations`（默认 1）/ `steps_per_generation` / `normalize_advantages`（True = REINFORCE++ 全局优势归一化）/ `max_completion_length`（默认 512）。`token_level_kl`、`stop_token`、`stop_token_id`、`missing_eos_penalty` **已移除**（KL 只在序列级计算；eos 检查改用自定义 reward 函数读 `completion_ids`）。Trainer 侧 `config` / `policy` / `ref_policy` / `data_collator` 改为 `args` / `model` / 参考模型自动创建 / 已移除；`reward_model` 改为 `reward_funcs`。

### 3.6 TRL CLI

`trl sft` / `trl dpo` / `trl grpo` / `trl rloo` 均存在，支持 `--model_name_or_path --dataset_name --output_dir`；RLOO / GRPO 另有 `--reward_funcs`；都支持 `--deepspeed <json>`、`--fsdp` 与 `--config xxx.yaml`。

```bash
trl sft  --model_name_or_path Qwen/Qwen2.5-0.5B --dataset_name trl-lib/Capybara --output_dir out-sft
trl dpo  --model_name_or_path Qwen/Qwen2.5-0.5B --dataset_name anthropic/hh-rlhf --output_dir out-dpo
trl grpo --model_name_or_path Qwen/Qwen2.5-0.5B --dataset_name HuggingFaceH4/Polaris-Dataset-53K \
         --reward_funcs accuracy_reward --deepspeed examples/deepspeed_configs/zero2.json
trl rloo --config rloo_config.yaml
```

### 3.7 LLaMA-Factory

入口是 `llamafactory-cli train <yaml>`（在 LLaMA-Factory 目录下执行）。官方 QLoRA SFT 示例的 YAML 键包括 `model_name_or_path`、`quantization_bit: 4`、`quantization_method: bnb`、`stage: sft`、`finetuning_type: lora`、`lora_rank`、`lora_target: all`、`dataset`、`template`、`cutoff_len`、`output_dir`、`learning_rate`、`num_train_epochs`、`bf16`，完整列表以仓库 `examples/` 为准。`stage` 枚举为 `Literal["pt","sft","rm","ppo","kto"]`；**ppo 示例 YAML 是否仍随仓库提供未核实**，只写「stage 支持 ppo，示例以仓库 `examples/` 为准」。自定义数据必须在 `dataset_dir`（默认 `./data`）下的 `dataset_info.json` 注册，键为 `file_name`、`formatting`（`sharegpt` / `alpaca`）与 `columns` 映射。
### 3.8 veRL：经典 PPO 的现行选择

数据为 parquet，含 `prompt` 列。下面是把第 15 篇配方 D 落到 veRL 的命令（企业全参 7B，$\varepsilon=0.1$，$\beta=0.02$，$K=4$，$n_{\text{epoch}}=2$）：

```bash
PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
 data.train_files=$HOME/data/prompts/train.parquet \
 data.train_batch_size=128 data.max_prompt_length=512 data.max_response_length=512 \
 actor_rollout_ref.model.path=Qwen/Qwen2.5-7B-Instruct \
 actor_rollout_ref.actor.optim.lr=1e-6 \
 actor_rollout_ref.actor.clip_ratio=0.1 \
 actor_rollout_ref.actor.ppo_epochs=2 \
 actor_rollout_ref.actor.ppo_mini_batch_size=32 \
 actor_rollout_ref.actor.fsdp_config.param_offload=True \
 actor_rollout_ref.rollout.name=vllm \
 actor_rollout_ref.rollout.n=4 \
 actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
 actor_rollout_ref.ref.fsdp_config.param_offload=True \
 critic.optim.lr=1e-5 critic.model.path=Qwen/Qwen2.5-7B-Instruct \
 algorithm.adv_estimator=gae algorithm.gamma=1.0 algorithm.lam=0.95 \
 algorithm.kl_ctrl.kl_coef=0.02 \
 trainer.n_gpus_per_node=4 trainer.nnodes=1 trainer.total_epochs=1
```

关键配置项：`algorithm.adv_estimator` 可选 `gae`（经典 PPO）、`grpo`、`reinforce_plus_plus`、`reinforce_plus_plus_baseline`、`rloo`、`rloo_vectorized`；`algorithm.gamma` / `algorithm.lam` 是 GAE 的 $\gamma$ 与 $\lambda$，LLM 场景取 1.0 / 0.95；`actor.clip_ratio` veRL 默认 0.2，企业全参按统一超参表用 **0.1**；`actor.ppo_epochs` 对应 $n_{\text{epoch}}$（企业区间 2~4），`critic.ppo_epochs` 默认跟随 actor；**轨迹数 = `data.train_batch_size` × `rollout.n`**；显存开关为 `actor.fsdp_config.param_offload` / `optimizer_offload`、`ref.fsdp_config.param_offload`、`enable_gradient_checkpointing`（上文命令行里 `actor` / `rollout` / `ref` 均指 `actor_rollout_ref.` 下的同名子项）。

---

## 4. 训练系统架构与显存分区

```mermaid
flowchart TD
    C["命令行参数<br/>code/train_ppo.py --help"] --> E["训练入口 main()"]
    E --> D["数据层<br/>prompt 池 / 偏好对 / 回放集"]
    E --> P["policy π_θ（可训）"]
    E --> V["value V_ψ（可训）"]
    E --> R["reward r_φ（冻结）"]
    E --> F["ref π_ref（冻结）"]
    E --> G["rollout 引擎<br/>批量生成 + KV Cache"]
    G --> P
    P --> S["打分 / KL / GAE / loss"]
    R --> S
    F --> S
    V --> S
    S --> O["分布式更新 FSDP / ZeRO"]
    O --> W["监控 11 项 + checkpoint"]
    W -->|"续训"| E
```

### 4.1 显存估算公式

**模型状态（混合精度 AdamW，bf16 前向/反向 + fp32 主权重）**：

$$M_{\text{state}} = \underbrace{2d}_{\text{bf16 权重}} + \underbrace{4d}_{\text{fp32 主权重}} + \underbrace{4d}_{\text{Adam }m} + \underbrace{4d}_{\text{Adam }v} + \underbrace{2d}_{\text{bf16 梯度}} = 16d\ \text{bytes}$$

代入 $d = 7\times10^9$：$M_{\text{state}} = 1.12\times10^{11}$ bytes $\approx 112$ GB（十进制）$\approx 104$ GiB。**全参 7B 的策略模型状态就超过一张 80GB 卡的容量**，全参 PPO 必须多卡切分，或改用 LoRA。

**KV Cache（rollout 阶段）**：$M_{\text{kv}} = 2 \cdot n_{\text{layers}} \cdot n_{\text{kv\_heads}} \cdot d_{\text{head}} \cdot L \cdot B \cdot \text{bytes}$。示例（教学模拟口径：32 层、8 个 KV 头、head_dim 128、$L=1024$、$B=128$、bf16）：$M_{\text{kv}} \approx 17$ GB。

**激活显存**（无重算）：$M_{\text{act}} \approx B \cdot L \cdot h \cdot n_{\text{layers}} \cdot \kappa$，$\kappa$ 随实现（是否融合算子、是否用 FlashAttention）变化很大，**必须实测**；开启梯度检查点后只需保存层边界激活，$M_{\text{act}} \approx 2 \cdot B \cdot L \cdot h \cdot n_{\text{layers}}$ 加单层重算峰值。

> **梯度检查点到底省什么**：它省的是**激活显存**，不省权重、梯度与优化器状态。节省比例随序列长度与 micro-batch 变化——长序列时激活占比高，收益明显；短序列小 batch 时收益有限。代价是反向阶段重算一次前向，吞吐下降幅度需在自己的硬件上实测（对比 `throughput_tok_s`）。

### 4.2 两种摆法

| 方案 | 硬件 | 显存分区 | 约束 |
| --- | --- | --- | --- |
| 一 · LoRA PPO | 单卡 80GB | policy 基座 bf16 ≈ 14GB；LoRA 参数/梯度/优化器 < 1GB；激活 + KV Cache ≈ 10~20GB（随 $B \cdot L \cdot K$ 变化）；value head ≈ 1GB；ref / reward 冻结后 CPU offload | K 与 `max_new_tokens` 要收着取 |
| 二 · 全参 PPO | 4×80GB | 卡 0/1：FSDP/ZeRO-3 切片，policy 状态 ≈112GB → 约 28GB/卡；卡 2：ref ≈ 14GB；卡 3：reward ≈ 14GB；rollout 与训练分阶段调度 | rollout 与训练要错峰 |

**单卡 24GB** 只能 LoRA/QLoRA + offload + 梯度检查点（全参不可行，模型状态 112GB）；ref/reward 只做前向，bf16 常驻约 14GB/个，offload 到 CPU 比切 policy 更划算。

---

## 5. 关键逻辑与实现

### 5.1 分布式策略选择

| 场景 | 策略 | 理由 |
| --- | --- | --- |
| 7B 全参 4 卡 | FSDP / ZeRO-3 | 优化器状态是显存大头，切片最划算 |
| 70B 级 | TP + PP + ZeRO-1 | 单层放不下，必须切张量 |
| LoRA 单卡 | 无并行 + offload | 可训参数少，无需通信开销 |
| rollout 吞吐瓶颈 | 独立 rollout 引擎 + 权重同步 | 生成与训练解耦，避免互相阻塞 |

**TP 的通信代价（常见误解）**：TP 不是「每步多一次 all-reduce」。Megatron 式张量并行在**每一层**都会引入 all-reduce：前向在 attention 输出与 MLP 输出各一次，反向在对应位置同样各一次。32 层 Transformer 单步 fwd+bwd 合计约 $4 \times 32 = 128$ 次 TP 组内 all-reduce。**单卡放得下就不要上 TP**。

### 5.2 配置驱动的训练入口（教学实现）

`code/train_ppo.py` 用 transformers 手写最小 PPO 循环，不依赖已移除的 API：

```python
import torch

def main(cfg):
    """cfg: argparse 解析后的参数对象，字段见 `python code/train_ppo.py --help`。"""
    set_seed(cfg.seed)
    init_distributed(cfg.dist)

    policy, value, ref, reward = build_models(cfg)   # policy/value 可训，ref/reward 冻结
    freeze(ref); freeze(reward)                      # requires_grad_(False) 且不进优化器参数组

    if cfg.lora:
        # LoRA target 统一覆盖 attention + MLP 全部线性层，全套不再出现 q/v-only
        apply_lora(policy, r=cfg.lora_r, alpha=2 * cfg.lora_r, dropout=cfg.lora_dropout,
                   targets=['q_proj', 'k_proj', 'v_proj', 'o_proj',
                            'gate_proj', 'up_proj', 'down_proj'])
    if cfg.offload:
        cpu_offload(ref, reward)

    optim, sched = build_optim(policy, value, cfg)
    sampler = PromptSampler(cfg.prompts, seed=cfg.seed)
    step, data_hash = resume(cfg.resume, policy, value, optim, sched, sampler, cfg)

    while step < cfg.max_steps:
        prompts = sampler.next_batch(cfg.batch_size)                  # [B]
        seq, logp_old, mask = rollout(policy, prompts, K=cfg.num_generations)
        # seq / logp_old / mask 均为 [B*K, L]；mask 中 1 = 有效 token
        loss, metrics = compute_ppo_loss(policy, value, ref, reward, seq, logp_old, mask, cfg)

        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params(policy, value), cfg.max_grad_norm)
        optim.step()
        sched.step()

        log(metrics)                                                  # 监控 11 项
        if guard(metrics, cfg.gates):                                # KL / 分布护栏
            restore_last_good(cfg.best_ckpt)
            break

        step += 1                                                     # 步数必须在存档之前递增
        if step % cfg.ckpt_every == 0:
            save_all(f'{cfg.output_dir}/ckpt_{step}.pt',
                     policy, value, optim, sched, sampler, step, data_hash, cfg)
```

**三处最容易接错**：① `compute_gae` 必须倒序递推（见第 06 篇）；② 优势归一化只 mask 有效 token；③ `save_all` 要含优化器、调度器、采样器与 RNG。


### 5.3 全量存档与续训

```python
import os
import torch


def save_all(path, policy, value, optim, sched, sampler, step, data_hash, cfg):
    """全量存档：权重 + 优化器 + 调度器 + 采样器 + RNG + 步数 + 数据哈希 + 配置。"""
    torch.save({
        'policy': policy.state_dict(), 'value': value.state_dict(),
        'optim': optim.state_dict(),   'sched': sched.state_dict(),
        'sampler': sampler.state_dict(),
        'rng': torch.get_rng_state(),       # 采样与 dropout 的随机性，别漏
        'step': step, 'data_hash': data_hash, 'cfg': cfg,
    }, path)


def resume(path, policy, value, optim, sched, sampler, cfg):
    """把存档 load 回调用方传入的同一批对象；返回 (start_step, data_hash)。

    无存档时返回 (0, 当前数据哈希)。
    """
    if path is None or not os.path.exists(path):
        return 0, compute_data_hash(cfg.data)

    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    for obj, key in ((policy, 'policy'), (value, 'value'), (optim, 'optim'),
                     (sched, 'sched'), (sampler, 'sampler')):
        obj.load_state_dict(ckpt[key])
    torch.set_rng_state(ckpt['rng'])

    cur_hash = compute_data_hash(cfg.data)
    if ckpt['data_hash'] != cur_hash:
        # 不用 assert：python -O 下 assert 会被剥离
        raise RuntimeError(f'数据集快照已变更：存档={ckpt["data_hash"]} 当前={cur_hash}；'
                           '请显式确认后再续训，否则结论不可复现')
    return ckpt['step'], ckpt['data_hash']
```

### 5.4 监控清单（固定 11 项，与第 19 篇一致）

`reward` · `approx_kl` · `clip_fraction` · `value_loss` · `grad_norm` · `len_p50` · `len_p95` · `distinct_ngram` · `chosen_logp` · `throughput_tok_s` · `gpu_mem_peak`

`chosen_logp` 只在 DPO / RM 阶段有意义，PPO 阶段记 `N/A`；`approx_kl` 用 k3 估计器（`approx_kl(logp, logp_ref, mask)`，定义在 `code/common.py`），不要对 k1 取绝对值（会系统性高估）。

---

## 6. 业务实战：4×80GB 全参 PPO

| 项 | 配置 |
| --- | --- |
| 并行 | FSDP（policy + value），ref / reward 各占 1 卡常驻 |
| 精度 | bf16 autocast + fp32 主权重；logprob / KL 升 fp32 |
| 显存优化 | 梯度检查点、KV Cache 分页、`max_new_tokens=512` |
| Rollout | 批量 128 prompt × K=4，生成与训练分阶段调度 |
| 监控 | 每 step 打 11 项指标，`approx_kl` > 0.05 自动早停 |
| 续训 | 每 50 step 全量存档，保留最近 3 个 + 最佳 tag |

**【教学模拟案例】** 故障数字为示例口径，用于演示排障方法，非真实实测。**故障复盘**：训练到 step 120 因集群调度中断，续训后 reward 曲线突跳、KL 抖动。定位：只保存了模型权重，优化器动量、采样器位置与 RNG 全丢，等于换了数据顺序接着训。处置：改用 `save_all`；续训先跑 20 条固定探针验证曲线连续；把 `data_hash` 写进存档防止数据集被替换。**结论：续训正确性验证要写进流程，不能只看「能不能加载」。**

**性能基线**：记录 `throughput_tok_s` 与 `gpu_mem_peak`，任何改动（升 K、换框架、加回放、开梯度检查点）都对比这两个数。

---

## 7. 常见坑与排障清单

| # | 现象 | 根因 | 处置 |
| --- | --- | --- | --- |
| 1 | OOM 出现在 backward 而非 forward | 优化器状态 + 激活峰值 | ZeRO-3 / 梯度检查点 / 减小 micro-batch |
| 2 | OOM 出现在 rollout | KV Cache 随 $L \times B \times K$ 增长 | 减 K、限 `max_new_tokens`、分页 KV Cache |
| 3 | 多卡吞吐反而更低 | TP 通信开销大于收益 | 单卡放得下就别切，或改 FSDP |
| 4 | 续训曲线不连续 | 只存权重，丢优化器/调度器/采样器/RNG | `save_all` + 固定探针验证 |
| 5 | ref / reward 被更新 | 没 freeze 或进了参数组 | `requires_grad_(False)` + 查 `param_groups` |
| 6 | 数据加载拖慢 GPU | 每步同步读盘/分词 | 预分词缓存、多进程 DataLoader、pinned memory |
| 7 | bf16 下出 nan | 概率计算未升 fp32 | logprob / KL / loss 归一化回 fp32 |
| 8 | 日志只有 loss，出事查不动 | 监控项不全 | 固定打 11 项 + 定期全量存档 |
| 9 | 显存估算与实测差很远 | 忘了算优化器状态或 KV Cache | 用 4.1 三条公式重算，实测校准 |
| 10 | 照旧教程写已移除/已改名 API | TRL 的 PPO 训练器与配置类、`rpo_alpha`、`use_logits_to_keep`、`rloo_k`、`cliprange` | 经典 PPO 走 veRL；教学实现用 `code/train_ppo.py`；其余按 3.3 / 3.5 改名 |

---

## 8. 实战任务与验收标准

| 级别 | 任务 | 验收标准 |
| --- | --- | --- |
| 必做 | 用 `code/train_ppo.py --dry_run` 跑通单卡 LoRA PPO 冒烟 | 11 项监控齐全，能出四条曲线 |
| 必做 | 实现 `save_all` / `resume` 并演示中断续训 | 固定探针曲线与中断前连续；改数据哈希能报错 |
| 必做 | 用 4.1 公式估算自己模型规模的显存，与实测对比 | 给出估算值、实测值与偏差来源 |
| 进阶 | 对比开/关梯度检查点的显存与吞吐 | 提交 `gpu_mem_peak` 与 `throughput_tok_s` 对比表 |
| 挑战 | 定位一次真实 OOM 并给出两步以上优化 | 说明峰值出现在 rollout 还是 backward 及依据 |

**交付物**：《训练工程手册》、监控面板截图、显存与吞吐基线表。

---

## 9. 小结与自检题

**小结**

1. 框架选型本质是选谁管显存与 rollout 调度：教学用 TRL，大规模 RL 用 veRL，LoRA 起步用 LLaMA-Factory。**TRL 已移除经典 PPO 的训练器与配置类，经典 PPO 走 veRL。**
2. 全参 7B 模型状态约 112GB（$16d$ 口径），单张 80GB 卡放不下；四模型常驻是 PPO 显存根因，LoRA + offload + 梯度检查点是标准三件套。梯度检查点只省激活显存，代价是重算一次前向。
3. TP 每层前向反向都引入 all-reduce（32 层单步约 128 次），单卡放得下就别切。
4. checkpoint 必须含权重、优化器、调度器、采样器、RNG、step、数据哈希、配置；监控固定 11 项（含 `chosen_logp`）。

**自检题**

1. PPO 单卡 OOM，先判断峰值出现在哪？
   > 要点：rollout 峰是 KV Cache（随 $L \times B \times K$ 增长）；backward 峰是优化器状态与激活。两者处置不同。
2. checkpoint 只存权重会有什么后果？
   > 要点：丢优化器动量、调度器状态、采样器位置与 RNG，续训数据顺序改变，曲线不连续甚至退化。
3. 为什么单卡能放下时不建议 TP？
   > 要点：TP 每层前向反向都引入 all-reduce（32 层单步约 128 次），通信成本可能超过切分收益。
4. 为什么 7B 全参 PPO 放不进单张 80GB 卡？
   > 要点：混合精度 AdamW 的模型状态是 $16d \approx 112$GB（bf16 权重 14G + fp32 主权重 28G + Adam m/v 56G + bf16 梯度 14G），已超过 80GB，还没算激活与 KV Cache。
5. 上线前为什么要记录 tok/s 与显存峰值？
   > 要点：算法改动可能让效果涨但成本翻数倍，需要基线才能做总成本决策（呼应第 15 篇预算公式）。
---

## 参考资料

- [TRL 官方文档](https://huggingface.co/docs/trl/index) — 现行 trainer 清单与版本口径。
- [TRL SFTTrainer](https://huggingface.co/docs/trl/sft_trainer) — 数据格式、loss mask、packing。
- [TRL GRPOTrainer](https://huggingface.co/docs/trl/grpo_trainer) — reward 签名、`loss_type`、`scale_rewards`。
- [TRL RLOOTrainer](https://huggingface.co/docs/trl/rloo_trainer) — 0.22.0 起的参数改名对照。
- [veRL 仓库](https://github.com/verl-project/verl) — `main_ppo` 入口与 PPO 配置项。
- [LLaMA-Factory 仓库](https://github.com/hiyouga/llamafactory) — `llamafactory-cli train`、`dataset_info.json`。
- [PyTorch FSDP 文档](https://pytorch.org/docs/stable/fsdp.html) — 全参训练分片策略。
- [vLLM 文档](https://docs.vllm.ai/en/latest/) — rollout 引擎与分页 KV Cache。
