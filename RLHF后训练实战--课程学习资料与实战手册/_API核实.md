# API 核实清单（2026-12 核实，供 code/ 脚本与 15/16/17/19 篇引用）

> 核实方式：Context7 官方文档库（/huggingface/trl、/hiyouga/llamafactory、/verl-project/verl）+ GitHub Releases 页面。
> 标注「未核实」的条目不得写进正文当事实。核实日期：2026-12-07。

## 0. 最重要的结论

**现行 TRL 已移除 `PPOTrainer` / `PPOConfig`。** Context7 检索 TRL 源码与文档时明确返回「PPOTrainer was removed」。最新版本 **v1.19.0（2026-11-25 发布）**。
- 具体在哪个版本移除：未核实（不要写版本号）。
- 影响：16 篇原稿「TRL PPOTrainer/PPOConfig 实现」整段作废。经典四模型 PPO（带 value model）现在走 **veRL** 或 OpenRLHF；TRL 内的在线 RL 是 **RLOOTrainer / GRPOTrainer / AsyncGRPO**。
- 教学实现：`code/train_ppo.py` 用 transformers 手写最小 PPO 循环（对应 06 篇公式），不依赖已移除的 API。

## 1. TRL — SFTTrainer / SFTConfig

来源：https://huggingface.co/docs/trl/sft_trainer 、https://huggingface.co/docs/trl/dataset_formats

- 数据格式四种：`{"text": ...}`；`{"messages": [...]}`（会话式语言建模）；`{"prompt": ..., "completion": ...}`；会话式 prompt-completion。
- `completion_only_loss: bool | None = None`：None 时 prompt-completion 数据集默认只算 completion，language modeling 数据集算全序列。
- `assistant_only_loss: bool = False`：只对会话数据的 assistant 轮算 loss。**要求 chat template 含 `{% generation %}`/`{% endgeneration %}`**；TRL 会为已知模型族（Qwen3、Llama 3.x、DeepSeek、Gemma、GLM、SmolLM2、Phi-4 等）自动打补丁。
- `max_length` 默认 1024；`packing=True`（默认 BFD 策略，隐含 `padding_free`，需要 FlashAttention）；`padding_free=True`。
- 最小用法：

```python
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

trainer = SFTTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    args=SFTConfig(output_dir="out-sft", max_length=1024, completion_only_loss=True),
    train_dataset=load_dataset("trl-lib/kto-mix-14k", split="train"),
)
trainer.train()
```

## 2. TRL — RewardTrainer / RewardConfig

来源：https://huggingface.co/docs/trl/reward_trainer

- 偏好数据四种格式：标准/会话式 × 隐式/显式 prompt（`chosen`/`rejected`，可选 `prompt`）。会话式自动套 chat template。
- 损失：$\mathcal{L}=-\mathbb{E}[\log\sigma(r_\theta(x,y^+)-r_\theta(x,y^-))]$（Bradley-Terry）。
- `center_rewards_coefficient`：BT 模型欠定（全体加常数不变），该辅助项把分数拉回零均值，来自 arXiv:2312.09244，推荐值 `1e-2`。
- 奖励模型用 `AutoModelForSequenceClassification.from_pretrained(..., num_labels=1)`。

```python
from datasets import load_dataset
from trl import RewardTrainer

trainer = RewardTrainer(
    model="Qwen/Qwen3-0.6B",
    train_dataset=load_dataset("trl-lib/ultrafeedback_binarized", split="train"),
)
trainer.train()
```

## 3. TRL — DPOTrainer / DPOConfig

来源：https://huggingface.co/docs/trl/dpo_trainer

- `loss_type` **是列表**，默认 `["sigmoid"]`；可选 `sigmoid` / `hinge` / `ipo` / `exo_pair` / `nca_pair` / `robust` / `bco_pair` / `sppo_hard` / `aot` / `aot_unpaired` / `apo_zero` / `apo_down` / `discopop` / `sft` / `sigmoid_norm` / `udpo`；**无 `kto_pair`**（KTO 用 `KTOTrainer`）；`loss_weights` 配对。
- `beta` 默认 `0.1`；官方 help 原文：「Higher β means less deviation from the reference model」；`loss_type="ipo"` 时 beta 即论文的 τ。
- `precompute_ref_log_probs: bool = False`、`precompute_ref_batch_size`；`max_length` 默认 1024；`truncation_mode="keep_start"`；`learning_rate` 默认 1e-6；`label_smoothing` 默认 0；`f_divergence_type="reverse_kl"`。
- **当前 DPOConfig 中不存在 `rpo_alpha`、`use_logits_to_keep`、`max_prompt_length`**（本机 trl 1.19.0 源码/dataclass 字段实测无匹配）——旧教程里的这些参数不要写。
- 数据格式：`{"prompt","chosen","rejected"}`（推荐显式 prompt）或隐式 prompt；会话式为 messages 列表。

```python
from trl import DPOConfig
args = DPOConfig(loss_type=["sigmoid"], beta=0.1, learning_rate=1e-6,
                 per_device_train_batch_size=64, precompute_ref_log_probs=True)
```

## 4. TRL — GRPOTrainer / GRPOConfig

来源：https://huggingface.co/docs/trl/grpo_trainer 、trl/trainer/grpo_config.py

- reward 函数签名（必须用 `**kwargs` 兜底）：`prompts`、`completions`、`completion_ids`、`trainer_state`、`log_extra`、`log_metric`，以及数据集除 `prompt` 外的所有列；**返回 list[float]**。多个 reward 函数时按 `reward_weights` 加权求和（None = 等权 1.0）。
- `loss_type` 默认 **`"dapo"`**；可选 `grpo` / `dr_grpo` / `dapo` / `bnpo` / `cispo` / `sapo` / `luspo` / `vespo`。官方说明：`grpo` 按序列长度归一化，有长度偏置，不推荐；`dapo` 按全局累积 batch 的活跃 token 数归一化；`dr_grpo` 按全局常数（= `max_completion_length`）归一化。
- `scale_rewards` 默认 **`"group"`**（组内除以 std）；可选 `"batch"`（PPO Lite）；`False`/`"none"`。官方原文：Dr. GRPO 建议不做缩放，**除以 std 会引入题目难度偏置**——这正是 09 篇必须纠正的错误断言。
- `beta` 默认 `0.0`（0.0 时不加载参考模型，省显存）；DeepSeek-R1 用 0.001。
- `num_generations` 默认 8（有效 batch 必须能被它整除）；`max_completion_length` 默认 512；`num_iterations` 默认 1；`temperature` 默认 1.0；`top_p` 默认 1.0。
- `importance_sampling_level`：`"token"`（默认）或 `"sequence"`（GSPO，序列级更稳）。
- `mask_truncated_completions`（DAPO 建议开启，避免被截断的 completion 被误罚）。
- vLLM：`use_vllm=True`、`vllm_mode="colocate"|"server"`。
- Agentic：`GRPOTrainer` **构造参数** `tools` / `environment_factory` / `rollout_func` + `GRPOConfig.max_tool_calling_iterations`（多轮工具调用 RL）；另有 `AsyncGRPO`。注意 `environment_factory` 不是 `GRPOConfig` 字段（本机 dataclass 字段实测）。
- DeepSeek-R1 复现配置（官方 paper_index）：`loss_type="grpo", beta=0.001, epsilon=10.0, num_generations=16, max_completion_length=32768, steps_per_generation=16`。

```python
from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer

def reward_len(completions, **kwargs):
    return [-abs(20 - len(c[0]["content"])) for c in completions]

trainer = GRPOTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    reward_funcs=reward_len,
    args=GRPOConfig(output_dir="out-grpo", max_completion_length=512),
    train_dataset=load_dataset("trl-lib/DeepMath-103K", split="train"),
)
trainer.train()
```

## 5. TRL — RLOOTrainer / RLOOConfig（0.22.0 重写后）

来源：https://huggingface.co/docs/trl/rloo_trainer

| 旧（≤0.21.x） | 新（≥0.22.0） |
| --- | --- |
| `rloo_k` | `num_generations` |
| `cliprange` | `epsilon` |
| `kl_coef` | `beta` |
| `num_ppo_epochs` | `num_iterations`（默认 1） |
| `num_mini_batches` | `steps_per_generation` |
| `normalize_reward` | `normalize_advantages`（True = REINFORCE++ 全局优势归一化） |
| `response_length` | `max_completion_length`（默认 512） |
| `token_level_kl` | **已移除**（KL 只在序列级计算） |
| `stop_token` / `stop_token_id` / `missing_eos_penalty` | **已移除**（后者用自定义 reward 函数检查 `completion_ids` 里的 eos） |
| Trainer：`config` / `policy` / `ref_policy` / `data_collator` | `args` / `model` / 参考模型自动由 model 创建 / 已移除 |
| Trainer：`reward_model` | `reward_funcs`（同时支持奖励模型与自定义函数） |

```python
from trl import RLOOTrainer, RLOOConfig
trainer = RLOOTrainer(model="Qwen/Qwen2.5-7B", args=RLOOConfig(use_vllm=True, vllm_mode="server"),
                      reward_funcs=accuracy_reward, train_dataset=dataset)
trainer.train()
```

## 6. TRL — 其他

- 现役 trainer：SFTTrainer、RewardTrainer、DPOTrainer、GRPOTrainer、KTOTrainer、RLOOTrainer、**DistillationTrainer**（on-policy 蒸馏；v1.19 支持 teacher 字典 + `teacher_id` 列，并支持 `environment_factory`）。
- 实验性（`trl.experimental`，API 不稳定）：OnlineDPO、ORPO、CPO、GKD 等。
- CLI 存在：`trl sft` / `trl dpo` / `trl grpo` / `trl rloo`，支持 `--model_name_or_path --dataset_name --output_dir`，RLOO/GRPO 另有 `--reward_funcs`，均支持 `--deepspeed <json>` 或 `--fsdp`，也支持 `--config xxx.yaml`。

```bash
trl sft  --model_name_or_path Qwen/Qwen2.5-0.5B --dataset_name trl-lib/Capybara --output_dir out-sft
trl dpo  --model_name_or_path Qwen/Qwen2.5-0.5B --dataset_name anthropic/hh-rlhf --output_dir out-dpo
trl grpo --model_name_or_path Qwen/Qwen2.5-0.5B --dataset_name HuggingFaceH4/Polaris-Dataset-53K \
         --reward_funcs accuracy_reward --deepspeed examples/deepspeed_configs/zero2.json
trl rloo --config rloo_config.yaml
```

## 7. LLaMA-Factory

来源：https://github.com/hiyouga/llamafactory （examples/README.md、data/README.md）

- 入口：`llamafactory-cli train <yaml>`（在 LLaMA-Factory 目录下执行）。
- YAML 键（官方 QLoRA SFT 示例原文）：`model_name_or_path`、`quantization_bit: 4`、`quantization_method: bnb`、`trust_remote_code`、`stage: sft`、`do_train: true`、`finetuning_type: lora`、`lora_rank`、`lora_target: all`、`dataset`、`template`、`cutoff_len`、`max_samples`、`preprocessing_num_workers`、`output_dir`、`logging_steps`、`save_steps`、`plot_loss`、`overwrite_output_dir`、`report_to`、`per_device_train_batch_size`、`gradient_accumulation_steps`、`learning_rate`、`num_train_epochs`、`lr_scheduler_type`、`warmup_ratio`、`bf16`、`ddp_timeout`、`val_size`、`per_device_eval_batch_size`、`eval_strategy`、`eval_steps`。
- stage 枚举在数据加载器中为 `Literal["pt","sft","rm","ppo","kto"]`（ppo 走 UnsupervisedDatasetProcessor）。官方 examples 明确给出 sft / reward / kto 的 LoRA 命令；**ppo 的示例 YAML 是否仍随仓库提供：未核实**——正文只写「stage 支持 ppo，示例以仓库 examples/ 为准」，不给具体 ppo YAML。
- 自定义数据必须在 `dataset_dir`（默认 `./data`）下的 `dataset_info.json` 注册：

```json
"my_sft": {
  "file_name": "data.json",
  "formatting": "sharegpt",
  "columns": {"messages": "conversations", "system": "system", "tools": "tools"}
}
```
（alpaca 格式则映射 `prompt`/`query`/`response`/`system`/`history`）

## 8. veRL（经典 PPO 的现行选择）

来源：https://github.com/verl-project/verl （docs/start/quickstart.rst、examples/ppo_trainer/README.md）

```bash
PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
 data.train_files=$HOME/data/gsm8k/train.parquet \
 data.val_files=$HOME/data/gsm8k/test.parquet \
 data.train_batch_size=256 data.max_prompt_length=512 data.max_response_length=512 \
 actor_rollout_ref.model.path=Qwen/Qwen2.5-0.5B-Instruct \
 actor_rollout_ref.actor.optim.lr=1e-6 \
 actor_rollout_ref.actor.ppo_mini_batch_size=64 \
 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
 actor_rollout_ref.rollout.name=vllm \
 actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
 actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
 actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
 actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
 critic.optim.lr=1e-5 critic.model.path=Qwen/Qwen2.5-0.5B-Instruct \
 critic.ppo_micro_batch_size_per_gpu=4 \
 algorithm.kl_ctrl.kl_coef=0.001 \
 trainer.logger=console trainer.n_gpus_per_node=1 trainer.nnodes=1 \
 trainer.save_freq=10 trainer.test_freq=10 trainer.total_epochs=15
```

- `algorithm.adv_estimator` 可选：`gae`、`grpo`、`reinforce_plus_plus`、`reinforce_plus_plus_baseline`、`rloo`、`rloo_vectorized`。
- `algorithm.gamma`、`algorithm.lam`（GAE 的 λ）；`actor_rollout_ref.actor.clip_ratio` 默认 0.2；`actor_rollout_ref.actor.ppo_epochs`；`critic.ppo_epochs` 默认跟随 actor。
- 全局 batch = `data.train_batch_size`；轨迹数 = `train_batch_size × actor_rollout_ref.rollout.n`。
- 显存开关：`actor_rollout_ref.actor.fsdp_config.param_offload` / `optimizer_offload`、`actor_rollout_ref.ref.fsdp_config.param_offload`、`enable_gradient_checkpointing`。
- 多轮工具：`actor_rollout_ref.rollout.multi_turn.tool_config_path` + `rollout.agent.default_agent_loop=tool_agent` + `data.return_raw_chat=True`。
- 数据为 parquet，含 `prompt` 列。

## 9. 写作时禁止的过时写法

| 禁止 | 原因 |
| --- | --- |
| `from trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead` | 已从 TRL 移除 |
| `PPOConfig(learning_rate=..., batch_size=..., mini_batch_size=...)` | 同上 |
| `trainer.step(prompts, responses, rewards)`（PPOTrainer 旧循环） | 同上 |
| `DPOConfig(rpo_alpha=...)`、`use_logits_to_keep` | 当前 DPOConfig 无此参数 |
| `RLOOConfig(rloo_k=..., cliprange=..., kl_coef=...)` | 0.22.0 起已改名 |
| `SFTConfig(dataset_text_field=..., max_seq_length=...)` 的旧教程组合 | 现行为 `max_length` 等；`dataset_text_field` 未在本次核实中出现 |
| `python run_4x80g.sh` | shell 脚本必须 `bash` 执行 |
