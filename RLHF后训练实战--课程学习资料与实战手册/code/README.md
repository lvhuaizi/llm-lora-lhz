# code/ —— 手册配套可运行脚本

本目录是《RLHF 后训练实战》手册正文引用的**真实脚本**，全部基于 `_API核实.md` 核实的现行 API：
TRL v1.19（`SFTTrainer` / `RewardTrainer` / `DPOTrainer` / `GRPOTrainer`）+ transformers。
**TRL 已移除 `PPOTrainer` / `PPOConfig`**，经典 PPO 用 `code/train_ppo.py`（transformers 手写最小循环）。

安装：

```bash
pip install -r code/requirements.txt
```

所有脚本都支持 `--dry_run`：**完全离线**，用 `transformers` 的 config 现场构造一个极小随机模型
（2 层、hidden 64 的 Qwen2 风格 CausalLM / SequenceClassification）与内置玩具数据，在 CPU 上跑 2~3 步，
**不下载任何 HuggingFace 权重**，用来验证脚本真的能跑。

```bash
python code/train_sft.py --dry_run
python code/train_rm.py --dry_run
python code/train_dpo.py --dry_run
python code/train_ppo.py --dry_run
python code/train_grpo.py --dry_run
python code/best_of_n.py --dry_run
python code/eval_winrate.py --dry_run
```

`--help` 在未安装 trl/peft 的机器上也能正常打印（依赖是延迟导入的）。

---

## 1. `common.py` —— 共享工具

| 函数 | 作用 |
| --- | --- |
| `masked_mean(x, mask)` | mask 内均值，mask 全 0 时返回 0（不产生 NaN） |
| `sequence_logprob(logits, labels, mask)` | 逐 token logp `[B, L]`，对齐到 `labels` 下标（内部右移一位）；mask 已含 prompt mask |
| `approx_kl(logp, logp_ref, mask)` | **k3** 估计器 `exp(Δ)−1−Δ`，非负，**用于监控**；返回逐 token 张量，标量口径 `masked_mean(approx_kl(...), mask)` |
| `approx_kl_k1(logp, logp_ref, mask)` | **k1** 估计器 `logπθ − logπref`，无偏可负，**用于 reward 惩罚项** |
| `compute_gae(rewards, values, mask, gamma=1.0, lam=0.95)` | 倒序递推 GAE；`values` 形状 **`[B, L+1]`**（含 bootstrap 位）；返回 `(adv, returns)`，padding 位清零 |
| `wilson_ci(p, n, z=1.96)` | Wilson 置信区间 `(low, high)` |
| `sha256_text(s)` | 文本 sha256，用于护栏集/训练集哈希隔离（门禁 G7） |
| `distinct_ngrams(texts, n=4)` | distinct-n，多样性护栏（门禁 G4） |
| `build_toy_sft_dataset()` / `build_toy_pref_dataset()` / `build_toy_prompt_dataset()` | 内置 12 条玩具数据，不依赖外网数据集 |
| `build_toy_tokenizer()` / `build_tiny_causal_lm()` / `build_tiny_reward_model()` | `--dry_run` 用的离线极小分词器与模型 |
| `judge_answer` / `format_score` / `rule_score` / `RewardModelScorer` | 判题器与打分器，GRPO / PPO / best_of_n 共用 |

所有张量函数的 mask 形状恒为 `[B, L]`，**prompt 位与 padding 位都是 0**，只有回答有效 token（含 EOS）为 1。

---

## 2. `train_sft.py` —— 指令微调

TRL `SFTTrainer` + `SFTConfig(completion_only_loss=True)`，loss 只算回答部分。

数据格式（会话式 prompt-completion）：

```json
{"prompt": [{"role": "user", "content": "..."}],
 "completion": [{"role": "assistant", "content": "..."}]}
```

```bash
python code/train_sft.py --model_name_or_path Qwen/Qwen2.5-0.5B-Instruct \
    --dataset_name trl-lib/Capybara --output_dir out-sft --num_train_epochs 1
python code/train_sft.py --model_name_or_path Qwen/Qwen2.5-0.5B-Instruct \
    --output_dir out-sft-lora --use_lora --lora_r 32
```

`--learning_rate` 缺省：全参 `2e-5`、LoRA `2e-4`（基准表第四节）。`--use_lora` 的 target 覆盖
attention + MLP 全部线性层（q/k/v/o/gate/up/down），不是 q/v-only。

---

## 3. `train_rm.py` —— 奖励模型

TRL `RewardTrainer` + `RewardConfig(center_rewards_coefficient=1e-2)`，
模型为 `AutoModelForSequenceClassification(num_labels=1)`，损失是 Bradley-Terry。

数据格式：显式 prompt 的会话式偏好数据 `{"prompt", "chosen", "rejected"}`。

```bash
python code/train_rm.py --model_name_or_path out-sft --output_dir out-rm
```

---

## 4. `train_dpo.py` —— 直接偏好优化

TRL `DPOTrainer` + `DPOConfig`：`beta` 默认 `0.1`、`loss_type=["sigmoid"]`（**是列表**）、
`--precompute_ref_log_probs` 可选。

```bash
python code/train_dpo.py --model_name_or_path out-sft --output_dir out-dpo --beta 0.1
python code/train_dpo.py --model_name_or_path out-sft --output_dir out-dpo --beta 0.05 --loss_type ipo
python code/train_dpo.py --model_name_or_path out-sft --output_dir out-dpo-lora --use_lora
```

注意：DPO 的 β 与 PPO 的 KL 系数 β 是两个不同超参；当前 `DPOConfig` **没有** `rpo_alpha` /
`use_logits_to_keep`，旧教程里的这两个参数不要写。

---

## 5. `train_ppo.py` —— 手写最小 PPO（教学实现）

`transformers` 手写四件套：policy（基座 + `nn.Linear` value head）/ ref（冻结）/ reward（RM 或规则打分器）/ value。
代码注释里的 `STEP 1~6` 与手册 06 篇公式一一对应：rollout → 打分 → GAE → clip → 更新 → KL 早停。

要点：
- 逐 token 奖励：RM 分放在**最后一个有效 token（EOS 位）**，逐位减 `β·k1` KL；
- `compute_gae` 的 `values` 为 `[B, L+1]`，bootstrap 位取 0（序列在 EOS 终止）；
- 优势在 mask 内归一化；`--aggregation {sequence,token}` 切换聚合方式
  （客服/摘要用 sequence，长 CoT/推理用 token）；
- KL 用 **k3** 监控；`--kl_threshold` 早停；`--beta_adapt` 开启动态 β
  （**滑动平均** KL 超阈值则 β×1.5，不是每步都调）；
- 每步记录长度 P50/P95 与 `clip_fraction`（门禁 G4 / 08 篇过优化监控）。

```bash
python code/train_ppo.py --model_name_or_path out-sft --ref_model_name_or_path out-sft \
    --reward_model out-rm --num_steps 50 --batch_size 8 --beta 0.02 --clip_eps 0.2 \
    --aggregation token --beta_adapt --kl_threshold 0.05 --output_dir out-ppo
```

`--dry_run` 用现场构造的极小随机 RM 当打分器，保证四件套全部走通、优势非零。
教学实现不做 minibatch 切分（同一批 rollout 整批更新 `n_epoch` 轮）。

---

## 6. `train_grpo.py` —— GRPO / RLVR

TRL `GRPOTrainer` + `GRPOConfig`。reward 函数是**判题器**（规则匹配数学答案 + 格式奖励），
签名遵循 TRL 规范：`prompts, completions, completion_ids, trainer_state, **kwargs -> list[float]`，
数据集的 `answer` 列会作为关键字参数传入。

默认值：`loss_type="dapo"`、`scale_rewards="none"`（Dr.GRPO 口径——**除以 std 会引入题目难度偏置**）。

```bash
python code/train_grpo.py --model_name_or_path out-sft --output_dir out-grpo \
    --num_generations 8 --beta 0.02 --loss_type dapo --scale_rewards none \
    --max_completion_length 512 --mask_truncated_completions
```

有效 batch（`per_device_train_batch_size × gradient_accumulation_steps`）必须能被 `--num_generations` 整除。

---

## 7. `best_of_n.py` —— 拒绝采样 / RFT 数据合成

每个 prompt 采样 K 条 → 打分 → **按分数降序排序后**取 Top-N → 相似度 > 阈值（默认 0.9）去重 →
写出 RFT jsonl（会话式 prompt-completion，可直接喂 `code/train_sft.py`，兑现 05→13 篇的数据交付）。

```bash
python code/best_of_n.py --model_name_or_path out-sft --reward_model out-rm \
    --k 4 --top_n 2 --sim_threshold 0.9 --rounds 2 --output out-bon/rft.jsonl
python code/train_sft.py --dataset_name json --dataset_split train ...   # 用合成数据回训
```

- `--rounds` 默认 2、上限 3；轮与轮之间不插训练时等价于扩大候选池。
- 去重阈值方向：**调低 = 收紧去重**。
- 输出每行带 `score` / `round` / `prompt_sha256`，便于溯源与哈希隔离。

---

## 8. `eval_winrate.py` —— 双向盲评 win rate

位置交换消除位置偏置、平局计 0.5、**不一致样本计平局不剔除**、Wilson CI、样本量门禁（默认 n≥500）、
输出 JSON 报告与门禁判定（门禁 G6：win rate ≥55% 且 95% CI 下界 >50%）。

输入 jsonl（每行一对回答，判定为**位置口径**）：

```json
{"id": "p1", "first": "first", "second": "second"}
```

- `first`：展示顺序 (A 在前, B 在后) 时评审的判定；`second`：展示顺序 (B 在前, A 在后) 时的判定。
- 取值 `first` / `second` / `tie`，表示「前面那条更好 / 后面那条更好 / 平局」。

```bash
python code/eval_winrate.py --judgments judge.jsonl --output out-eval/winrate_report.json \
    --model_a_name sft --model_b_name ppo --n_min 500
```

`--dry_run` 合成 600 条带位置偏置与不一致样本的评审数据。合成数据的真实胜率约 60%，
但**不一致样本计平局会拉低实测胜率**，所以默认落在门禁边界附近（不通过），这是刻意保留的教学现象。

---

## 显存建议（16 篇口径）

全参 7B bf16 混合精度 AdamW 单模型（policy）约：
权重 14G + fp32 主权重 28G + AdamW m/v 56G + 梯度 14G ≈ **112 GB**，7B 全参 PPO 四模型常驻需要多卡或 LoRA/offload。

估算公式（不要拍数字，按自己的模型与序列长度算）：

```
权重显存      = 参数量 × 2（bf16）
优化器状态    = 参数量 × (4 主权重 + 4 m + 4 v)
梯度          = 参数量 × 2
KV Cache      = 2 × layers × kv_heads × head_dim × seq_len × batch × bytes_per_elem
rollout 显存  ≈ KV Cache + logits（batch × seq_len × vocab × 4）
```

| 场景 | 建议 |
| --- | --- |
| 7B 全参 SFT | 8×A100/H100 80G，或单卡 24G 走 LoRA/QLoRA |
| 7B 全参 PPO 四模型 | 多卡 + FSDP/ZeRO-3 + offload；生产用 veRL |
| 0.5B 教学实验 | 单卡 24G 可跑全参 SFT/RM/DPO；PPO 建议 LoRA |
| CPU 冒烟 | 全部脚本的 `--dry_run`（极小随机模型，几秒内跑完） |

## 数据格式速查

| 脚本 | 需要的列 |
| --- | --- |
| `train_sft.py` | `prompt` + `completion`（会话式 messages 列表） |
| `train_rm.py` / `train_dpo.py` | `prompt` + `chosen` + `rejected`（会话式） |
| `train_ppo.py` / `train_grpo.py` / `best_of_n.py` | `prompt`（会话式）+ 可选 `answer`（规则打分/判题器用） |
| `eval_winrate.py` | `id` + `first` + `second`（位置口径判定） |

缺省不传 `--dataset_name` 时，全部脚本使用 `common.py` 内置的 12 条玩具数据，不访问外网。
