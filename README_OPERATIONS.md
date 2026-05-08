# Intent LoRA Project

基于 `SetFit/amazon_massive_intent_zh-CN` 的中文意图识别 LoRA 项目。

项目目标：

- 使用 `Qwen/Qwen3-4B` 做中文意图识别指令微调
- 使用 `LLaMA-Factory` 完成 SFT/LoRA 训练
- 使用统一的离线评测脚本输出 `accuracy / macro F1 / confusion matrix`
- 使用 `vLLM` 部署为 OpenAI 兼容推理服务

正式数据源：

- Hugging Face: `SetFit/amazon_massive_intent_zh-CN`

正式训练环境假设：

- Linux 服务器
- CUDA 可用
- `bf16` 可用
- 训练与部署环境分离

## 目录结构

```text
lora_project/
├─ configs/
├─ data/
│  ├─ dataset_info.json
│  ├─ processed/
│  └─ raw/
├─ scripts/
├─ environment.yml
└─ environment_vllm.yml
```

## 1. 环境准备

建议在 Linux 服务器上单独创建训练环境，并固定使用本地
`/root/autodl-tmp/LLaMA-Factory` 源码，不要混用旧的
`site-packages/llamafactory`。

```bash
conda env create -f environment.yml
conda activate lora-qwen35
```

然后把当前环境切到本地 `LLaMA-Factory` 源码：

```bash
cd /root/autodl-tmp/LLaMA-Factory
python -m pip uninstall -y llamafactory
python -m pip install -e .
python -m pip install -r requirements/metrics.txt
```

如果你已经有一个旧的 `lora-qwen35` 环境，通常不需要重建环境，
直接执行上面这组命令即可修正版本漂移问题。

如果你要单独部署 `vLLM`，建议和训练环境分离，单独创建推理环境：

```bash
conda env create -f environment_vllm.yml
conda activate vllm-qwen3-4b
```

这个环境只包含当前项目部署脚本实际需要的最小依赖：

- `vllm`
- `requests`

如果你要运行仓库里的 `bert-base-chinese` baseline 训练脚本，还需要确认
训练环境里已经安装 `tensorboard`，因为训练日志固定写到 `/root/tf-logs`。

如果当前 `lora-qwen35` 环境是旧环境，建议额外执行一次：

```bash
python -m pip install tensorboard
```

建议在训练或启动 Web UI 之前设置这些环境变量：

```bash
export USE_MODELSCOPE_HUB=1
export ALLOW_EXTRA_ARGS=true
export MODELSCOPE_CACHE=/root/autodl-tmp/.cache/modelscope
export HF_HOME=/root/autodl-tmp/.cache/huggingface
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
```

说明：

- `USE_MODELSCOPE_HUB=1`：通过魔搭拉取模型和数据。
- `ALLOW_EXTRA_ARGS=true`：允许 Web UI 的“额外参数”文本框传入额外训练参数。
- `MODELSCOPE_CACHE` / `HF_HOME`：把缓存统一放到 `autodl-tmp` 下，避免占满默认家目录。
- `CUDA_VISIBLE_DEVICES=0`：默认单卡启动 Web UI，最稳妥。
- `LD_LIBRARY_PATH=...`：优先使用 conda 环境里的 `libstdc++.so.6`，避免
  `CXXABI_1.3.15 not found` 这类运行库冲突。

建议在真正训练前做一次检查：

```bash
python -c "import llamafactory, transformers; print(llamafactory.__file__); print(transformers.__version__)"
python -c "import sqlite3; print(sqlite3.sqlite_version)"
```

## 2. 数据准备

主流程只使用官方 Hugging Face 数据集：

```bash
python scripts/prepare_dataset.py
```

执行完成后会生成：

- `data/processed/train.jsonl`
- `data/processed/validation.jsonl`
- `data/processed/test.jsonl`
- `data/processed/label_space.json`

数据格式统一为 OpenAI `messages` 风格，每行一个 JSON：

```json
{
  "messages": [
    {"role": "system", "content": "你是中文语音助手的意图识别模型。请根据用户输入判断唯一最合适的意图类别。只输出 JSON，格式为 {\"intent\": \"...\"}，不要输出额外解释。"},
    {"role": "user", "content": "请识别这句话的意图类别：\n星期五早上九点叫醒我"},
    {"role": "assistant", "content": "{\"intent\": \"alarm_set\"}"}
  ]
}
```

`dataset_info.json` 已经对齐当前 `LLaMA-Factory 0.9.3` 的 `sharegpt` 解析逻辑，包含：

- `messages` 列映射
- `role/content/user/assistant/system` 标签映射

说明：

- 当前脚本只保留官方 Hugging Face 数据源，不再维护 `local_csv` 的本地分支逻辑。
- 生成的数据划分直接沿用 `SetFit/amazon_massive_intent_zh-CN` 官方自带的
  `train / validation / test` split，不会额外重切。

## 3. 正式训练

正式训练配置文件：

- `configs/train_lora_qwen3_4b.yaml`

当前正式配置的关键约束：

- `model_name_or_path: Qwen/Qwen3-4B`
- `stage: sft`
- `finetuning_type: lora`
- `template: qwen3_nothink`
- `dataset: amazon_massive_intent_zh_openai_train`
- `eval_dataset: amazon_massive_intent_zh_openai_validation`
- `cutoff_len: 512`
- `learning_rate: 5e-5`
- `num_train_epochs: 2`
- `per_device_train_batch_size: 4`
- `gradient_accumulation_steps: 8`
- `save_steps: 50`
- `eval_steps: 50`
- `save_total_limit: 2`
- `load_best_model_at_end: true`
- `metric_for_best_model: eval_loss`
- `greater_is_better: false`
- `compute_accuracy: true`
- `enable_thinking: false`
- `lora_rank: 16`
- `lora_alpha: 32`
- `lora_dropout: 0.05`
- `lora_target: all`
- `bf16: true`

启动方式：

```bash
cd /root/autodl-tmp/lora_project
export USE_MODELSCOPE_HUB=1
llamafactory-cli train configs/train_lora_qwen3_4b.yaml
```

推荐使用完整的命令行启动方式，避免环境变量遗漏：

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate lora-qwen35

cd /root/autodl-tmp/lora_project

export USE_MODELSCOPE_HUB=1
export ALLOW_EXTRA_ARGS=true
export MODELSCOPE_CACHE=/root/autodl-tmp/.cache/modelscope
export HF_HOME=/root/autodl-tmp/.cache/huggingface
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PYTHONPATH=/root/autodl-tmp/LLaMA-Factory/src:${PYTHONPATH}

llamafactory-cli train configs/train_lora_qwen3_4b.yaml
```

如果需要后台运行：

```bash
nohup llamafactory-cli train configs/train_lora_qwen3_4b.yaml > train.log 2>&1 &
tail -f train.log
```

说明：

- 不要在 YAML 中写 `use_modelscope`
- 当前版本通过环境变量 `USE_MODELSCOPE_HUB=1` 切换到 ModelScope
- `template` 需要和当前本地 `LLaMA-Factory` 源码对齐为 `qwen3_nothink`
- 当前项目关闭 `enable_thinking`，且任务目标是输出结构化 intent JSON，因此默认使用
  `qwen3_nothink`，避免 reasoning template 的告警和额外行为。
- 正式训练参数应以服务器的 GPU、显存和驱动条件为准

如果你使用 LLaMA-Factory 图形界面训练，也可以，但界面里的参数需要严格对齐这份正式 YAML。

为了让图形界面直接识别这份配置，项目里额外放了一份 GUI 可见副本：

- `llamaboard_config/train_lora_qwen3_4b.yaml`

从 `lora_project` 目录启动 Web UI 后，这个文件会出现在 `config_path` 下拉里。

Web UI 建议从 `lora_project` 目录启动，这样 `dataset_dir: data`、`output_dir: outputs/...`
这类相对路径才能正确解析：

```bash
cd /root/autodl-tmp/lora_project
bash scripts/run_llamafactory_webui.sh
```

也可以手动启动：

```bash
cd /root/autodl-tmp/lora_project
export USE_MODELSCOPE_HUB=1
export ALLOW_EXTRA_ARGS=true
export MODELSCOPE_CACHE=/root/autodl-tmp/.cache/modelscope
export HF_HOME=/root/autodl-tmp/.cache/huggingface
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PYTHONPATH=/root/autodl-tmp/LLaMA-Factory/src:${PYTHONPATH}
llamafactory-cli webui
```

Web UI 里的“额外参数”文本框使用 JSON 格式。例如限制检查点保留数量：

```json
{"save_total_limit": 2, "overwrite_output_dir": true}
```

补充说明：

- `save_steps` 在 Web UI 里有单独滑块。
- `save_total_limit` 这类没有单独表单项的参数，放在“额外参数”里。
- `LLAMABOARD_ENABLED` 由 Web UI 启动训练时自动设置，不需要手动导出。

## 4. LoRA 导出与部署前准备

推荐部署 merge 后的模型，不建议直接把训练中的 adapter 目录交给 `vLLM`。

标准产物约定：

- 训练输出目录：`outputs/qwen3_4b_lora_server`
- merge 后模型目录：`outputs/qwen3_4b_lora_server_merged`

已补充的导出配置与脚本：

- `configs/export_merge_qwen3_4b.yaml`
- `scripts/export_merged_model.sh`

推荐导出命令：

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate lora-qwen35

cd /root/autodl-tmp/lora_project
bash scripts/export_merged_model.sh
```

如果你想直接走命令行：

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate lora-qwen35

cd /root/autodl-tmp/lora_project

export USE_MODELSCOPE_HUB=1
export MODELSCOPE_CACHE=/root/autodl-tmp/.cache/modelscope
export HF_HOME=/root/autodl-tmp/.cache/huggingface
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PYTHONPATH=/root/autodl-tmp/LLaMA-Factory/src:${PYTHONPATH}

llamafactory-cli export configs/export_merge_qwen3_4b.yaml
```

部署阶段统一使用 merge 后目录。

## 5. 离线评测

项目正式评测使用仓库自带脚本：

- `scripts/evaluate_intent.py`

这个脚本面向当前任务，统一输出：

- `intent exact match accuracy`
- `macro F1`
- `每类 intent 的 precision / recall / F1`
- `confusion matrix`

当前默认评测参数已经固化为：

- `template: qwen3_nothink`
- `max_new_tokens: 64`

评测 LoRA adapter：

```bash
python scripts/evaluate_intent.py \
  --model-name-or-path /root/autodl-tmp/.cache/modelscope/models/Qwen/Qwen3-4B \
  --adapter-name-or-path outputs/qwen3_4b_lora_server \
  --test-file data/processed/test.jsonl \
  --label-space-file data/processed/label_space.json \
  --output-dir eval/intent_eval
```

评测 merge 后模型：

```bash
python scripts/evaluate_intent.py \
  --model-name-or-path outputs/qwen3_4b_lora_server_merged \
  --test-file data/processed/test.jsonl \
  --label-space-file data/processed/label_space.json \
  --output-dir eval/intent_eval_merged
```

评测输出文件：

- `metrics.json`
- `summary.json`
- `predictions.jsonl`
- `per_intent_metrics.csv`
- `confusion_matrix.csv`
- `confusion_matrix.png`
- `per_intent_f1_bottom.png`

说明：

- 如果不手动传 `--template` 和 `--max-new-tokens`，脚本默认就会使用
  `qwen3_nothink` 和 `64`。

- `LLaMA-Factory` 自带 `eval` 更适合标准 benchmark/选择题任务
- 当前意图识别项目的正式评测不要依赖其内置 `eval`
- 训练阶段仍可使用 LLaMA-Factory 自带验证集 loss 监控训练过程

## 6. BERT Baseline

项目里额外提供了一个公平的 encoder-only 分类基线，使用
`bert-base-chinese` 在与 Qwen3-LoRA 相同的数据划分上训练和评测。

对应脚本：

- `scripts/train_bert_baseline.py`
- `scripts/evaluate_bert_baseline.py`
- `scripts/bert_baseline_common.py`

这套 baseline 的实现约束：

- 训练输入直接来自 `data/processed/train.jsonl` / `validation.jsonl`
- 测试输入直接来自 `data/processed/test.jsonl`
- 标签空间固定来自 `data/processed/label_space.json`
- 会强校验 `user.content` 的固定前缀
  `请识别这句话的意图类别：\n`
- 匹配后剥离此前缀，只把原始用户句子送入 encoder
- 训练输出目录默认是 `outputs/bert_baseline`
- TensorBoard 日志目录固定是 `/root/tf-logs`
- 最终评测输出目录默认是 `eval/bert_baseline`

训练脚本只负责训练和保存模型，不负责 test 评测：

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate lora-qwen35

cd /root/autodl-tmp/lora_project
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/root/autodl-tmp/.cache/huggingface

python scripts/train_bert_baseline.py \
  --output-dir outputs/bert_baseline
```

默认训练参数已经在脚本里固化，包括：

- `save_total_limit=2`
- `eval_strategy=steps`
- `save_strategy=steps`
- `logging_strategy=steps`
- `logging_dir=/root/tf-logs`

训练结束后，脚本还会额外生成两份和 best checkpoint 相关的产物：

- `outputs/bert_baseline/best_model_info.json`

其中：

- `best_model_info.json` 会记录 `best_model_checkpoint`、`best_metric`
- 如果你后续额外生成了 `outputs/bert_baseline_best/`，
  可以再把评估或导出脚本的 `--model-name-or-path` 切到那个目录

如果你只想做小样本 dry-run，可以使用：

```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/root/autodl-tmp/.cache/huggingface

python scripts/train_bert_baseline.py \
  --output-dir outputs/bert_baseline_debug \
  --max-train-samples 256 \
  --max-eval-samples 128
```

训练完成后，再单独跑测试集评估：

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate lora-qwen35

cd /root/autodl-tmp/lora_project
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/root/autodl-tmp/.cache/huggingface

python scripts/evaluate_bert_baseline.py \
  --model-name-or-path outputs/bert_baseline \
  --output-dir eval/bert_baseline
```

评估脚本会输出：

- `metrics.json`
- `summary.json`
- `predictions.jsonl`
- `per_intent_metrics.csv`
- `confusion_matrix.csv`
- `confusion_matrix.png`
- `per_intent_f1_bottom.png`

如果使用完整测试集评估，脚本还会额外生成：

- `comparison_summary.md`

这个摘要会固定对比：

- BERT 结果：当前 `eval/bert_baseline`
- Qwen 结果：`eval/intent_eval_merged`

注意事项：

- `comparison_summary.md` 只有在完整测试集评估时才会生成
- 如果传了 `--max-test-samples` 做 dry-run，评估脚本不会生成最终对比摘要
- 评估脚本启动时会先检查 `eval/intent_eval_merged/metrics.json`
  和 `eval/intent_eval_merged/confusion_matrix.csv` 是否存在
- 如果这两个 Qwen 对比产物缺失，脚本会在真正开始评估前直接报错

### BERT 校准与 Cascade 评估

在完成 BERT baseline 训练后，项目还提供一条独立的：

```text
BERT logits 导出
  -> validation temperature scaling
  -> BERT -> Qwen cascade 评估
  -> cascade demo router
```

对应脚本：

- `scripts/export_bert_predictions.py`
- `scripts/calibrate_bert_confidence.py`
- `scripts/evaluate_bert_qwen_cascade.py`
- `scripts/demo_skill_router_cascade.py`
- `scripts/intent_taxonomy.py`
- `scripts/skill_router_mapping.py`

当前工作区里真实存在的 BERT 模型目录是：

- `outputs/bert_baseline`

先导出 BERT validation / test 的 logits 和 metadata：

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate lora-qwen35

cd /root/autodl-tmp/lora_project
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/root/autodl-tmp/.cache/huggingface

python scripts/export_bert_predictions.py \
  --model-name-or-path outputs/bert_baseline \
  --input-file data/processed/validation.jsonl \
  --split-name validation \
  --output-dir eval/bert_exports/validation

python scripts/export_bert_predictions.py \
  --model-name-or-path outputs/bert_baseline \
  --input-file data/processed/test.jsonl \
  --split-name test \
  --output-dir eval/bert_exports/test
```

再用 validation logits 拟合温度：

```bash
python scripts/calibrate_bert_confidence.py \
  --validation-metadata eval/bert_exports/validation/metadata.jsonl \
  --validation-logits eval/bert_exports/validation/logits.npy \
  --output-dir eval/bert_calibration
```

脚本会输出：

- `temperature.json`
- `reliability_before_after.csv`
- `reliability_diagram_before_after.png`
- `calibration_summary.json`

注意：

- 这里的校准口径固定是 `top-label confidence`
- 温度参数只允许在 validation 上拟合
- test 只做后处理，不参与拟合

然后做 BERT -> Qwen cascade 评估：

```bash
python scripts/evaluate_bert_qwen_cascade.py \
  --bert-validation-metadata eval/bert_exports/validation/metadata.jsonl \
  --bert-validation-logits eval/bert_exports/validation/logits.npy \
  --bert-test-metadata eval/bert_exports/test/metadata.jsonl \
  --bert-test-logits eval/bert_exports/test/logits.npy \
  --validation-ambiguity-set-file analysis/ambiguity_set_validation.jsonl \
  --test-ambiguity-set-file analysis/ambiguity_set_test.jsonl \
  --temperature-file eval/bert_calibration/temperature.json \
  --baseline-threshold-file eval/cascade/bert_qwen_calibrated/recommended_threshold.json \
  --output-dir eval/cascade/bert_qwen_clarification_priority_test
```

cascade 评估输出：

- `risk_coverage.csv`
- `per_domain_coverage.csv`
- `validation_ambiguity_eval.csv`
- `test_ambiguity_eval.csv`
- `ambiguity_rule_breakdown.csv`
- `recommended_threshold.json`
- `cost_latency_quality.png`
- `cascade_summary.md`

说明：

- Qwen validation/test 预测默认分别复用：
  - `eval/intent_eval_validation/predictions.jsonl`
  - `eval/intent_eval_merged/predictions.jsonl`
- `analysis/ambiguity_set_validation.jsonl` 用于 validation 规则搜索
- `analysis/ambiguity_set_test.jsonl` 只用于 test diagnostic / regression 展示，不是无偏 benchmark
- `risk_coverage.csv` 同时输出两套口径：
  - `all_sample_*_with_clarification_as_failure`
  - `non_clarified_*`
- `__NEED_CLARIFICATION__` 会单独统计，不和普通 intent 指标混淆
- `per_domain_coverage.csv` 里的 domain 是 project-level grouped domains，不是数据集天然 domain
- 这版 cascade 使用的是 `high-risk threshold + top2 margin + ambiguity pattern` 的规则系统，不再只依赖单一置信度阈值
- 只有 `top1` 属于高风险 intent，或 `top1/top2` 共享同一 ambiguity group，才会进入更严格的歧义处理路径
- ambiguity pattern 规则同样基于 `top1/top2` 的共享 ambiguity group，不采用“任一侧落组即触发”的更宽口径
- `--baseline-threshold-file` 默认读取 `eval/cascade/bert_qwen_calibrated/recommended_threshold.json`，作为 validation 约束基线来源
- `recommended_threshold.json` 会额外记录 `baseline_source_path`，便于追溯本次规则搜索使用的 baseline 产物
- latency 目前是离线建模常数，只用于相对策略比较，不代表生产 SLA
- `qwen_latency_ms` 默认取自 `eval/evalscope_perf/20260507_020347/intent-qwen3-4b/performance_summary.txt`
  中 concurrency=1 的平均延迟

最后可以跑 cascade 版 demo router：

```bash
python scripts/demo_skill_router_cascade.py \
  --text "告诉我今天的安排" \
  --bert-model-name-or-path outputs/bert_baseline \
  --temperature-file eval/bert_calibration/temperature.json \
  --t-base 0.50 \
  --t-high 0.85 \
  --m-high 0.20 \
  --m-clarify 0.15 \
  --m-pattern 0.20 \
  --m-highrisk-pair 0.15
```

命中澄清策略时，返回：

- `intent="__NEED_CLARIFICATION__"`
- `route="ClarificationSkill"`
- `mock_action="ask_user_to_clarify"`

## 7. vLLM 部署

部署脚本：

- `scripts/run_vllm_server.sh`
- `scripts/run_vllm_server.py`
- `scripts/test_vllm_openai.py`

启动服务：

```bash
bash scripts/run_vllm_server.sh outputs/qwen3_4b_lora_server_merged intent-qwen3-4b
```

测试 OpenAI 兼容接口：

```bash
python scripts/test_vllm_openai.py --text "星期五早上九点叫醒我"
```

预期返回类似：

```json
{"intent":"alarm_set"}
```

部署约束：

- 使用 merge 后模型目录
- 保持与训练一致的 `messages` 风格输入
- 线上建议固定 `temperature=0`
- 当前默认通过 `scripts/run_vllm_server.py` 注入 tokenizer 兼容补丁，避免
  `Qwen2Tokenizer has no attribute all_special_tokens_extended`
- `environment_vllm.yml` 已显式约束 `transformers>=4.55.2,<5`
- `scripts/test_vllm_openai.py` 和 `scripts/demo_skill_router.py` 默认传
  `chat_template_kwargs={"enable_thinking": false}`，避免服务侧输出 `<think>`

## 8. 中文语音助手技能路由 Demo

demo 目标只验证这条最小链路：

```text
用户输入
  -> 模型输出 {"intent": "..."}
  -> JSON 校验
  -> intent 映射到 domain
  -> intent 映射到 route / skill_name
  -> 返回 mock_action
```

对应脚本：

- `scripts/demo_skill_router.py`

这个 demo 只覆盖当前展示需要的 8 个业务域：

- `alarm` -> `AlarmSkill`
- `calendar` -> `CalendarSkill`
- `iot` -> `SmartHomeSkill`
- `media` -> `MediaSkill`
- `weather` -> `WeatherSkill`
- `qa` -> `KnowledgeSkill`
- `takeaway` -> `TakeawaySkill`
- `transport` -> `TransportSkill`

说明：

- demo 约定通过 `vLLM` 服务使用 `outputs/qwen3_4b_lora_server_merged`
- 不使用 `outputs_v2/*`
- 不接真实智能家居、天气、音乐、外卖、交通 API
- 只做静态路由表和模拟 handler 动作返回
- 不在 demo 范围内的 intent 会统一回退到 `FallbackSkill`
- demo 请求默认关闭 thinking，和离线评测的 no-think 设定保持一致

先启动 `vLLM` 服务：

```bash
bash scripts/run_vllm_server.sh outputs/qwen3_4b_lora_server_merged intent-qwen3-4b
```

再运行 demo：

```bash
python scripts/demo_skill_router.py --text "把客厅灯调暗一点"
```

预期输出类似：

```json
{
  "utterance": "把客厅灯调暗一点",
  "intent": "iot_hue_lightdim",
  "domain": "iot",
  "route": "SmartHomeSkill",
  "mock_action": "adjust_light_brightness_down"
}
```

再例如：

```bash
python scripts/demo_skill_router.py --text "明天上海天气怎么样"
```

```json
{
  "utterance": "明天上海天气怎么样",
  "intent": "weather_query",
  "domain": "weather",
  "route": "WeatherSkill",
  "mock_action": "query_weather_forecast"
}
```

如果模型返回内容无法解析为合法的 `{"intent": "..."}` JSON，或者 `intent`
不在 demo 路由表内，脚本会统一返回：

```json
{
  "utterance": "...",
  "intent": "__UNKNOWN_INTENT__",
  "domain": "unknown",
  "route": "FallbackSkill",
  "mock_action": "ask_user_to_rephrase"
}
```

如果 `vLLM` 服务不可用、超时或 HTTP 请求失败，脚本会直接退出并打印错误，
不会进入 fallback JSON。

## 8. 项目闭环

正式项目流程如下：

1. 准备环境
2. 下载并转换 `SetFit/amazon_massive_intent_zh-CN`
3. 按正式 YAML 完成 LoRA 训练
4. 对测试集做离线评测
5. 导出 merge 后模型
6. 使用 `vLLM` 部署并验证接口

这套流程对应你最终需要展示的完整链路：

- 数据格式化
- LLM + LoRA 微调
- 离线指标评估
- 在线推理部署
