# 中文任务型语音助手意图识别与技能路由

本项目面向中文任务型对话系统中的 NLU 前置模块：将用户口语化请求解析为标准化 intent，并作为后续业务技能路由的输入。

核心目标为稳定完成：

```text
用户自然语言 -> {"intent": "..."} -> domain/skill router -> 业务模块
```

示例：

```text
把客厅灯调暗一点
```

```json
{
  "intent": "iot_hue_lightdim",
  "domain": "iot",
  "route": "SmartHomeSkill"
}
```

## 项目亮点

- 基于 `Qwen3-4B + LoRA` 完成 60 类中文任务型意图识别指令微调，输出严格 JSON intent。
- 构建独立离线评测脚本，覆盖 exact match accuracy、macro-F1、weighted-F1、逐类指标、混淆矩阵和 bad case 明细。
- 增加 `bert-base-chinese` sequence classification 基线，在同一测试集上与 Qwen3-LoRA 做公平对比。
- 对验证集进行完整错误归因，定位 `general_quirky`、`qa_factoid`、`calendar_query`、`news_query` 等边界模糊类。
- 做了定向数据治理消融实验，发现局部边界类可改善，但整体 macro-F1 小幅下降，进一步验证瓶颈主要来自标签体系一致性和长尾分布，而非单纯训练参数。
- 完成 merge/export、vLLM OpenAI-compatible 服务验证和 EvalScope 并发压测，可作为任务型对话系统的轻量技能路由 demo。

## 任务定义

数据来源为 `SetFit/amazon_massive_intent_zh-CN`，任务属于中文语音助手场景下的单轮意图识别。标签空间覆盖 60 类 intent，包括：

```text
alarm / calendar / datetime / email / general / iot / lists
music / news / play / qa / recommendation / social / takeaway
transport / weather
```

训练数据统一转换为 OpenAI `messages` 格式：

```json
{
  "messages": [
    {
      "role": "system",
      "content": "你是中文语音助手的意图识别模型。请根据用户输入判断唯一最合适的意图类别。只输出 JSON，格式为 {\"intent\": \"...\"}，不要输出额外解释。"
    },
    {
      "role": "user",
      "content": "请识别这句话的意图类别：\n星期五早上九点叫醒我"
    },
    {
      "role": "assistant",
      "content": "{\"intent\": \"alarm_set\"}"
    }
  ]
}
```

## 技术路线

```text
数据转换
  -> LLaMA-Factory SFT/LoRA 微调
  -> 独立验证集评测与模型选择
  -> BERT 分类基线对比
  -> bad case 归因与数据治理实验
  -> 测试集最终评估
  -> merge/export
  -> vLLM 服务化、压测与技能路由 demo
```

关键训练配置：

| 项目 | 配置 |
| --- | --- |
| Base model | `Qwen/Qwen3-4B` |
| 微调方式 | LoRA SFT |
| Template | `qwen3_nothink` |
| 输出格式 | JSON intent |
| LoRA rank / alpha / dropout | `16 / 32 / 0.05` |
| Learning rate | `5e-5` |
| Epochs | `2` |
| Cutoff length | `512` |
| Best model metric | `eval_loss` |

配置文件：

- `configs/train_lora_qwen3_4b.yaml`
- `configs/export_merge_qwen3_4b.yaml`

## 最终测试集结果

最终部署版本选择依据为验证集表现更好的基线 LoRA 模型；数据治理重训版本作为消融实验保留，不参与最终部署选择。

测试集评测目录：

- `eval/intent_eval_merged`

测试集规模：`2974`

| Metric | Score |
| --- | ---: |
| Accuracy / intent exact match | `0.8722` |
| Macro-F1 | `0.8291` |
| Weighted-F1 | `0.8723` |

结论：

- `accuracy` 与 `weighted-F1` 接近，说明高频意图整体稳定。
- `macro-F1` 明显低于 `weighted-F1`，说明长尾类和边界模糊类仍是主要瓶颈。
- `__PARSE_ERROR__ = 0`，`__UNKNOWN_LABEL__ = 3`，说明主要问题来自真实分类边界，而不是输出协议失败。

## BERT 基线对比

为避免只报告生成式大模型结果，本项目增加了 `bert-base-chinese` 分类基线。BERT baseline 使用相同的 train / validation / test 划分和 60 类标签空间，训练时以验证集 `macro_f1` 选择 best checkpoint，测试集评测产物位于：

- `eval/bert_baseline`

测试集对比：

| Model | Accuracy | Macro-F1 | Weighted-F1 | Samples |
| --- | ---: | ---: | ---: | ---: |
| `bert-base-chinese` baseline | `0.8638` | `0.7917` | `0.8625` | `2974` |
| `Qwen3-4B + LoRA` | `0.8722` | `0.8291` | `0.8723` | `2974` |
| Delta | `+0.0084` | `+0.0375` | `+0.0098` | `0` |

结论：

- Qwen3-LoRA 在 `macro-F1` 上高出 `3.75` 个百分点，说明收益主要体现在类别均衡性和长尾表现，而不是只提升高频类 accuracy。
- BERT 在部分边界类上仍更强，例如 `qa_factoid`、`recommendation_locations`、`takeaway_order`，说明瓶颈并非单纯模型容量问题。
- 更合理的解释是：生成式大模型微调提高了整体长尾均衡性，但最终上限仍受 intent ontology、一致标注口径和相邻意图边界影响。

## 测试集错误概览

低 F1 intent 中，真正影响项目结论的不是 support 极小的类别，而是样本量较高且业务边界模糊的类别。

| Intent | F1 | Support | 说明 |
| --- | ---: | ---: | --- |
| `general_quirky` | `0.6149` | `169` | 兜底类过宽，容易和知识、新闻、日程类互相吸附 |
| `calendar_query` | `0.7829` | `126` | 与日程创建、时间查询、列表查询边界重叠 |
| `recommendation_movies` | `0.7391` | `20` | 与活动推荐、播放类存在语义交叉 |
| `recommendation_locations` | `0.7576` | `31` | 与交通、外卖、地点查询重叠 |
| `takeaway_order` | `0.7660` | `22` | 下单动作和可下单性查询边界不稳定 |

高频混淆对：

| Confusion Pair | Count | 归因 |
| --- | ---: | --- |
| `general_quirky -> qa_factoid` | `18` | 兜底闲聊与事实问答边界过宽 |
| `calendar_set -> calendar_query` | `13` | 日程查询与日程创建动作接近 |
| `play_radio -> play_music` | `12` | 广播和音乐播放属于相邻媒体子类 |
| `general_quirky -> calendar_query` | `8` | 宽标签覆盖具体任务表达 |
| `calendar_query -> calendar_set` | `8` | 查询/创建边界不稳定 |
| `news_query -> general_quirky` | `7` | 新闻查询与开放闲聊交叉 |
| `general_quirky -> news_query` | `7` | 模型倾向选择更具体任务类 |
| `qa_factoid -> general_quirky` | `6` | 知识问答与兜底类互相吸附 |
| `email_sendemail -> email_addcontact` | `6` | 邮件动作和联系人操作边界接近 |
| `music_likeness -> play_music` | `5` | 音乐偏好和播放动作混淆 |

错误原因启发式归因：

| Cause | Count | Ratio |
| --- | ---: | ---: |
| `label_too_broad_or_ontology_overlap` | `103` | `27.1%` |
| `media_subtype_overlap` | `31` | `8.2%` |
| `schedule_vs_time_vs_domain_query_overlap` | `31` | `8.2%` |
| `transport_vs_location_overlap` | `14` | `3.7%` |
| `knowledge_subtype_overlap` | `7` | `1.8%` |
| `order_vs_query_overlap` | `5` | `1.3%` |
| `out_of_label_space_or_label_mismatch` | `3` | `0.8%` |
| `other_class_confusion` | `186` | `48.9%` |

代表性 bad case：

| Gold -> Pred | Utterance | 说明 |
| --- | --- | --- |
| `general_quirky -> calendar_query` | 我朋友的生日是什么时候 | 宽标签与具体时间/事实查询冲突 |
| `general_quirky -> news_query` | 这个月有几个台风 | 官方宽标签口径与模型具体任务偏好冲突 |
| `calendar_query -> datetime_query` | 今天是周五吗 | 日程查询和纯时间查询边界不稳 |
| `calendar_query -> lists_query` | 给我待办事项清单 | 安排/任务查看和列表查询重叠 |
| `qa_factoid -> news_query` | 谁赢得了今年的总统选举 | 静态事实问答和动态新闻查询重叠 |
| `play_radio -> play_music` | 收听经典热门歌曲 | 广播和音乐播放是稳定混淆组 |
| `takeaway_order -> takeaway_query` | 我能从萨莉亚意式餐厅点外卖吗 | 下单和可下单性查询边界不清 |

## 数据治理实验

验证集 bad case 分析后，对训练集做了定向清洗和补样，覆盖：

- `general_quirky` 兜底类过宽
- `calendar_query` 与 `recommendation_events` 的边界
- `qa_factoid / qa_definition / news_query` 的知识类边界
- `takeaway_order / takeaway_query` 的下单与查询边界
- 媒体播放、菜谱、播客等其他噪声样本

相关分析和 manifest：

- `analysis/`
- `data/processed/backups/`
- `scripts/cleanup_*.py`

对比结果：

| Version | Validation Accuracy | Validation Macro-F1 | 结论 |
| --- | ---: | ---: | --- |
| Baseline LoRA | `0.8706` | `0.8422` | 作为最终部署模型 |
| Data-governance retrain | `0.8682` | `0.8323` | 局部类别改善，但整体 macro-F1 小幅下降 |

实验结论：

```text
只清洗训练集并不必然提升验证/测试指标。
当 train 与 validation/test 的标签边界不完全一致时，
更干净的新训练边界反而可能造成分布偏移。
```

因此，本项目的主要瓶颈是 intent ontology 的一致性、长尾样本和相邻意图的业务边界。

## 服务化压测

使用 vLLM 部署 merge 后模型，并通过 EvalScope 对 OpenAI-compatible `/v1/chat/completions` 接口进行并发压测。

压测产物：

- `scripts/run_evalscope_perf.sh`
- `benchmarks/evalscope/utterances.txt`
- `benchmarks/evalscope/query_template.json`
- `eval/evalscope_perf/20260507_020347/intent-qwen3-4b/performance_summary.txt`

压测设置：

- API: OpenAI-compatible chat completions
- Model: `intent-qwen3-4b`
- Hardware: single `NVIDIA GeForce RTX 5090` GPU, `32GB` VRAM
- Driver / CUDA: `580.76.05` / `13.0`
- Dataset: line-by-line utterance benchmark
- Max tokens: `64`
- Temperature: `0`
- Concurrency: `1 / 4 / 8 / 16 / 32`

核心结果：

| Concurrency | Requests | RPS | Avg Latency | P99 Latency | Avg TTFT | Gen. toks/s | Success |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 10 | `2.30` | `0.434s` | `0.472s` | `0.062s` | `135.71` | `100%` |
| 4 | 40 | `7.99` | `0.484s` | `0.624s` | `0.080s` | `470.20` | `100%` |
| 8 | 80 | `13.89` | `0.550s` | `0.682s` | `0.108s` | `817.24` | `100%` |
| 16 | 160 | `26.65` | `0.586s` | `0.796s` | `0.138s` | `1570.63` | `100%` |
| 32 | 320 | `47.26` | `0.647s` | `0.987s` | `0.195s` | `2732.53` | `100%` |

结论：在并发 32 下服务吞吐达到 `47.26 req/s`，平均延迟 `0.647s`，成功率 `100%`；压测报告显示当前配置尚未达到明显瓶颈，可进一步测试更高并发或结合业务延迟约束设置限流策略。

## 应用 Demo

项目完成了轻量技能路由 demo，用于说明模型在任务型对话系统中的落点：

```text
utterance
  -> intent model
  -> JSON parser / label whitelist
  -> domain mapping
  -> skill route
  -> mock handler
```

示例输出：

```json
{
  "utterance": "帮我订明天早上的闹钟",
  "intent": "alarm_set",
  "domain": "alarm",
  "route": "AlarmSkill",
  "mock_action": "create_alarm"
}
```

服务化验证使用 merge 后模型和 vLLM OpenAI-compatible API：

- `scripts/run_vllm_server.sh`
- `scripts/test_vllm_openai.py`
- `scripts/demo_skill_router.py`

说明：仓库不上传 LoRA adapter、merged model 或 checkpoint。需要先按 `configs/export_merge_qwen3_4b.yaml` 在本地导出 merge 后模型，再启动 vLLM 服务运行 demo。

## 项目结构

```text
lora_project/
├─ benchmarks/
│  └─ evalscope/              # EvalScope 压测输入和请求模板
├─ configs/                  # 训练与导出配置
├─ data/
│  ├─ dataset_info.json       # LLaMA-Factory 数据集注册
│  └─ processed/              # train / validation / test / label_space
├─ scripts/
│  ├─ prepare_dataset.py      # 数据转换
│  ├─ evaluate_intent.py      # 离线评测
│  ├─ bert_baseline_common.py # BERT 基线公共工具
│  ├─ train_bert_baseline.py  # BERT 基线训练
│  ├─ evaluate_bert_baseline.py # BERT 基线评测与对比
│  ├─ cleanup_*.py            # 数据治理实验脚本
│  ├─ export_merged_model.sh  # LoRA merge/export
│  ├─ run_vllm_server.sh      # vLLM 服务启动
│  ├─ run_vllm_server.py      # vLLM 兼容启动入口
│  ├─ run_evalscope_perf.sh   # EvalScope 并发压测
│  ├─ test_vllm_openai.py     # OpenAI-compatible 接口测试
│  └─ demo_skill_router.py    # 技能路由 demo
├─ eval/
│  ├─ intent_eval_merged/     # 最终测试集评测结果
│  ├─ bert_baseline/          # BERT 基线评测与对比结果
│  └─ evalscope_perf/         # 服务化压测摘要结果
├─ analysis/                  # 验证集争议样本和 bad case 分析
├─ outputs/                   # 训练/导出产物
├─ environment.yml
├─ environment_vllm.yml
├─ sitecustomize.py           # vLLM tokenizer 兼容补丁
├─ README_OPERATIONS.md       # 完整操作手册
└─ README_QUICKSTART.md       # 操作手册备份
```

## Quick Start

完整环境和操作细节见 `README_OPERATIONS.md`。下面只保留主流程命令。

注意：展示仓库只保留源码、配置、数据、评测摘要和分析产物；模型权重、checkpoint、merged model、完整预测明细和日志不会上传。下面涉及 `outputs/qwen3_4b_lora_server_merged` 的命令，需要先在本地完成训练和导出。

准备数据：

```bash
python scripts/prepare_dataset.py
```

训练 LoRA：

```bash
conda activate lora-qwen35
cd /root/autodl-tmp/lora_project

export USE_MODELSCOPE_HUB=1
export MODELSCOPE_CACHE=/root/autodl-tmp/.cache/modelscope
export HF_HOME=/root/autodl-tmp/.cache/huggingface
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PYTHONPATH=/root/autodl-tmp/LLaMA-Factory/src:${PYTHONPATH}

llamafactory-cli train configs/train_lora_qwen3_4b.yaml
```

导出 merge 后模型：

```bash
bash scripts/export_merged_model.sh
```

评测 merge 后模型：

```bash
python scripts/evaluate_intent.py \
  --model-name-or-path outputs/qwen3_4b_lora_server_merged \
  --test-file data/processed/test.jsonl \
  --label-space-file data/processed/label_space.json \
  --output-dir eval/intent_eval_merged
```

训练并评测 BERT baseline：

```bash
python scripts/train_bert_baseline.py
python scripts/evaluate_bert_baseline.py \
  --model-name-or-path outputs/bert_baseline_best \
  --output-dir eval/bert_baseline
```

启动 vLLM 服务并测试：

```bash
bash scripts/run_vllm_server.sh outputs/qwen3_4b_lora_server_merged intent-qwen3-4b
```

说明：

- 当前启动脚本会通过 `run_vllm_server.py` 和 `sitecustomize.py` 注入 tokenizer
  兼容补丁，避免 `Qwen2Tokenizer has no attribute all_special_tokens_extended`
- `test_vllm_openai.py` 和 `demo_skill_router.py` 默认传
  `chat_template_kwargs={"enable_thinking": false}`，避免服务侧输出 `<think>`

```bash
python scripts/test_vllm_openai.py --text "星期五早上九点叫醒我"
```

预期输出：

```json
{"intent": "alarm_set"}
```

运行技能路由 demo：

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

运行 EvalScope 压测：

```bash
pip install "evalscope[perf]" -U
bash scripts/run_evalscope_perf.sh
```

默认读取：

```text
benchmarks/evalscope/utterances.txt
benchmarks/evalscope/query_template.json
```

## 项目结论

对于任务型对话 NLU，模型微调只是闭环的一部分。BERT baseline 证明 Qwen3-LoRA 相比传统 encoder 分类模型有明确的整体 macro-F1 收益，但最终效果仍更多受标签体系设计、相邻意图边界、长尾分布和评测规范影响。

在本项目中，最终错误主要来自真实语义边界：

- `general_quirky` 兜底类过宽；
- `calendar_query` 与日程创建、时间查询、列表查询重叠；
- `qa_* / news_query / recommendation_*` 存在动态信息和静态知识边界；
- `play_radio / play_music` 等媒体子类边界接近；
- `takeaway_order / takeaway_query` 需要更明确的动作定义。

后续优化方向为：

- 统一 train / validation / test 的标注规范；
- 将 60 类 intent 改成 `domain -> intent` 两阶段分类；
- 对低可执行性和强歧义输入增加拒识或澄清机制；
- 对长尾类做有边界约束的 targeted augmentation。
