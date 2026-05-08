# 中文任务型 NLU 前置决策系统（Qwen3-LoRA + BERT Cascade）

![Qwen3-4B](https://img.shields.io/badge/base-Qwen3--4B-blue)
![LLaMA-Factory](https://img.shields.io/badge/SFT-LLaMA--Factory-orange)
![vLLM](https://img.shields.io/badge/serve-vLLM-green)
![EvalScope](https://img.shields.io/badge/bench-EvalScope-purple)

> 在 `bert-base-chinese` 和 `Qwen3-4B + LoRA` 之上构建分层级联：
>
> - BERT 低成本大流量直出
> - Qwen3-LoRA 兜底高歧义样本
> - 规则层（confidence / top2 margin / ambiguity group / pattern）做路由和澄清
>
> 目标是在端到端质量稳定的前提下，降低平均推理成本、减少 GPU 调用、提升高歧义样本的处理质量。

## 目录

- [核心结果](#核心结果)
- [系统架构](#系统架构)
- [单模型结果](#单模型结果)
- [BERT 基线与校准](#bert-基线与校准)
- [Cascade 策略](#cascade-策略)
- [关键误差与数据治理](#关键误差与数据治理)
- [服务化与压测](#服务化与压测)
- [工程决策](#工程决策)
- [Open Questions / 下一步](#open-questions--下一步)
- [面试常见问题预答](#面试常见问题预答)
- [仓库说明](#仓库说明)

## 核心结果

测试集规模 `2974`。Cascade 提供两个可切换的操作点，共享同一份 BERT / Qwen 预测，只是 threshold 和规则不同 —— 切换不需要重训。

| 指标 | 单模型 Qwen3-LoRA | Cascade-perf (v1) | Cascade-clarify (v2) |
| --- | ---: | ---: | ---: |
| Accuracy | `0.8722` | `0.8705` | `0.8658` |
| Macro-F1 | `0.8291` | `0.8298` | `0.8286` |
| 平均延迟（建模） | `434.0 ms` | `29.1 ms` | `81.0 ms` |
| Qwen 调用率 | `100%` | `4.67%` | `15.74%` |
| BERT 直出率 | `—` | `94.38%` | `82.28%` |
| 澄清触发率 | `—` | `0.94%` | `1.98%` |
| 歧义集 policy 成功率 | `—` | `0.00` | `0.27` |

- **v1 适合高 QPS、对澄清容忍度低的生产场景**：macro-F1 几乎不掉，平均时延从 `434ms` 压到 `29.1ms`
- **v2 适合交互式场景**：在提高澄清覆盖率的同时，把 test ambiguity set 的策略成功率从 `0` 推到 `27.27%`

![Cost-latency-quality tradeoff](eval/cascade/bert_qwen_calibrated/cost_latency_quality.png)

## 系统架构

```text
request
  │
  ▼
┌─────────────┐
│ BERT (~5ms) │
└─────────────┘
  │
  │ softmax + top2 margin + ambiguity rules
  ├─────────────── max_prob / margin sufficient ───────────────► direct return
  │
  └─────────────── need fallback / clarification ──────────────┐
                                                               ▼
                                                        ┌──────────────┐
                                                        │ Qwen3-LoRA   │
                                                        │ (~434ms)     │
                                                        └──────────────┘
                                                               │
                                                               ▼
                                                route / clarify / fallback
```

当前在线链路的核心不再只是"分类器输出 intent"，而是把模型提升为一个**决策器**：

- 普通样本走 BERT 低成本直出
- 高风险样本按规则回退 Qwen
- 强歧义样本进入澄清

## 单模型结果

### Qwen3-LoRA

数据来自 `SetFit/amazon_massive_intent_zh-CN`，标签空间共 60 类。训练方式：

- Base model: `Qwen/Qwen3-4B`
- LoRA SFT
- Template: `qwen3_nothink`
- 输出格式：严格 JSON `{"intent": "..."}`

最终部署版本测试集结果位于 `eval/intent_eval_merged`：

| Metric | Score |
| --- | ---: |
| Accuracy / intent exact match | `0.8722` |
| Macro-F1 | `0.8291` |
| Weighted-F1 | `0.8723` |

高频意图整体稳定，主要瓶颈在长尾类和边界模糊类，不是输出协议失败。

### BERT 公平基线

为了避免只报告生成式大模型结果，补了 `bert-base-chinese` sequence classification 基线，使用相同的：

- train / validation / test 划分
- 60 类标签空间
- validation `macro_f1` 选 best checkpoint

测试集结果位于 `eval/bert_baseline`：

| Model | Accuracy | Macro-F1 | Weighted-F1 |
| --- | ---: | ---: | ---: |
| `bert-base-chinese` | `0.8638` | `0.7917` | `0.8625` |
| `Qwen3-4B + LoRA` | `0.8722` | `0.8291` | `0.8723` |

- Qwen3-LoRA 主要收益在 `macro-F1`，而不是只提升高频 accuracy
- BERT 作为低成本分类器已经足够强 —— 这正是后续 cascade 可行的前提

## BERT 基线与校准

校准的目的不是"提升分数"，而是让 **cascade threshold 有可信依据** —— 否则用未校准的 softmax 选 threshold 等于拍脑袋。

相关脚本和产物：

- `scripts/export_bert_predictions.py`
- `scripts/calibrate_bert_confidence.py`
- `eval/bert_calibration/`

![Reliability before/after](eval/bert_calibration/reliability_diagram_before_after.png)

Temperature Scaling 结果：

| 指标 | 校准前 | 校准后（T=0.9774）|
| --- | ---: | ---: |
| ECE | `0.0195` | `0.0219` |
| Brier | `0.0818` | `0.0822` |

**结论是一个有价值的阴性结果**：最优温度接近 `1`，ECE 微增而非下降，说明 BERT baseline 的 top-label confidence 已经接近良好校准。这意味着 cascade 可以直接用 raw softmax 作为 threshold 依据，不需要在线链路上再插一层校准 —— 架构得以简化。

## Cascade 策略

### v1：性能优先

第一版目标很直接：

- 在端到端 macro-F1 基本不掉的前提下
- 尽量提升 BERT 直出率
- 尽量减少 Qwen 调用

产物目录：`eval/cascade/bert_qwen_calibrated/`

核心结果：

- `BERT direct rate = 94.38%`
- `Qwen fallback rate = 4.67%`
- `Clarification rate = 0.94%`
- `all-sample macro-F1 = 0.8298`
- `avg latency = 29.1 ms`

**这一版最大的价值是证明了：系统收益主要来自低成本分流，而不只是模型替换。**

#### BERT 直出的 domain 画像

| Domain | 样本量 | BERT 直出率 | Qwen 回退率 | 澄清率 |
| --- | ---: | ---: | ---: | ---: |
| `alarm` | 96 | `100.0%` | `0.0%` | `0.0%` |
| `weather` | 156 | `98.1%` | `1.9%` | `0.0%` |
| `calendar` | 647 | `98.5%` | `0.9%` | `0.6%` |
| `takeaway` | 57 | `96.5%` | `1.8%` | `1.8%` |
| `transport` | 124 | `96.8%` | `2.4%` | `0.8%` |
| `iot` | 220 | `96.8%` | `3.2%` | `0.0%` |
| `qa` | 1144 | `96.4%` | `2.1%` | `1.5%` |
| `media` | 530 | `93.6%` | `5.5%` | `0.9%` |

结论：

- `alarm / weather / calendar / iot / transport` 这类结构化 slot-filling 类 intent，BERT 就能稳定覆盖 96%+ 流量
- `media / qa` 这类语义边界模糊的类，Qwen 回退率明显高，是 LLM 的增量价值区
- 这张表直接指导线上策略：**哪些流量永远不需要路由到 LLM**

完整 per-domain 数据见 `eval/cascade/bert_qwen_calibrated/per_domain_coverage.csv`。

### v2：澄清优先

第二版在 v1 之上引入：

- ambiguity groups
- top2 margin
- pattern-based clarification
- BERT/Qwen disagreement clarification

核心脚本：

- `scripts/intent_taxonomy.py`
- `scripts/ambiguity_rules.py`
- `scripts/evaluate_bert_qwen_cascade.py`
- `scripts/demo_skill_router_cascade.py`

产物目录：`eval/cascade/bert_qwen_clarification_priority_test/`

当前推荐规则（参数含义见 `scripts/ambiguity_rules.py`）：

| 参数 | 值 | 含义 |
| --- | ---: | --- |
| `t_base` | `0.50` | BERT 最小置信度，低于此值回退 Qwen |
| `t_high` | `0.90` | 高置信度阈值，超过则直接直出 |
| `m_high` | `0.15` | 高置信区间的 top1-top2 margin 约束 |
| `m_clarify` | `0.10` | 触发澄清的 margin 阈值 |
| `m_pattern` | `0.15` | 命中预定义模式时的 margin 约束 |
| `m_highrisk_pair` | `0.10` | 命中高危混淆对时的 margin 约束 |

对应结果：

- validation ambiguity set policy success rate：`0.2727`
- test ambiguity set policy success rate：`0.2727`
- test all-sample macro-F1：`0.8286`
- test non-clarified accuracy：`0.8834`
- BERT direct rate：`0.8228`
- clarification rate：`0.0198`
- modeled avg latency：`81.0 ms`

v2 规则让澄清机制从"几乎不生效"推进到"对部分高歧义样本真实生效"，代价是平均时延升高、BERT 直出率下降、全量指标略低于 v1。这是一组典型的系统权衡，而不是单点分数优化。

## 关键误差与数据治理

从测试集错误分析看，项目的主瓶颈不在"模型能不能输出合法 JSON"，而在真实语义边界本身：

- `general_quirky` 宽兜底类会吸附 `qa_factoid / news_query / calendar_query`
- `calendar_query` 与 `calendar_set / lists_query / datetime_query` 存在结构性重叠
- `takeaway_order / takeaway_query` 的动作性和可执行性不稳
- `play_radio / play_music` 等媒体子类属于稳定混淆组

项目围绕这些问题做过受控数据治理实验，结果并没有带来整体提升：

| Version | Validation Accuracy | Validation Macro-F1 |
| --- | ---: | ---: |
| Baseline LoRA | `0.8706` | `0.8422` |
| Data-governance retrain | `0.8682` | `0.8323` |

这说明瓶颈更多来自 intent ontology 一致性、相邻意图边界定义、长尾类分布，而不是继续机械清洗训练集。

## 服务化与压测

项目最终把离线模型落成了可展示的在线链路，用 vLLM 做 OpenAI-compatible 服务验证。

相关脚本：

- `scripts/run_vllm_server.sh`
- `scripts/test_vllm_openai.py`
- `scripts/demo_skill_router.py`
- `scripts/demo_skill_router_cascade.py`

基于 EvalScope 做了并发压测。单卡 `RTX 5090 32GB` 下，并发 `32` 时：

- `47.26 req/s`
- 平均延迟 `0.647s`
- 成功率 `100%`

并发 `1 / 4 / 8 / 16 / 32` 完整数据见 `eval/evalscope_perf/20260507_020347/intent-qwen3-4b/performance_summary.txt`。

## 工程决策

- **为什么做 cascade，而不是让每条请求都走 Qwen？**
  BERT baseline 已经足够强，而 Qwen 单点平均时延约 `434ms`。对大部分高置信度样本强行走 LLM 是资源浪费。v1 cascade 把平均时延降到 `29.1ms`，证明"减少调用频次"比"继续优化单次推理"更重要。

- **为什么校准链路可以阶段性收尾？**
  validation 上最优温度接近 `1`，ECE 校准前后几乎持平，说明当前瓶颈不在 softmax 温度，而在歧义边界策略。这是一个说明"不要继续在这里花时间"的阴性结果。

- **为什么不继续深挖 `general_quirky` 清洗？**
  数据治理实验表明，继续清洗训练集不一定带来更好 validation/test 指标。剩余问题更像 taxonomy 和标注口径问题，而不是简单噪声问题。

- **为什么需要 ambiguity set，而不是只看 test accuracy？**
  cascade / clarification 的收益不一定体现在全量 accuracy 上。真正有价值的是：系统能不能在高歧义样本上做出更合理的动作。

- **为什么不做 INT4 量化？**
  vLLM 压测并发 `32` 已达 `47 RPS` / P99 `<1s`，瓶颈不在单次推理速度，而在调用频次。cascade 把调用频次降到 `5%`，优先级高于量化。

## Open Questions / 下一步

- **澄清规则 → 学习式 abstention**：待 ambiguity 标注规模达到 ~500 条后切换为 learned abstention
- **Intent taxonomy 收敛**：`general_quirky` 和 `qa_factoid` 的边界需要跨标注员一致性评估
- **在线信号闭环**：生产回传的 `clarify → 用户选择` 数据，反哺 hard-case pool
- **Qwen-side calibration**：目前只对 BERT 做了校准，Qwen 参与 v2 规则判断但未独立校准
- **BERT 延迟实测**：当前 5ms 是离线建模常数，线上需要实测后更新 cascade latency 计算

## 面试常见问题预答

**Q: 为什么不是直接用更大模型？**
A: 在当前数据分布上，BERT 已经能高置信度覆盖 94%+ 样本，系统收益主要来自"低成本分流"，不是继续扩大单模型。

**Q: `τ=0.5` / cascade 规则怎么选的？**
A: v1 从 risk-coverage 曲线选"质量基本不掉时 BERT 直出率最高"的点；v2 改成 validation ambiguity set policy success rate 优先，再加 macro-F1、clarification rate、bert_direct_rate 约束。

**Q: 澄清策略为什么先做规则版？**
A: ambiguity set 规模很小，直接训 clarifier 很容易过拟合。当前阶段先用 top2 margin + ambiguity group + disagreement rule 把问题显性化，再决定是否需要 learned abstention。

**Q: 为什么不做 DPO / RLHF？**
A: 当前任务本质上仍是 60 类单标签分类，监督信号充足。系统瓶颈在策略和边界，而不是偏好对齐。

**Q: 如果 BERT 置信度高但和 Qwen 不一致怎么办？**
A: v2 规则会优先触发澄清。BERT 高置信 + 与 Qwen 分歧的样本，大概率处于相邻 intent 边界上，直接返回任一预测都是赌，交给用户澄清更安全。

**Q: 60 类 intent 怎么映射到业务 domain？**
A: 见 `scripts/skill_router_mapping.py`。映射是静态规则表，按 intent 前缀（`alarm_* / calendar_* / iot_*`）聚合到业务 domain，per-domain coverage 表里的 8 个 domain 就是这样得到的。

## 仓库说明

当前仓库主要保留：

- 数据处理与训练配置
- Qwen / BERT / cascade 核心脚本
- 评测摘要、错误分析和策略分析产物
- 在线 demo 与服务化脚本

模型权重、checkpoint、merged model 和完整日志不随仓库公开。

如果需要完整复现训练、评测、校准、cascade 和服务化流程，请看 [README_OPERATIONS.md](README_OPERATIONS.md)。
