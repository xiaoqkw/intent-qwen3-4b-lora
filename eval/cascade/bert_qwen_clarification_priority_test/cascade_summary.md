# Cascade Summary

本摘要中的 BERT/Qwen/clarification latency 均为离线建模常数，只用于相对策略比较，不代表生产 SLA。
test ambiguity set 是 diagnostic/regression set，不是无偏 benchmark。
per_domain_coverage.csv 中的 domain 是 project-level grouped domains，不是数据集天然 domain。

- 推荐规则: `t_base=0.50, t_high=0.90, m_high=0.15, m_clarify=0.10, m_pattern=0.15, m_highrisk_pair=0.10`
- Validation Qwen macro-F1: `0.8422`
- Validation ambiguity set policy success rate: `0.2727`
- Test all-sample accuracy (clarification as failure): `0.8658`
- Test all-sample macro-F1 (clarification as failure): `0.8286`
- Test non-clarified accuracy: `0.8834`
- BERT direct rate: `0.8228`
- Qwen fallback rate: `0.1574`
- Clarification rate: `0.0198`
- Modeled avg latency: `81.0 ms`
- Modeled P99 latency: `434.0 ms`
- BERT latency constant source: `project-level modeled constant = 5.0 ms (not measured online)`
- Qwen latency constant source: `eval/evalscope_perf/20260507_020347/intent-qwen3-4b/performance_summary.txt, concurrency=1 avg latency = 434.0 ms`
- Test ambiguity set policy success rate: `0.2727`
