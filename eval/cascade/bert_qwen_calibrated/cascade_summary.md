# Cascade Summary

本摘要中的 BERT/Qwen/clarification latency 均为离线建模常数，只用于相对策略比较，不代表生产 SLA。
ambiguity_set 仅用于离线策略评估，不参与线上澄清触发判断。
per_domain_coverage.csv 中的 domain 是 project-level grouped domains，不是数据集天然 domain。

- 推荐 threshold: `0.50`
- Validation Qwen macro-F1: `0.8422`
- Test all-sample accuracy (clarification as failure): `0.8705`
- Test all-sample macro-F1 (clarification as failure): `0.8298`
- Test non-clarified accuracy: `0.8788`
- BERT direct rate: `0.9438`
- Qwen fallback rate: `0.0467`
- Clarification rate: `0.0094`
- Modeled avg latency: `29.1 ms`
- Modeled P99 latency: `434.0 ms`
- BERT latency constant source: `project-level modeled constant = 5.0 ms (not measured online)`
- Qwen latency constant source: `eval/evalscope_perf/20260507_020347/intent-qwen3-4b/performance_summary.txt, concurrency=1 avg latency = 434.0 ms`
- Ambiguity set policy success rate: `0.0000`
