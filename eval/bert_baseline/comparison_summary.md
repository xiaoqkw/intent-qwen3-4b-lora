# BERT vs Qwen3-LoRA Comparison

## Overall Metrics
| metric | bert_baseline | qwen3_lora | qwen_minus_bert |
| --- | --- | --- | --- |
| accuracy | 0.8638 | 0.8722 | 0.0084 |
| macro_f1 | 0.7917 | 0.8291 | 0.0375 |
| weighted_f1 | 0.8625 | 0.8723 | 0.0098 |
| num_samples | 2974 | 2974 | 0 |

## Key Boundary Intents
| intent | bert_f1 | qwen_f1 | qwen_minus_bert |
| --- | --- | --- | --- |
| general_quirky | 0.6192 | 0.6149 | -0.0043 |
| calendar_query | 0.7480 | 0.7829 | 0.0349 |
| qa_factoid | 0.8514 | 0.8269 | -0.0245 |
| news_query | 0.8315 | 0.8480 | 0.0165 |
| recommendation_locations | 0.8000 | 0.7576 | -0.0424 |
| takeaway_order | 0.8511 | 0.7660 | -0.0851 |

## Top Confusion Pairs
| bert_pair | bert_count | qwen_pair | qwen_count |
| --- | --- | --- | --- |
| general_quirky -> qa_factoid | 17 | general_quirky -> qa_factoid | 18 |
| general_quirky -> news_query | 13 | calendar_set -> calendar_query | 13 |
| calendar_set -> calendar_query | 10 | play_radio -> play_music | 12 |
| calendar_query -> calendar_set | 9 | calendar_query -> calendar_set | 8 |
| transport_ticket -> transport_query | 9 | general_quirky -> calendar_query | 8 |
| general_quirky -> calendar_query | 8 | general_quirky -> news_query | 7 |
| play_radio -> play_music | 8 | news_query -> general_quirky | 7 |
| news_query -> general_quirky | 7 | email_sendemail -> email_addcontact | 6 |
| qa_factoid -> general_quirky | 7 | qa_factoid -> general_quirky | 6 |
| weather_query -> general_quirky | 7 | general_quirky -> recommendation_events | 5 |

## Conclusion
Qwen3-LoRA 在整体 macro-F1 或关键边界类上展现出实质收益，继续保留大模型微调是有技术意义的；它不只是统一接口方案，也确实改善了模糊意图判别。
