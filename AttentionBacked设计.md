# `AttentionBacked`设计
## 总览
| 序号 | attention | 特征| 阶段| 备注|
| :---: | :---: | :---: | :---: |  :---: |
| `1` | `topsfaFlashAttnVarlenFwd` | 支持变长 | `prefill` |  |
| `2` | `topsvllmMemEfficientAttentionV1` | 支持变长，动态`mask` | `prefill`备选 |  |
| `3` | `topsvllmPagedAttentionV1` |  | `3.0.0b1+3.1.0.20241023` |  |
| `4` | `topsatenScaledDotProductAttention` | 基础算子 | `native`备选 |  |