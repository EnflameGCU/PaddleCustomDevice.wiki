# `AttentionBacked`设计
## 1. 总览
| 序号 | attention | 特征| 阶段| 备注|
| :---: | :---: | :---: | :---: |  :---: |
| `1` | `topsfaFlashAttnVarlenFwd` | 支持变长 | `prefill` |  |
| `2` | `topsvllmMemEfficientAttentionV1` | 支持变长，动态`mask` | `prefill`备选 |  |
| `3` | `topsvllmPagedAttentionV1` |  | `3.0.0b1+3.1.0.20241023` |  |
| `4` | `topsatenScaledDotProductAttention` | 基础算子 | `native`备选 |  |
## 2. `AttentionBacked`接口
```python
def forward_decode(
        self,
        q: paddle.Tensor,
        k: paddle.Tensor,
        v: paddle.Tensor,
        layer: paddle.nn.Layer,
        forward_batch: ForwardMeta,
    ):
        """Run a forward for decode."""
        raise NotImplementedError()

    def forward_extend(
        self,
        q: paddle.Tensor,
        k: paddle.Tensor,
        v: paddle.Tensor,
        layer: paddle.nn.Layer,
        forward_batch: ForwardMeta,
    ):
        """Run a forward for extend."""
        raise NotImplementedError()


@dataclass
class ForwardMeta():
    """
    ForwardMeta is used to store the global meta information of the forward.
    """
    # The forward mode
    forward_mode: ForwardMode
    # The batch size
    batch_size: int
    # The input ids
    input_ids: paddle.Tensor
    # The indices of requests in the req_to_token_pool
    req_pool_indices: paddle.Tensor
    # The sequence length
    seq_lens: paddle.Tensor
    # The indices of output tokens in the token_to_kv_pool
    out_cache_loc: paddle.Tensor

    # The sum of all sequence lengths
    seq_lens_sum: int

    # Optional seq_lens on cpu
    seq_lens_cpu: Optional[paddle.Tensor] = None

    # For extend
    extend_num_tokens: Optional[int] = None
    extend_seq_lens: Optional[paddle.Tensor] = None
    extend_prefix_lens: Optional[paddle.Tensor] = None
    extend_start_loc: Optional[paddle.Tensor] = None
    extend_prefix_lens_cpu: Optional[List[int]] = None
    extend_seq_lens_cpu: Optional[List[int]] = None

    req_to_token_pool: ReqToTokenPool = None
    token_to_kv_pool: KVCache = None
    attn_backend: 'AttentionBackend' = None
```
从入参`qkv`及`ForwardMeta`中获取到接口所需的信息。
## 3. 算子接口
### 3.1 `topsfaFlashAttnVarlenFwd`
```c++
/**
 * @brief Varlen flash attention operator.
 *
 * @param output: The output tuple, below is details.
 *                {out, logsumexp, p, rng_state}.
 *                out: (total_q, num_heads, head_size).
 *                softmax_lse: (batch_size, num_heads, total_q).
 *                p: not support.
 *                rng_state: dropout rng state for backward.
 * @param query: Input tensor query shape(total_q, num_heads, head_size).
 * @param key: Input tensor key shape(total_k, num_heads_k, head_size).
 * @param value: Input tensor value shape(total_k, num_heads_k, head_size).
 * @param cu_seqlens_q: Input tensor value shape(batch + 1).
 * @param cu_seqlens_k: Input tensor value shape(batch + 1).
 * @param seqused_k: If given, only this many elements of
 *                   each batch element's keys are used.
 * @param leftpad_k: If given, only this many elements of
 *                   each batch element's keys are used. shape(batch).
 * @param block_table: Input tensor value shape(batch_size, max_num_blocks_per_seq).
 * @param alibi_slopes: Num_heads or b x num_heads.
 * @param max_seqlen_q: Query_max_len.
 * @param max_seqlen_k: Key_max_len.
 * @param p_dropout: Dropout value.
 * @param softmax_scale: Softmax value.
 * @param zero_tensors: If true, p is zero tensor.
 * @param is_causal: If true, assumes causal attention masking.
 * @param window_size_left: Attention window left border.
 * @param window_size_right: Attention window right border.
 * @param softcap: Attention window right border.
 * @param return_softmax: Whether return softmax.
 * @param generator: Generator.
 * @param stream: Tops stream.
 * @return topsatenStatus_t.
 */
topsatenStatus_t TOPSATEN_EXPORT topsfaFlashAttnVarlenFwd(
    std::tuple<topsatenTensor, topsatenTensor,
               topsatenTensor, topsatenTensor> &output,
    const topsatenTensor& query,
    const topsatenTensor& key,
    const topsatenTensor& value,
    const topsatenTensor& cu_seqlens_q,
    const topsatenTensor& cu_seqlens_k,
    const topsatenTensor& seqused_k,
    const topsatenTensor& leftpad_k,
    const topsatenTensor& block_table,
    const topsatenTensor& alibi_slopes,
    topsatenScalar_t max_seqlen_q,
    const topsatenScalar_t max_seqlen_k,
    const topsatenScalar_t p_dropout,
    const topsatenScalar_t softmax_scale,
    const bool zero_tensors,
    bool is_causal,
    topsatenScalar_t window_size_left,
    topsatenScalar_t window_size_right,
    topsatenScalar_t softcap,
    const bool return_softmax,
    topsatenGenerator_t& generator,
    topsStream_t stream = nullptr);
```