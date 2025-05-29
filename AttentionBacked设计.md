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
需要从入参`qkv`及`ForwardMeta`中获取到接口所需的信息。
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
### 3.2 `topsvllmMemEfficientAttentionV1`
```c++
/**
 * @brief Multi query kv attention operator.
 *
 * @param output: The output tensor.
 * @param query: Input tensor query.
 * @param key: Input tensor key.
 * @param value: Input tensor value.
 * @param attn_bias: Attention mask.
 * @param dropout_p: Dropout probability.
 * @param scale: Input scale.
 * @param seqlens: Input seqlens.
 * @param mask_mode: Attention mask mode.
 * @param alibi_slopes: Input tensor alibi slopes.
 * @param sliding_window: Input tensor sliding window.
 * @param stream: Tops stream.
 * @return topsatenStatus_t.
 *
 * @note Semantic<br>
 * The core idea of MemEfficientAttentionV1 is to computes Multi-Head attention
 * on query, key and value tensors, using dynamic block diag mask .
 * mask_mode == 1 support dynamic block diag casual mask.
 * mask_mode == 4 support Variable-length attention.
 * @note Flow<br>
 * \image html sdp_flow.png
 *
 * @note Parameters<br>
 * | Parameter Name     | Dimensionality                                                     | Type                  | Default             | Format | Description                                                                                                                                                                                                                                     |
 * |--------------------|--------------------------------------------------------------------|-----------------------|---------------------|--------|-----------------------------------------------------------------|
 * | output             | [1, o_seq_len, o_head_num, head_size]                          | fp16/bf16/fp32/       |                     | n/a    | Output tensor.                                                      |
 * | query              | [1, q_seq_len, q_head_num, head_size]                          | fp16/bf16/fp32/       |                     | n/a    | Input tensor of query.                                              |
 * | key                | [1, kv_seq_len, kv_head_num, head_size]                        | fp16/bf16/fp32/       |                     | n/a    | Input tensor of key.                                                |
 * | value              | [1, kv_seq_len, kv_head_num, head_size]                        | fp16/bf16/fp32/       |                     | n/a    | Input tensor of value.                                              |
 * | attn_bias          | [1, 1, q_seq_len, kv_seq_len]                                  | fp16/bf16/fp32/bool   |                     | n/a    | Block diag mask.                                                    |
 * | dropout_p          |                                                                | float                 |                     | n/a    | Dropout probability.                                                |
 * | scale              |                                                                | float                 | 1 / sqrt(head_size) | n/a    | The scaling of QK^T before applying softmax.                        |
 * | seqlens            | [batch]                                                        | int32_t               |                     | n/a    | A vector with len of each sequence.                                 |
 * | mask_mode          |                                                                | int32_t               |                     | n/a    | Attention mask mode                                                 |
 * | alibi_slopes       | [head_num]                                                     | fp32                  |                     | n/a    | Input tensor alibi slopes.                                          |
 * | sliding_window     |                                                                | int32_t               |                     | n/a    | Input sliding window.                                               |
 * | stream             |                                                                | topsStream_t          | nullptr             | n/a    | Tops stream handle.                                                 |
 *
 * @note Limitation<br>
 * 1. The value of dropout_p must be 0.0.
 * 2. The value of sliding_window must be 0.
 */
topsatenStatus_t TOPSATEN_EXPORT topsvllmMemEfficientAttentionV1(
    topsatenTensor& output, const topsatenTensor& query,
    const topsatenTensor& key, const topsatenTensor& value,
    const topsatenTensor& attn_bias, const topsatenScalar_t& dropout_p,
    const topsatenScalar_t& scale, const std::vector<int32_t>& seqlens,
    const topsatenScalar_t& mask_mode, const topsatenTensor& alibi_slopes,
    const topsatenScalar_t& sliding_window, topsStream_t stream = nullptr);
```
### 3.3 `topsvllmPagedAttentionV1`
```c++
/**
 * @brief Paged attention v1 quant operator.
 *
 * @param output: The output tensor.
 * @param query: Input tensor query.
 * @param key_cache: Input tensor cached key.
 * @param value_cache: Input tensor cached value.
 * @param head_mapping: No use now.
 * @param scale: Scale.
 * @param block_tables: Input tensor block table.
 * @param context_lens: Input tensor context len.
 * @param block_size: Block size.
 * @param max_context_len: Max length of context.
 * @param alibi_slopes: Input tensor alibi slopes.
 * @param kv_cache_dtype: "int8" means int8, "auto" means fp16.
 * @param k_scale: K_scale.
 * @param k_zp: K_zp.
 * @param v_scale: V_scale.
 * @param v_zp: V_zp.
 * @param out_scales: Scales for output.
 * @param stream: Tops stream.
 * @return topsatenStatus_t.
 *
 * @note Semantic<br>
 * 1. Support kv_cache int8 quantization.AlignDown.
 * 2. If out_stales is not None, the output needs to be quantized to
 * INT8 data type based on out_scales.
 *
 * @note Flow<br>
 * \image html paged_attention_v1_quant_flow.png
 *
 * @note Parameters<br>
 * | Parameter Name     | Dimensionality                                                     | Type                  | Default             | Format | Description                                                                                                                                                                                                                                     |
 * |--------------------|--------------------------------------------------------------------|-----------------------|---------------------|--------|-----------------------------------------------------------------------|
 * | output             | [num_seqs, num_heads, head_size]                                   | fp16/bf16/<br>int8_t/ |                     | n/a    | Output tensor with shape(num_seqs, num_heads, head_size).             |
 * | query              | [num_seqs, num_heads, head_size]                                   | fp16/bf16/            |                     | n/a    | Input tensor of query                                                 |
 * | key_cache          | [num_blocks,<br>num_kv_heads,<br>head_size/x,<br>block_size,<br>x] | fp16/bf16/<br>int8_t/ |                     | n/a    | All the physical blocks of key.                                       |
 * | value_cache        | [num_blocks,<br>num_kv_heads,<br>head_size,<br>block_size]         | fp16/bf16/<br>int8_t/ |                     | n/a    | All the physical blocks of value.                                     |
 * | head_mapping       | [num_heads]                                                        | int32_t               | nullptr             | n/a    | No use now.                                                           |
 * | scale              |                                                                    | float                 | 1 / sqrt(head_size) | n/a    | The scaling of QK^T before applying softmax.                          |
 * | block_tables       | [num_seqs,<br>max_num_blocks_per_seq]                              | int32_t               |                     | n/a    | The block indexes for key_cache and value_cache.                      |
 * | context_lens       | [num_seqs]                                                         | int32_t               |                     | n/a    | The context len of each sequence.                                     |
 * | block_size         |                                                                    | int32_t               |                     | n/a    | The size of one block.                                                |
 * | max_context_len    |                                                                    | int32_t               |                     | n/a    | The max len in context_lens tensor.                                   |
 * | alibi_slopes       | [num_heads]                                                        | float                 |                     | n/a    | A bias is added to the attention score.                               |
 * | kv_cache_dtype     |                                                                    | char*                 | "auto"              | n/a    | "int8" means kv-cache is int8 dtype, "auto" means fp16/bf16.          |
 * | k_scale            |                                                                    | float                 | 1.0f                | n/a    | Scale quantizer for key.                                              |
 * | k_zp               |                                                                    | float                 | 0.0f                | n/a    | Qzero quantizer for key                                               |
 * | v_scale            |                                                                    | float                 | 1.0f                | n/a    | Scale quantizer for value.                                            |
 * | v_zp               |                                                                    | float                 | 0.0f                | n/a    | Qzero quantizer for value.                                            |
 * | out_scales         | [1] or [num_heads * head_size]                                     | fp16/bf16/            | None                | n/a    | Support scalar/vector, when it is a scalar, its size() value is 1,<br>or it can be None, representing non quantized output. |
 * | stream             |                                                                    | topsStream_t          | nullptr             | n/a    | Tops stream handle.                                                   |
 *
 * @note Limitation<br>
 * 1. The mem stride of key_cache must be [num_kv_heads * head_size * block_size, head_size * block_size, x, head_size, 1].
 * 2. The mem stride of value_cache must be [num_kv_heads * head_size * block_size, head_size * block_size, 1, head_size].
 *
 */
topsatenStatus_t TOPSATEN_EXPORT topsvllmPagedAttentionV1(
    topsatenTensor& output, const topsatenTensor& query,
    const topsatenTensor& key_cache, const topsatenTensor& value_cache,
    const topsatenTensor& head_mapping, const topsatenScalar_t& scale,
    const topsatenTensor& block_tables, const topsatenTensor& context_lens,
    const topsatenScalar_t& block_size,
    const topsatenScalar_t& max_context_len,
    const topsatenTensor& alibi_slopes,
    const char* kv_cache_dtype,
    const topsatenScalar_t& k_scale, const topsatenScalar_t& k_zp,
    const topsatenScalar_t& v_scale, const topsatenScalar_t& v_zp,
    const topsatenTensor& out_scales,
    topsStream_t stream = nullptr);
```
### 3.4 `topsatenScaledDotProductAttention`
```c++
/**
 * @brief scaled dot product attention operator.
 *
 * @param output: The output tensor.
 * @param query: Input tensor query.
 * shape(batch, q_seq_len, q_heads, head_size).
 * @param key: Input tensor key.
 * @param value: Input tensor value.
 * @param attn_mask: Attention mask shape(batch, q_head_num, q_seq_len, k_seq_len);
 * or shape(q_seq_len, k_seq_len) should expand to (1, 1, q_seq_len, k_seq_len);
 * or shape(k_seq_len) should expand to (1, 1, 1, k_seq_len).
 * @param dropout_p: Dropout probability.
 * @param is_causal: If true, assumes causal attention masking.
 * @param scale: Scale value(1/sqrt(head_size).
 * @param stream: Tops stream.
 * @return topsatenStatus_t.
 *
 * @note Semantic<br>
 * The core idea of ScaledDotProductAttention is to computes Multi-Head attention
 * on query, key and value tensors, using an optional casual mask if passed.
 *
 * @note Flow<br>
 * \image html sdp_flow.png
 *
 * @note Parameters<br>
 * | Parameter Name     | Dimensionality                                                     | Type                  | Default             | Format | Description                                                                                                                                                                                                                                     |
 * |--------------------|--------------------------------------------------------------------|-----------------------|---------------------|--------|---------------------------------------------------------------------|
 * | output             | [batch, o_head_num, o_seq_len, head_size]                          | fp16/bf16/fp32/       |                     | n/a    | Output tensor.                                                      |
 * | query              | [batch, q_head_num, q_seq_len, head_size]                          | fp16/bf16/fp32/       |                     | n/a    | Input tensor of query.                                              |
 * | key                | [batch, k_head_num, kv_seq_len, head_size]                         | fp16/bf16/fp32/       |                     | n/a    | Input tensor of key.                                                |
 * | value              | [batch, v_head_num, kv_seq_len, head_size]                         | fp16/bf16/fp32/       |                     | n/a    | Input tensor of value.                                              |
 * | attn_mask          | [batch, q_head_num, q_seq_len, kv_seq_len]                         | fp16/bf16/fp32/bool/  |                     | n/a    | Attention mask.                                                     |
 * | dropout_p          |                                                                    | float                 |                     | n/a    | Dropout probability.                                                |
 * | is_causal          |                                                                    | bool                  |                     | n/a    | If true, assumes causal attention masking.                          |
 * | scale              |                                                                    | float                 | 1 / sqrt(head_size) | n/a    | The scaling of QK^T before applying softmax.                        |
 * | stream             |                                                                    | topsStream_t          | nullptr             | n/a    | Tops stream handle.                                                 |
 *
 * @note Limitation<br>
 * 1. The value of dropout_p must be 0.0.
 *
 */
topsatenStatus_t TOPSATEN_EXPORT topsatenScaledDotProductAttention(
    topsatenTensor &output, const topsatenTensor &query,
    const topsatenTensor &key, const topsatenTensor &value,
    const topsatenTensor &attn_mask, const double dropout_p,
    const bool is_causal, const topsatenScalar_t &scale,
    topsStream_t stream = nullptr);
```