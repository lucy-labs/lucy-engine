#pragma once
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    V100_OK = 0,
    V100_ERR_INVALID_ARG = 1,
    V100_ERR_CUDA = 2,
    V100_ERR_UNSUPPORTED = 3
} v100_status_t;

typedef enum {
    V100_QUANT_FP16 = 0,
    V100_QUANT_NVFP4 = 1,
    V100_QUANT_AWQ_INT4_G32 = 2,
    V100_QUANT_AWQ_INT4_G128 = 3,
    V100_QUANT_FP8_E4M3 = 4
} v100_quant_t;

typedef struct {
    int32_t tile_m;
    int32_t tile_n;
    int32_t tile_k;
    int32_t split_k;
} v100_gemm_lut_entry_t;

typedef struct {
    float max_logit_margin;
    float min_prob_ratio;
    int32_t top_k;
    int32_t strict_greedy;
} v100_relax_cfg_t;

typedef void* v100_graph_handle_t;

/* 1. 공용 양자화 행렬곱 (uint4 128비트 벡터 GEMV / M>8 WMMA 더블버퍼 텐서코어 GEMM) */
v100_status_t v100_sm70_quant_linear_f16(
    const void* x_f16, const void* w_packed, const void* scales_f16,
    const void* zeros_packed, void* y_f16,
    int32_t M, int32_t N, int32_t K, v100_quant_t quant_type,
    const v100_gemm_lut_entry_t* lut_override, void* cuda_stream
);

/* 2. 공용 MoE 그룹 행렬곱 (QwenNext-Flash · 딥시크 · 신형 MoE 공용) */
v100_status_t v100_sm70_moe_grouped_linear_f16(
    const void* x_f16, const void* w_experts_packed, const void* scales_f16,
    const int32_t* expert_ids, const float* expert_weights, void* y_f16,
    int32_t num_tokens, int32_t top_k, int32_t N, int32_t K,
    v100_quant_t quant_type, void* cuda_stream
);

/* 3-A. 원패스 융합 RMSNorm + RoPE */
v100_status_t v100_sm70_fused_rmsnorm_rope_f16(
    const void* x_f16, const void* norm_weight_f16, const int32_t* positions,
    void* out_f16, int32_t num_tokens, int32_t hidden_size, int32_t head_dim,
    float eps, float rope_theta, void* cuda_stream
);

/* 3-B. 원패스 융합 Residual Add + RMSNorm (커널 런치 절감) */
v100_status_t v100_sm70_fused_residual_rmsnorm_f16(
    void* residual_f16, const void* delta_f16, const void* norm_weight_f16,
    void* out_f16, int32_t num_tokens, int32_t hidden_size, float eps, void* cuda_stream
);

/* 4-A. Flash-V100 Split-K 디코드 GQA 어텐션 (FP16 / FP8-E4M3 KV, 긴 문맥 병렬 분할) */
v100_status_t v100_sm70_attention_step_f16(
    const void* q_f16, const void* k_cache, const void* v_cache,
    const int32_t* seq_lens, void* out_f16,
    int32_t batch_size, int32_t max_seq_len, int32_t num_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t is_fp8_kv, float kv_scale, void* cuda_stream
);

/* 4-B. GDN 선형 어텐션 1-Pass 순환 상태 갱신 (공유메모리 q/k 캐싱 + 레지스터 갱신) */
v100_status_t v100_sm70_gdn_linear_attn_step_f16(
    const void* q_f16, const void* k_f16, const void* v_f16,
    const float* decay_f32, const float* beta_f32, float* state_f32, void* out_f16,
    int32_t batch_size, int32_t num_heads, int32_t head_dim, void* cuda_stream
);

/* 5. NVLink TP4/TP8 커스텀 올리듀스 (PACK32 + IPC 스핀 배리어) */
v100_status_t v100_sm70_nvlink_allreduce_f16(
    void* local_buf_f16, void** peer_bufs_f16, uint32_t** peer_flags,
    uint32_t step_seq, int32_t num_elems, int32_t rank, int32_t world_size, void* cuda_stream
);

/* 6. 공용 초안 검증기 (MTP / DFlash2 + Relaxed Greedy 완화 수락) */
v100_status_t v100_sm70_relaxed_verify_topk(
    const int32_t* draft_tokens, const int32_t* target_topk_ids,
    const float* target_topk_logits, int32_t* accepted_tokens,
    int32_t* accepted_counts, int32_t batch_size, int32_t k_spec,
    v100_relax_cfg_t cfg, void* cuda_stream
);

/* 7. 순수 러스트/C++용 CUDA Graph 캡처·실행 API (파이썬 런타임 0%) */
v100_status_t v100_sm70_graph_begin_capture(void* cuda_stream);
v100_status_t v100_sm70_graph_end_capture(void* cuda_stream, v100_graph_handle_t* out_graph);
v100_status_t v100_sm70_graph_launch(v100_graph_handle_t graph, void* cuda_stream);
v100_status_t v100_sm70_graph_destroy(v100_graph_handle_t graph);


/* 8-A. 프리필(pf_hi) 전용 고속 4비트 -> FP16 블록 역양자화 (cuBLASLt FP16 텐서코어 직결용) */
v100_status_t v100_sm70_dequant_fp16_block(
    const void* w_packed, const void* scales_f16, const void* zeros_packed,
    void* w_f16_out, int32_t N, int32_t K, v100_quant_t quant_type, void* cuda_stream
);

/* 8-B. 인과(Causal) 블록 스킵 + 역순 스케줄링 Flash-V100 프리필 어텐션 */
v100_status_t v100_sm70_flash_prefill_causal_f16(
    const void* q_f16, const void* k_f16, const void* v_f16, void* out_f16,
    int32_t batch_size, int32_t seq_len, int32_t num_heads, int32_t num_kv_heads,
    int32_t head_dim, void* cuda_stream
);

/* 8-C. GDN 선형 어텐션 청크 병렬 프리필 (27B · QwenNext-Flash 하이브리드 75% 층 공용) */
v100_status_t v100_sm70_gdn_chunk_prefill_f16(
    const void* q_f16, const void* k_f16, const void* v_f16,
    const float* decay_f32, const float* beta_f32, float* state_f32, void* out_f16,
    int32_t batch_size, int32_t seq_len, int32_t num_heads, int32_t head_dim, void* cuda_stream
);


/* 8-D. 프리필(pf_hi) cuBLAS FP16 텐서코어(125 TFLOPS) 직결 선형층 (dequant -> cublasGemmEx) */
v100_status_t v100_sm70_prefill_linear_f16(
    const void* x_f16, const void* w_packed, const void* scales_f16, const void* zeros_packed,
    void* w_f16_scratch, void* y_f16, int32_t M, int32_t N, int32_t K,
    v100_quant_t quant_type, void* cuda_stream
);

/* 9. 순수 러스트용 GPU 메모리·디바이스·스트림 관리 C ABI (파이썬 PyTorch 0%) */
v100_status_t v100_sm70_set_device(int32_t device_id);
v100_status_t v100_sm70_malloc(void** dev_ptr, size_t bytes);
v100_status_t v100_sm70_free(void* dev_ptr);
v100_status_t v100_sm70_memcpy_h2d(void* dst_dev, const void* src_host, size_t bytes, void* cuda_stream);
v100_status_t v100_sm70_memcpy_d2h(void* dst_host, const void* src_dev, size_t bytes, void* cuda_stream);
v100_status_t v100_sm70_stream_create(void** out_stream);
v100_status_t v100_sm70_stream_sync(void* cuda_stream);
v100_status_t v100_sm70_stream_destroy(void* cuda_stream);


/* 10. 홈랩 실전 교훈 반영 업그레이드: 동적 SM 조회 · 정렬 그룹 MoE 프리필 · 2블록 MoE 디코드 · q<=8 3D Split-K · aux_stream 이벤트 */
v100_status_t v100_sm70_device_sm_count(int32_t device_id, int32_t* out_sm_count);

/* 10-A. 전문가별 정렬 그룹 MoE 프리필 GEMM (청크 m=1 GEMV 대비 8~9배 가속 구조) */
v100_status_t v100_sm70_moe_sorted_prefill_gemm_f16(
    const void* x_f16, const void* w_experts_packed, const void* scales_f16,
    const int32_t* sorted_token_ids, const int32_t* expert_offsets,
    const float* sorted_weights, void* y_f16,
    int32_t num_experts, int32_t N, int32_t K,
    v100_quant_t quant_type, void* cuda_stream
);

/* 10-B. 소배치(bsz*k <= 256) 2블록 분산 MoE 디코드 (V100 80 SM 점유율 2배) */
v100_status_t v100_sm70_moe_decode_coop2_f16(
    const void* x_f16, const void* w_experts_packed, const void* scales_f16,
    const int32_t* expert_ids, const float* expert_weights, void* y_f16,
    int32_t num_tokens, int32_t top_k, int32_t N, int32_t K,
    v100_quant_t quant_type, void* cuda_stream
);

/* 10-C. DFlash2/MTP 검증용 3D Split-K 어텐션 (q_len <= 8, 2D 폴백 차단) */
v100_status_t v100_sm70_attention_verify_3d_f16(
    const void* q_f16, const void* k_cache, const void* v_cache,
    const int32_t* seq_lens, void* out_f16,
    int32_t batch_size, int32_t q_len, int32_t max_seq_len,
    int32_t num_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t is_fp8_kv, float kv_scale, void* cuda_stream
);

/* 10-D. aux_stream 듀얼 스트림 오버랩용 경량 CUDA Event API */
v100_status_t v100_sm70_event_create(void** out_event);
v100_status_t v100_sm70_event_record(void* event, void* cuda_stream);
v100_status_t v100_sm70_stream_wait_event(void* cuda_stream, void* event);
v100_status_t v100_sm70_event_destroy(void* event);
int32_t v100_sm70_event_query(void* event);
v100_status_t v100_sm70_add_f32_to_f16(void* dst_f16_inout, const float* add_f32, int32_t n, void* st);
v100_status_t v100_sm70_add_f32_pair_to_f16(const float* a_f32, const float* b_f32, void* dst_f16, int32_t n, void* st);


/* 11-A. Volta 전용 센티널 내장 volatile 8B LL NVLink 올리듀스 (4B half2 + 4B step_seq, st.cg/ld.cv 금지) */
v100_status_t v100_sm70_nvlink_allreduce_ll8b_f16(
    void* local_buf_f16, uint64_t* local_inbox_ll8b, uint64_t** peer_inboxes_ll8b,
    uint32_t step_seq, int32_t num_elems, int32_t rank, int32_t world_size, void* cuda_stream
);

/* 11-B. SM70 FP8 스칼라 폴백 차단용 INT8 KV(위치·헤드별 스케일, KLD +0.0000) 3D Split-K 어텐션 (q_len <= 8) */
v100_status_t v100_sm70_attention_int8kv_3d_f16(
    const void* q_f16, const int8_t* k_cache_i8, const int8_t* v_cache_i8,
    const float* k_scales, const float* v_scales, const int32_t* seq_lens, void* out_f16,
    int32_t batch_size, int32_t q_len, int32_t max_seq_len,
    int32_t num_heads, int32_t num_kv_heads, int32_t head_dim, void* cuda_stream
);


/* 12. 실제 ./models/qwen-27b-nvfp4 체크포인트 직결 커널 3종 (F8_E4M3 어텐션 · NVFP4+F8스케일 MLP/lm_head · SwiGLU) */
v100_status_t v100_sm70_fp8_linear_f16(
    const void* x_f16, const uint8_t* w_fp8, float w_scale, void* y_f16,
    int32_t M, int32_t N, int32_t K, void* cuda_stream
);
v100_status_t v100_sm70_nvfp4_f8scale_gemv_f16(
    const void* x_f16, const uint8_t* w_u8, const uint8_t* w_scale_f8, float w_scale_2,
    void* y_f16, int32_t M, int32_t N, int32_t K, void* cuda_stream
);
v100_status_t v100_sm70_swiglu_f16(
    const void* gate_f16, const void* up_f16, void* out_f16, int32_t num_elems, void* cuda_stream
);


/* 13. 대량 병렬(M > 4) 자동 cuBLAS FP16 텐서코어 분기 (FP8 / NVFP4+F8스케일 공용) */
v100_status_t v100_sm70_fp8_batch_linear_f16(
    const void* x_f16, const uint8_t* w_fp8, float w_scale, void* w_f16_scratch,
    void* y_f16, int32_t M, int32_t N, int32_t K, void* cuda_stream
);
v100_status_t v100_sm70_nvfp4_f8scale_batch_linear_f16(
    const void* x_f16, const uint8_t* w_u8, const uint8_t* w_scale_f8, float w_scale_2,
    void* w_f16_scratch, void* y_f16, int32_t M, int32_t N, int32_t K, void* cuda_stream
);

v100_status_t v100_sm70_paged_kv_gather_q8(
    const void* k_pool_i8, const void* v_pool_i8,
    const void* k_scale_f16, const void* v_scale_f16,
    const int32_t* page_table, int32_t slot, int32_t max_pages_per_slot,
    void* k_out_i8, void* v_out_i8, void* ks_out_f16, void* vs_out_f16,
    int32_t prefix_len, int32_t kv_bytes_per_tok, int32_t sc_bytes_per_tok,
    void* cuda_stream
);
v100_status_t v100_sm70_paged_kv_scatter_q8(
    const void* k_in_i8, const void* v_in_i8,
    const void* ks_in_f16, const void* vs_in_f16,
    const int32_t* page_table, int32_t slot, int32_t max_pages_per_slot,
    void* k_pool_i8, void* v_pool_i8, void* k_scale_f16, void* v_scale_f16,
    int32_t prefix_len, int32_t kv_bytes_per_tok, int32_t sc_bytes_per_tok,
    void* cuda_stream
);

v100_status_t v100_sm70_ml5_wide_init_f16_to_f32(
    const void* emb_f16, float* x_state_f32, int32_t M, int32_t H, void* cuda_stream
);
/* If norm_w_f16 == NULL, writes raw weighted-sum WideResidual readout (pre-norm) to out_f16 */
v100_status_t v100_sm70_ml5_wide_read_rmsnorm_f16(
    const float* x_state_f32, const float* read_logit_f32, const void* norm_w_f16,
    void* out_f16, int32_t M, int32_t H, float eps, void* cuda_stream
);
v100_status_t v100_sm70_ml5_wide_write_f16(
    float* x_state_f32, const void* upd_f16, const float* write_logit_f32,
    const float* ret_logit_f32, float max_forget, int32_t M, int32_t H, void* cuda_stream
);
v100_status_t v100_sm70_ml5_clamped_relu2_f16(
    const void* x_f16, void* out_f16, int64_t n, float clamp_scale, void* cuda_stream
);
v100_status_t v100_sm70_ml5_sigmoid_bias_topk_f32(
    const float* logits_f32, const float* bias_f32,
    int32_t* topk_ids, float* topk_weights,
    int32_t M, int32_t E, int32_t top_k, float routed_scale, void* cuda_stream
);
/* Requires 16-byte aligned h_lat_f16/w1_u8/w2_u8/mid_f16 when e_local > 0; e_local == 0 zeros y_f16 */
v100_status_t v100_sm70_ml5_mxfp4_latent_moe_f16(
    const void* h_lat_f16,
    const uint8_t* w1_u8, const uint8_t* sc1_u8,
    const uint8_t* w2_u8, const uint8_t* sc2_u8,
    const int32_t* topk_ids, const float* topk_weights,
    void* mid_f16, void* y_f16,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local,
    int32_t d_lat, int32_t d_inter, float clamp_scale, void* cuda_stream
);
v100_status_t v100_sm70_ml5_causal_conv1d_silu_f16(
    const void* x_f16, const void* w_f16, void* conv_state_f16, void* y_f16,
    int32_t M, int32_t C, int32_t k_conv, void* cuda_stream
);
v100_status_t v100_sm70_ml5_gdp_rank3_f16(
    const void* q_f16, const void* k_f16, const void* v_f16,
    const void* beta_logits_f16, const void* decay_f16,
    const void* a_log_f16, const void* dt_bias_f16,
    float* state_f32, void* o_f16,
    int32_t M, int32_t n_heads, float q_scale, float l2_eps, void* cuda_stream
);
v100_status_t v100_sm70_ml5_gdp_rmsnorm_gated64_f16(
    const void* o_f16, const void* gate_f16, const void* w_f16, void* out_f16,
    int32_t M, int32_t n_heads, float eps, void* cuda_stream
);
v100_status_t v100_sm70_ml5_mqa_nope_f16(
    const void* q_f16, const void* k_new_f16, const void* v_new_f16,
    void* k_cache_f16, void* v_cache_f16, void* out_f16,
    int32_t M, int32_t pos_start, int32_t max_seq, int32_t n_q_heads, int32_t head_dim,
    float sm_scale, void* cuda_stream
);
v100_status_t v100_sm70_ml5_argmax_f32(
    const float* logits_f32, int32_t vocab_local, int32_t* out_id, float* out_val, void* cuda_stream
);
v100_status_t v100_sm70_ml5_topk16_f32(
    const float* logits_f32, int32_t vocab_local, int32_t* out_ids, float* out_vals, void* cuda_stream
);
/* 1 <= k_out <= 64, k_out <= vocab_local; excludes NaN, distinguishes empty sentinel from -inf */
v100_status_t v100_sm70_ml5_topk64_f32(
    const float* logits_f32, int32_t vocab_local, int32_t k_out,
    int32_t* out_ids, float* out_vals, void* cuda_stream
);
/* Phase 1B: Standard LayerNorm (mean-centered + optional bias, in-place safe) */
v100_status_t v100_sm70_ml5_layernorm_f16(
    const void* x_f16, const void* w_f16, const void* b_f16, void* out_f16,
    int32_t M, int32_t D, float eps, void* cuda_stream
);
/* Phase 1B: Top-K Sparse NoPE MQA (appends k_new/v_new then attends over sel_idx[m, 0..max_sel]) */
v100_status_t v100_sm70_ml5_mqa_nope_sparse_f16(
    const void* q_f16, const void* k_new_f16, const void* v_new_f16,
    void* k_cache_f16, void* v_cache_f16, const int32_t* sel_idx, void* out_f16,
    int32_t M, int32_t pos_start, int32_t max_seq, int32_t max_sel,
    int32_t n_q_heads, int32_t head_dim, float sm_scale, void* cuda_stream
);
/* Phase 2: Fused GDP [M, 772*n_heads] projection split for M > 1 */
v100_status_t v100_sm70_ml5_gdp_split_proj_f16(
    const void* proj_f16,
    void* q_f16, void* k_f16, void* v_f16,
    void* beta_f16, void* decay_f16, void* gate_f16,
    int32_t M, int32_t n_heads, void* cuda_stream
);
/* Phase 2: 1-kernel 4-rank NVLink P2P direct FP16 AllReduce (FP32 accumulation) */
v100_status_t v100_sm70_ml5_p2p_allreduce4_f16(
    const void* p0, const void* p1, const void* p2, const void* p3,
    void* out_f16, int64_t n_elems, void* cuda_stream
);
/* Phase 2: Async D2D byte copy on current device */
v100_status_t v100_sm70_ml5_memcpy_d2d(
    void* dst_dev, const void* src_dev, size_t bytes, void* cuda_stream
);
/* Phase 2: Megatron MTP fused RMSNorm + concat [norm_e(e), norm_h(h)] -> [M, 2*H] */
v100_status_t v100_sm70_ml5_mtp_concat_rmsnorm_f16(
    const void* e_f16, const void* h_f16,
    const void* norm_e_w_f16, const void* norm_h_w_f16,
    void* out_2h_f16, int32_t M, int32_t H, float eps, void* cuda_stream
);
/* Phase 2: Causal Conv1d(K=4)+SiLU with per-step [M, C, 3] history for MTP verify rollback */
v100_status_t v100_sm70_ml5_causal_conv1d_silu_hist_f16(
    const void* x_f16, const void* w_f16, void* conv_state_f16, void* y_f16,
    void* conv_hist_f16, int32_t M, int32_t C, int32_t k_conv, void* cuda_stream
);
/* Phase 2: GDP Rank-3 Householder with per-step [M, n_heads, 64, 128] history for MTP verify rollback */
v100_status_t v100_sm70_ml5_gdp_rank3_hist_f16(
    const void* q_f16, const void* k_f16, const void* v_f16,
    const void* beta_logits_f16, const void* decay_f16,
    const void* a_log_f16, const void* dt_bias_f16,
    float* state_f32, void* o_f16, float* state_hist_f32,
    int32_t M, int32_t n_heads, float q_scale, float l2_eps, void* cuda_stream
);
/* Phase 2B: CUDA-Graph-safe dense MQA NoPE reading pos_start from device pointer d_pos */
v100_status_t v100_sm70_ml5_mqa_nope_dynpos_f16(
    const void* q_f16, const void* k_new_f16, const void* v_new_f16,
    void* k_cache_f16, void* v_cache_f16, void* out_f16,
    int32_t M, const int32_t* d_pos, int32_t max_seq, int32_t n_q_heads, int32_t head_dim,
    float sm_scale, void* cuda_stream
);
/* Phase 2B: GPU-resident FP16 embedding lookup [M] token_ids -> [M, H] FP16 (CUDA Graph safe) */
v100_status_t v100_sm70_ml5_embed_lookup_f16(
    const int32_t* d_tok_ids, const void* emb_table_f16, void* out_f16,
    int32_t M, int32_t H, int32_t vocab_size, void* cuda_stream
);
/* Phase 3: Fused WideResidual / GDP Conv3 / MoE Gate+Down / GEMV+CReLU2 / DSA Split / Batch Restore / LL8B Argmax4 */
v100_status_t v100_sm70_ml5_wide_read2_rmsnorm_f16(
    const float* x_state_f32,
    const float* rl0, const void* nw0, void* out0,
    const float* rl1, const void* nw1, void* out1,
    int32_t M, int32_t H, float eps, void* cuda_stream
);
v100_status_t v100_sm70_ml5_wide_write_read_rmsnorm_f16(
    float* x_state_f32, const void* upd_f16,
    const float* write_logit_f32, const float* ret_logit_f32, float max_forget,
    const float* read_logit_f32, const void* norm_w_f16, void* out_f16,
    int32_t M, int32_t H, float eps, void* cuda_stream
);
v100_status_t v100_sm70_ml5_wide_add2_write_f16(
    float* x_state_f32, const void* upd_a_f16, const void* upd_b_f16,
    const float* write_logit_f32, const float* ret_logit_f32,
    float max_forget, int32_t M, int32_t H, void* cuda_stream
);
v100_status_t v100_sm70_ml5_gdp_conv3_silu_f16(
    const void* proj_f16,
    const void* qw, void* qst, void* qout,
    const void* kw, void* kst, void* kout,
    const void* vw, void* vst, void* vout,
    void* beta_out, void* decay_out, void* gate_out,
    int32_t M, int32_t n_heads, void* cuda_stream
);
v100_status_t v100_sm70_ml5_gdp_conv3_silu_hist_f16(
    const void* proj_f16,
    const void* qw, void* qst, void* qout, void* qhist,
    const void* kw, void* kst, void* kout, void* khist,
    const void* vw, void* vst, void* vout, void* vhist,
    void* beta_out, void* decay_out, void* gate_out,
    int32_t M, int32_t n_heads, void* cuda_stream
);
v100_status_t v100_sm70_ml5_moe_gate_down_gemv_f16(
    const void* x_f16, const void* w_gd_f16, float* y_gate_f32, void* y_down_f16,
    int32_t M, int32_t N_gate, int32_t N_down, int32_t K, void* cuda_stream
);
v100_status_t v100_sm70_ml5_f16_gemv_crelu2_f16(
    const void* x_f16, const void* w_f16, void* y_f16,
    int32_t M, int32_t N, int32_t K, float clamp_scale, void* cuda_stream
);
v100_status_t v100_sm70_ml5_dsa_split_qkv_f16(
    const void* qkv_f16, void* q_out, void* k_out, void* v_out, void* idx_k_out,
    int32_t M, int32_t q_d, int32_t k_d, int32_t v_d, int32_t idx_d, void* cuda_stream
);
v100_status_t v100_sm70_ml5_mqa_kv_append_strided_f16(
    const void* kv_proj_f16, void* k_cache_f16, void* v_cache_f16, void* idx_k_out,
    int32_t M, int32_t pos_start, int32_t max_seq, int32_t head_dim, int32_t idx_dim, void* cuda_stream
);
v100_status_t v100_sm70_ml5_gdp_restore_batch_f32(
    const uint64_t* ptrs_dev, int32_t n_layers, int32_t step_idx, void* cuda_stream
);
v100_status_t v100_sm70_ml5_ll8b_argmax4_f32(
    const int32_t* local_ids, const float* local_vals, int32_t* out_global_ids,
    uint64_t* local_inbox_ll8b, uint64_t** peer_inboxes_ll8b, uint32_t* timeout_cnt,
    const uint32_t* d_base_seq, uint32_t seq_offset,
    int32_t n_rows, int32_t vocab_start, int32_t eos_id,
    int32_t max_h2_stride, int32_t rank, int32_t world_size, void* cuda_stream
);
v100_status_t v100_sm70_ml5_mxfp4_latent_moe_ws_f16(
    const void* h_lat_f16,
    const uint8_t* w1_u8, const uint8_t* sc1_u8,
    const uint8_t* w2_u8, const uint8_t* sc2_u8,
    const int32_t* topk_ids, const float* topk_weights,
    void* mid_f16, void* y_f16,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local,
    int32_t d_lat, int32_t d_inter, float clamp_scale,
    void* moe_ws, size_t moe_ws_bytes, void* cuda_stream
);


/* 16. Muse-Glimmer-1.5-30B (QAD fractional_q4 + Gated SWA/NoPE MQA + DFlash-2) SM70/SM60 ABI */
v100_status_t v100_sm70_mg_fq4_linear_f16(
    const void* x_f16, const uint32_t* qw, const void* wmeta_h2,
    void* y_f16, void* ws_f16, size_t ws_bytes,
    int32_t M, int32_t N, int32_t K, void* st);
v100_status_t v100_sm70_mg_fq4_lmhead_f32(
    const void* x_f16, const uint32_t* qw, const void* wmeta_h2,
    float* y_f32, int32_t M, int32_t N, int32_t K,
    float out_scale, float softcap, void* st);
v100_status_t v100_sm70_mg_fq4_lmhead_ws_f32(
    const void* x_f16, const uint32_t* qw, const void* wmeta_h2,
    float* y_f32, void* ws_f16, size_t ws_bytes,
    int32_t M, int32_t N, int32_t K,
    float out_scale, float softcap, void* st);
v100_status_t v100_sm70_mg_fq4_embed_lookup_f16(
    const int32_t* d_tok_ids, const uint32_t* qw, const void* wmeta_h2,
    void* out_raw_f16, void* out_normed_f16,
    int32_t M, int32_t vocab_size, int32_t H, float eps, void* st);
v100_status_t v100_sm70_mg_rmsnorm_f32_to_f16(
    const float* x_f32, const void* w_f16, void* y_f16,
    int32_t M, int32_t H, float eps, void* st);
v100_status_t v100_sm70_mg_post_norm_add_f16_to_f32(
    const void* branch_f16, const void* w_f16, float* res_f32,
    int32_t M, int32_t H, float eps, void* st);
v100_status_t v100_sm70_mg_f32_to_f16_tap(
    const float* src_f32, void* dst_tap_f16,
    int32_t M, int32_t H, int32_t n_taps, int32_t tap_idx, void* st);
v100_status_t v100_sm70_mg_qk_norm_rope_kv_write_f16(
    void* q_f16, const void* k_f16, const void* v_f16,
    void* k_cache, void* v_cache,
    const int32_t* d_pos, int32_t pos_fallback,
    int32_t M, int32_t n_qh, int32_t hd, int32_t ring_cap,
    int32_t use_rope, float theta, float qk_scale, float eps, void* st);
v100_status_t v100_sm70_mg_mqa_attn_gated_f16(
    const void* q_f16, const void* gate_f16,
    const void* k_cache, const void* v_cache, void* out_f16,
    const int32_t* d_pos, int32_t pos_fallback,
    int32_t M, int32_t n_qh, int32_t hd, int32_t sliding_window, int32_t ring_cap, void* st);
v100_status_t v100_sm70_mg_dflash_ctx_kv_write_f16(
    const void* k_f16, const void* v_f16, const void* k_norm_w,
    void* k_ring, void* v_ring,
    int32_t pos_start, int32_t M, int32_t n_kv, int32_t hd, int32_t ring_cap,
    float theta, float eps, void* st);
v100_status_t v100_sm70_mg_dflash_attn_ring_f16(
    const void* q_f16, const void* k_ring, const void* v_ring,
    const void* kn_f16, const void* vn_f16, void* out_f16,
    int32_t B, int32_t c_len, int32_t c_lo, int32_t pos_start,
    int32_t win, int32_t ring_cap, int32_t n_qh, int32_t n_kv, int32_t hd, void* st);
v100_status_t v100_sm70_mg_dflash_dyn_conv_f16_add_f32(
    const void* x_f16, const float* dyn_p, const void* base,
    float* res_f32, int32_t B, int32_t H, int32_t gs, int32_t dyn_stride, int32_t dyn_off, void* st);

v100_status_t v100_sm70_mg_split_qkvg_f16(
    const void* qkvg, void* q_out, void* k_out, void* v_out, void* g_out,
    int32_t M, int32_t nq, int32_t nkv, void* st);
v100_status_t v100_sm70_mg_qk_norm_rope_kv_write_gqa_f16(
    void* q_f16, const void* k_f16, const void* v_f16,
    void* k_cache, void* v_cache,
    const int32_t* d_pos, int32_t pos_fallback,
    int32_t M, int32_t n_qh, int32_t n_kv, int32_t hd, int32_t ring_cap,
    int32_t use_rope, float theta, float qk_scale, float eps, void* st);
v100_status_t v100_sm70_mg_mqa_attn_gated_gqa_f16(
    const void* q_f16, const void* gate_f16,
    const void* k_cache, const void* v_cache, void* out_f16,
    const int32_t* d_pos, int32_t pos_fallback,
    int32_t M, int32_t n_qh, int32_t n_kv, int32_t hd, int32_t sliding_window, int32_t ring_cap, void* st);
v100_status_t v100_sm70_mg_fused_gu_swiglu_f16(
    const void* gu, void* out, int32_t M, int32_t inter, void* st);
v100_status_t v100_sm70_mg_p2p_sys_barrier(
    uint32_t* my_bar, uint32_t** peer_bars, uint32_t* timeout_cnt,
    const uint32_t* d_base_seq, uint32_t seq_off, int32_t rank, int32_t world_size, void* st);

v100_status_t v100_sm70_mg_qk_norm_rope_kv_write_gqa_batch_f16(
    void* q_f16, const void* k_f16, const void* v_f16,
    void* k_cache, void* v_cache,
    const int32_t* d_slot_ids, const int32_t* d_pos_arr,
    int32_t M, int32_t n_qh, int32_t n_kv, int32_t hd,
    int32_t kv_cap, int32_t ring_cap,
    int32_t use_rope, float theta, float qk_scale, float eps, void* st);
v100_status_t v100_sm70_mg_mqa_attn_gated_gqa_batch_f16(
    const void* q_f16, const void* gate_f16,
    const void* k_cache, const void* v_cache, void* out_f16,
    const int32_t* d_slot_ids, const int32_t* d_pos_arr,
    int32_t M, int32_t n_qh, int32_t n_kv, int32_t hd,
    int32_t kv_cap, int32_t sliding_window, int32_t ring_cap, void* st);
v100_status_t v100_sm70_mg_argmax_batch_f32(
    const float* logits_f32, int32_t M, int32_t N,
    int32_t* out_ids, float* out_vals, void* st);
v100_status_t v100_sm70_mg_host_alloc_pinned(void** out_ptr, size_t bytes);
v100_status_t v100_sm70_mg_host_free_pinned(void* ptr);
v100_status_t v100_sm70_mg_mem_info(int32_t dev_id, size_t* free_bytes, size_t* total_bytes);
v100_status_t v100_sm70_mg_p2p_nvlink_ok(int32_t dev_a, int32_t dev_b);
v100_status_t v100_sm70_mg_mqa_attn_gated_gqa_splitk_f16(
    const void* q_f16, const void* gate_f16, const void* k_cache, const void* v_cache,
    void* out_f16, float* split_ws, size_t split_ws_bytes,
    const int32_t* d_pos, int32_t pos_fallback,
    int32_t M, int32_t n_qh, int32_t n_kv, int32_t hd,
    int32_t sliding_window, int32_t ring_cap, int32_t force_split_k, void* st);
v100_status_t v100_sm70_mg_mqa_attn_gated_gqa_batch_splitk_f16(
    const void* q_f16, const void* gate_f16, const void* k_cache, const void* v_cache,
    void* out_f16, float* split_ws, size_t split_ws_bytes,
    const int32_t* d_slot_ids, const int32_t* d_pos_arr,
    int32_t M, int32_t n_qh, int32_t n_kv, int32_t hd,
    int32_t kv_cap, int32_t sliding_window, int32_t ring_cap, void* st);
v100_status_t v100_sm70_mg_flash_prefill_gated_wmma_f16(
    const void* q_f16, const void* gate_f16, const void* k_cache, const void* v_cache,
    void* out_f16, int32_t pos_start, int32_t M, int32_t n_qh, int32_t n_kv,
    int32_t hd, int32_t sliding_window, int32_t ring_cap, void* st);
v100_status_t v100_sm70_mg_fused_post_norm_add_rmsnorm_f16(
    const void* branch_f16, const void* post_w_f16, float* res_f32,
    const void* next_w_f16, void* out_f16,
    int32_t M, int32_t H, float post_eps, float next_eps, void* st);

v100_status_t v100_sm70_ml5_gdp_conv3_silu_batch_f16(
    const void* proj_f16,
    const void* qw, void* qst_pool, void* qout,
    const void* kw, void* kst_pool, void* kout,
    const void* vw, void* vst_pool, void* vout,
    void* beta_out, void* decay_out, void* gate_out,
    const int32_t* d_slot_ids,
    int32_t B, int32_t n_heads, int32_t max_slots, void* st);
v100_status_t v100_sm70_ml5_gdp_rank3_batch_f16(
    const void* q_f16, const void* k_f16, const void* v_f16,
    const void* beta_logits_f16, const void* decay_f16,
    const void* a_log_f16, const void* dt_bias_f16,
    float* state_pool_f32, void* o_f16,
    const int32_t* d_slot_ids,
    int32_t B, int32_t n_heads, int32_t max_slots, float q_scale, float l2_eps, void* st);
v100_status_t v100_sm70_ml5_fp4_pack_e8m0_batch_f16(
    const void* x_f16, uint8_t* out_fp4_pool, uint8_t* out_scale_pool,
    const int32_t* d_slot_ids, const int32_t* d_positions,
    int32_t B, int32_t D, int32_t max_seq, int32_t max_slots, void* st);
v100_status_t v100_sm70_ml5_mqa_nope_batch_f16(
    const void* q_f16, const void* k_new_f16, const void* v_new_f16,
    void* k_cache_pool_f16, void* v_cache_pool_f16, void* out_f16,
    const int32_t* d_slot_ids, const int32_t* d_positions,
    int32_t B, int32_t max_seq, int32_t max_slots, int32_t n_q_heads, int32_t head_dim,
    float sm_scale, int32_t skip_gt_kv, void* st);
v100_status_t v100_sm70_ml5_dsa_indexer_score_batch_f16(
    const void* iq_f16, const float* iw_f32,
    const uint8_t* ik_fp4_pool, const uint8_t* ik_sc_pool,
    float* scores_out,
    const int32_t* d_slot_ids, const int32_t* d_positions,
    int32_t B, int32_t H_idx, int32_t D_idx,
    int32_t max_seq, int32_t max_slots,
    int32_t k_stride, int32_t skip_le_kv, void* st);
v100_status_t v100_sm70_ml5_dsa_indexer_score_prefill_tile_f16(
    const void* iq_f16, const float* iw_f32,
    const uint8_t* ik_fp4, const uint8_t* ik_sc,
    float* scores_out,
    int32_t M, int32_t H_idx, int32_t D_idx, int32_t k_start, int32_t k_count, void* st);
v100_status_t v100_sm70_ml5_dsa_topk_causal_f32(
    const float* scores, int32_t* out_sel,
    int32_t M, int32_t k_stride, int32_t pos_start,
    int32_t max_seq, int32_t topk, void* st);
v100_status_t v100_sm70_ml5_dsa_topk_causal_batch_f32(
    const float* scores, int32_t* out_sel,
    const int32_t* d_positions,
    int32_t B, int32_t k_stride, int32_t max_seq,
    int32_t topk, int32_t skip_le_topk, void* st);
v100_status_t v100_sm70_ml5_mqa_nope_sparse_ws_f16(
    const void* q_f16, const void* k_new_f16, const void* v_new_f16,
    void* k_cache_f16, void* v_cache_f16, const int32_t* sel_idx, void* out_f16,
    int32_t M, int32_t pos_start, int32_t max_seq, int32_t max_sel,
    int32_t n_q_heads, int32_t head_dim, float sm_scale,
    float* split_ws, size_t split_ws_bytes, void* st);
v100_status_t v100_sm70_ml5_mqa_nope_sparse_batch_f16(
    const void* q_f16, const void* k_cache_pool_f16, const void* v_cache_pool_f16,
    const int32_t* sel_idx, void* out_f16,
    const int32_t* d_slot_ids, const int32_t* d_positions,
    int32_t B, int32_t max_seq, int32_t max_slots, int32_t max_sel,
    int32_t n_q_heads, int32_t head_dim, float sm_scale, int32_t skip_le_kv,
    float* split_ws, size_t split_ws_bytes, void* st);


/* v1.5.5 Lossless T>0 Top-64 coverage & Shared Vision (Muse-Glimmer 50L + Mistral 5 30L) */
v100_status_t v100_sm70_mg_row_softmax_sum_f32(
    const float* logits_f32, const float* row_max_f32, int32_t row_max_stride,
    float* out_sum_exp_f32, int32_t M, int32_t N, float inv_temp, void* st);
v100_status_t v100_sm70_vis_gemm_f16(
    const void* a_f16, const void* b_f16, void* c_f16,
    int32_t M, int32_t N, int32_t K, int32_t accumulate, void* st);
v100_status_t v100_sm70_vis_deq_q4a_f16(
    const uint8_t* packed, const void* scale_f16, const void* min_f16,
    void* out_f16, int32_t N, int32_t K, void* st);
v100_status_t v100_sm70_vis_deq_q8s_f16(
    const int8_t* weight_i8, const void* scale_f16,
    void* out_f16, int32_t N, int32_t K, void* st);
v100_status_t v100_sm70_vis_layernorm_f16(
    const void* x_f16, const void* w_f16, const void* b_f16,
    void* y_f16, int32_t M, int32_t D, float eps, void* st);
v100_status_t v100_sm70_vis_rmsnorm_f16(
    const void* x_f16, const void* w_f16, void* y_f16,
    int32_t M, int32_t D, float eps, void* st);
v100_status_t v100_sm70_vis_add_bias_f16(
    void* x_f16, const void* bias_f16, int32_t M, int32_t D, void* st);
v100_status_t v100_sm70_vis_add_f16(
    void* dst_f16, const void* src_f16, int64_t n, void* st);
v100_status_t v100_sm70_vis_gelu_f16(
    void* x_f16, int64_t n, int32_t tanh_approx, void* st);
v100_status_t v100_sm70_vis_swiglu_f16(
    const void* gate_f16, const void* up_f16, void* out_f16, int64_t n, void* st);
v100_status_t v100_sm70_vis_rope2d_f16(
    void* q_f16, void* k_f16, const float* cos_f32, const float* sin_f32,
    int32_t S, int32_t n_heads, int32_t hd, int32_t mode, void* st);
v100_status_t v100_sm70_vis_varlen_attn_f16(
    const void* q_f16, const void* k_f16, const void* v_f16, void* out_f16,
    const int32_t* cu_seqlens, int32_t n_segs, int32_t S, int32_t n_heads, int32_t hd,
    float scale, void* st);
v100_status_t v100_sm70_vis_gather_rows_f16(
    const void* src_f16, const int32_t* indices, void* dst_f16,
    int32_t n_rows, int32_t D, void* st);
v100_status_t v100_sm70_vis_scatter_rows_f16(
    void* dst_f16, const void* src_f16, const int32_t* dst_rows,
    int32_t n_rows, int32_t D, void* st);
v100_status_t v100_sm70_vis_patch_merge_2x2_f16(
    const void* src_f16, void* dst_f16, int32_t gh, int32_t gw, int32_t D, void* st);

v100_status_t v100_sm70_vis_gemm_f16_to_f32(
    const void* a_f16, const void* b_f16, float* c_f32,
    int32_t M, int32_t N, int32_t K, int32_t accumulate, void* st);
v100_status_t v100_sm70_vis_layernorm_f32_to_f16(
    const float* x_f32, const void* w_f16, const void* b_f16,
    void* y_f16, int32_t M, int32_t D, float eps, void* st);
v100_status_t v100_sm70_vis_rmsnorm_f32_to_f16(
    const float* x_f32, const void* w_f16, void* y_f16,
    int32_t M, int32_t D, float eps, void* st);
v100_status_t v100_sm70_vis_add_bias_f32(
    float* x_f32, const void* bias_f16, int32_t M, int32_t D, void* st);
v100_status_t v100_sm70_vis_add_f16_to_f32(
    float* dst_f32, const void* src_f16, int64_t n, void* st);
v100_status_t v100_sm70_vis_f16_to_f32(
    const void* src_f16, float* dst_f32, int64_t n, void* st);
v100_status_t v100_sm70_vis_gather_rows_f32(
    const float* src_f32, const int32_t* indices, float* dst_f32,
    int32_t n_rows, int32_t D, void* st);

/* v1.5.6 Unified Quantization Layer Tier-1 (W8A16 + Int4Affine SM60/SM70 0-Scratch) */
v100_status_t v100_sm70_q_linear_w8a16_f16(
    const void* x_f16, const int8_t* w_i8, const void* w_sc_f16, void* y_f16,
    int32_t M, int32_t N, int32_t K, void* st);
v100_status_t v100_sm70_q_linear_w8a16_f32(
    const void* x_f16, const int8_t* w_i8, const void* w_sc_f16, float* y_f32,
    int32_t M, int32_t N, int32_t K, float out_scale, float softcap, void* st);
v100_status_t v100_sm70_q_linear_int4_affine_f16(
    const void* x_f16, const uint32_t* qw_u32, const void* wmeta_h2, void* y_f16,
    void* ws_f16, size_t ws_bytes, int32_t M, int32_t N, int32_t K, int32_t group_size, void* st);
v100_status_t v100_sm70_q_linear_int4_affine_f32(
    const void* x_f16, const uint32_t* qw_u32, const void* wmeta_h2, float* y_f32,
    void* ws_f16, size_t ws_bytes, int32_t M, int32_t N, int32_t K, int32_t group_size,
    float out_scale, float softcap, void* st);

/* Caller contract for v100_sm70_q_moe_mxfp4_wmma_f16:
 *   - *d_num_groups <= max_groups.
 *   - For each active group g < *d_num_groups with le >= 0 and 0 < count <= 16:
 *       0 <= le < E (local experts), 0 <= tok[i] < M, 0 <= slot[i] < total_slots,
 *       and all active slot[i] indices across all groups must be globally unique.
 */
typedef struct lucy_q_moe_grp16_t {
    int32_t le;
    int32_t count;
    int32_t tok[16];
    int32_t slot[16];
} lucy_q_moe_grp16_t;

v100_status_t v100_sm70_q_moe_mxfp4_wmma_f16(
    const void* h_lat_f16, const uint8_t* w1_u8, const uint8_t* sc1_u8,
    const uint8_t* w2_u8, const uint8_t* sc2_u8,
    const void* groups, const int32_t* d_num_groups,
    void* mid_f16, float* y_grp_f32,
    int32_t n_inter, int32_t k_lat, float clamp_scale, int32_t max_groups, void* st);
v100_status_t v100_sm70_vis_add_f32(
    float* dst_f32, const float* src_f32, int64_t n, void* st);

/* ---- Tier-2 Unified Quant Layer: Fp8E4m3 & Nvfp4E2m1 (Report #109, 6 ABIs) ---- */
/* scale_mode: 0=PerTensorF32, 1=PerRowF32, 2=Block128x128F32, 3=Block128x128E8m0 */
v100_status_t v100_sm70_q_linear_fp8_f16(
    const void* x_f16, const uint8_t* w_fp8, const void* scale_ptr, float scale_scalar,
    int32_t scale_mode, int32_t blk_n, int32_t blk_k,
    void* y_f16, void* ws_f16, size_t ws_bytes,
    int32_t m, int32_t n, int32_t k, void* st);
v100_status_t v100_sm70_q_linear_fp8_f32(
    const void* x_f16, const uint8_t* w_fp8, const void* scale_ptr, float scale_scalar,
    int32_t scale_mode, int32_t blk_n, int32_t blk_k,
    float* y_f32, void* ws_f16, size_t ws_bytes,
    int32_t m, int32_t n, int32_t k, float out_scale, float softcap, void* st);
v100_status_t v100_sm70_q_linear_nvfp4_f16(
    const void* x_f16, const uint8_t* w_u8, const uint8_t* s8_e4m3, float scale_2,
    const uint8_t* sf_swizzled_opt, void* y_f16, void* ws_f16, size_t ws_bytes,
    int32_t m, int32_t n, int32_t k, void* st);
v100_status_t v100_sm70_q_linear_nvfp4_f32(
    const void* x_f16, const uint8_t* w_u8, const uint8_t* s8_e4m3, float scale_2,
    const uint8_t* sf_swizzled_opt, float* y_f32, void* ws_f16, size_t ws_bytes,
    int32_t m, int32_t n, int32_t k, float out_scale, float softcap, void* st);
/* Caller allocates x_sf_swizzled >= ceil(m/128)*128 * ceil((k/16)/4)*4 bytes when non-null */
v100_status_t v100_sm70_q_act_quant_nvfp4_f16(
    const void* x_f16, uint8_t* x_q_u8, uint8_t* x_sf_swizzled, float* d_global_scale,
    int32_t m, int32_t k, void* st);
v100_status_t v100_sm70_q_moe_fp8_block_f16(
    const void* x_f16, const uint8_t* w_fp8, const void* scale_ptr, int32_t scale_mode,
    const void* groups, const int32_t* d_num_groups, void* y_f16,
    int32_t n, int32_t k, int32_t blk_n, int32_t blk_k, int32_t max_groups, void* st);

/* ---- v1.6.0 Multiscale Runtime: Paged KV, Mixed Ragged & Async Swap (Reports #110+#111, 10 ABIs) ---- */
v100_status_t v100_sm70_paged_kv_write_batch_f16(
    const void* k_f16, const void* v_f16, void* k_pool_f16, void* v_pool_f16,
    const int32_t* block_tables, const int32_t* slot_ids, const int32_t* positions,
    int32_t batch_size, int32_t max_blocks_per_slot, int32_t block_size,
    int32_t n_kv_heads, int32_t head_dim, void* st);
v100_status_t v100_sm70_paged_kv_copy_block_f16(
    void* k_pool_f16, void* v_pool_f16, int32_t src_blk, int32_t dst_blk,
    int32_t block_size, int32_t n_kv_heads, int32_t head_dim, void* st);
v100_status_t v100_sm70_paged_gqa_decode_splitk_f16(
    const void* q_f16, const void* k_pool_f16, const void* v_pool_f16,
    const int32_t* block_tables, const int32_t* slot_ids, const int32_t* seq_lens,
    void* split_ws_f32, void* out_f16,
    int32_t batch_size, int32_t max_blocks_per_slot, int32_t block_size,
    int32_t n_q_heads, int32_t n_kv_heads, int32_t head_dim, int32_t n_splits,
    float sm_scale, void* st);
v100_status_t v100_sm70_ml5_paged_dsa_indexer_pack_batch_f16(
    const void* idx_k_f16, uint8_t* ik_fp4_pool, uint8_t* ik_sc_pool,
    const int32_t* block_tables, const int32_t* slot_ids, const int32_t* positions,
    int32_t batch_size, int32_t max_blocks_per_slot, int32_t block_size,
    int32_t idx_dim, void* st);
v100_status_t v100_sm70_ml5_paged_mqa_nope_sparse_batch_f16(
    const void* q_f16, const void* k_pool_f16, const void* v_pool_f16,
    const int32_t* block_tables, const int32_t* sel_idx_i32,
    const int32_t* slot_ids, const int32_t* positions,
    void* split_ws_f32, void* out_f16,
    int32_t batch_size, int32_t max_blocks_per_slot, int32_t block_size,
    int32_t topk, int32_t n_q_heads, int32_t head_dim, int32_t n_splits,
    float sm_scale, int32_t skip_le_kv, void* st);
v100_status_t v100_sm70_mixed_prefill_decode_gqa_f16(
    const void* q_f16, const void* k_pool_f16, const void* v_pool_f16,
    const int32_t* block_tables, const int32_t* token_slot_ids, const int32_t* token_positions,
    void* out_f16, int32_t total_tokens, int32_t max_blocks_per_slot, int32_t block_size,
    int32_t n_q_heads, int32_t n_kv_heads, int32_t head_dim, float sm_scale, void* st);
v100_status_t v100_sm70_ml5_gdp_conv3_silu_mixed_f16(
    const void* x_f16, const void* w_conv_f16, void* conv_st_pool_f16, void* y_f16,
    const int32_t* cu_seqlens, const int32_t* seg_slot_ids,
    int32_t n_segs, int32_t dim, void* st);
v100_status_t v100_sm70_ml5_gdp_rank3_mixed_f16(
    const void* q_f16, const void* k_f16, const void* v_f16,
    const void* b_f16, const void* d_f16, const void* a_log_f32, const void* dt_bias_f32,
    void* gdp_state_pool_f32, void* out_f16,
    const int32_t* cu_seqlens, const int32_t* seg_slot_ids,
    int32_t n_segs, int32_t n_heads, float q_scale, float eps, void* st);
v100_status_t v100_sm70_paged_kv_swap_blocks_async_f16(
    void* gpu_pool_f16, void* host_pinned_f16,
    const int32_t* gpu_blk_ids, const int32_t* host_blk_ids,
    int32_t n_blocks, size_t block_bytes, int32_t direction, void* st);
v100_status_t v100_sm70_hybrid_state_ckpt_copy_async_f16(
    void* dst_ptr, const void* src_ptr, size_t state_bytes, int32_t kind, void* st);

#ifdef __cplusplus
}
#endif
