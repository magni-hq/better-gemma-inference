# Profile summary

> **PROFILED (torch profiler on).** Descriptive of the profiled window only; profiler overhead included. Never compare these timings, or this point's benchmark row, with the article.

- trace `rank0.1795131373961617323.pt.trace.json.gz` (7,613,465 bytes)

GPU span 3019.172 ms, busy 2981.526 ms, **idle fraction 0.013**; summed GPU op time 2992.699 ms (165778 GPU events, 85 distinct names).

## By kernel class

| bucket | ms | share |
|---|---:|---:|
| memcpy | 2.985 | 0.001 |
| attention | 268.572 | 0.090 |
| spec_decode | 2.690 | 0.001 |
| sampling | 22.872 | 0.008 |
| gemm | 2102.170 | 0.702 |
| norm_act | 138.752 | 0.046 |
| other | 454.656 | 0.152 |

## By model-runner phase

not available: no `gpu_model_runner: *` ranges (set VLLM_CUSTOM_SCOPES_FOR_PROFILING=1).

## Engine steps (`execute_context_*` annotations)

| steps | n | CPU ms mean | p50 | p90 | GPU kernel ms mean | gen reqs mean | gen tokens mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 118 | 2.535 | 2.114 | 3.492 | 19.057 | 1.000 | 49.000 |
| decode_only | 118 | 2.535 | 2.114 | 3.492 | 19.057 | 1.000 | 49.000 |
| with_prefill | 0 | – | – | – | – | – | – |

## Top 25 GPU ops by total time

| # | name | class | count | total ms | mean µs | share |
|---:|---|---|---:|---:|---:|---:|
| 1 | `nvjet_sm120_tst_mma_96x128x64_3_96x16x64_tmaAB_alignCD4_bz_TNNN` | gemm | 5664 | 969.975 | 171.3 | 0.324 |
| 2 | `nvjet_sm120_tst_mma_192x72x64_2_48x72x64_tmaAB_alignCD4_splitK_TNNN` | gemm | 5664 | 474.655 | 83.8 | 0.159 |
| 3 | `_w8a16_kernel` | other | 25488 | 241.074 | 9.5 | 0.081 |
| 4 | `nvjet_sm120_tst_mma_96x128x64_3_96x16x64_tmaAB_alignCD4_splitK_TNNN` | gemm | 4720 | 220.314 | 46.7 | 0.074 |
| 5 | `_tree_attn_partial` | attention | 5664 | 213.932 | 37.8 | 0.071 |
| 6 | `nvjet_sm120_tst_mma_96x256x64_2_48x64x64_tmaAB_alignCD4_bz_TNNN` | gemm | 118 | 177.754 | 1506.4 | 0.059 |
| 7 | `nvjet_sm120_tst_mma_128x80x64_3_32x40x64_tmaAB_alignCD4_splitK_TNNN` | gemm | 5664 | 163.368 | 28.8 | 0.055 |
| 8 | `_g4_dhq_int4_scan` | other | 1416 | 155.206 | 109.6 | 0.052 |
| 9 | `nvjet_sm120_tst_mma_64x72x64_5_16x72x64_tmaAB_alignCD4_bz_TNNN` | gemm | 944 | 49.167 | 52.1 | 0.016 |
| 10 | `void cublasLt::splitKreduce_kernel<32, 16, int, float, __nv_bfloat16, float, __nv_bfloat16, false...` | gemm | 16048 | 46.937 | 2.9 | 0.016 |
| 11 | `kernel_unified_attention` | attention | 5664 | 46.222 | 8.2 | 0.015 |
| 12 | `triton_red_fused_add_mul_rms_norm_2` | norm_act | 5664 | 31.020 | 5.5 | 0.010 |
| 13 | `triton_red_fused_add_rms_norm_0` | norm_act | 5664 | 22.800 | 4.0 | 0.008 |
| 14 | `reduce_segments` | other | 5664 | 20.562 | 3.6 | 0.007 |
| 15 | `void at::native::sbtopk::gatherTopK<float, unsigned int, 1, false>(at::cuda::detail::TensorInfo<f...` | sampling | 1416 | 19.809 | 14.0 | 0.007 |
| 16 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_3` | norm_act | 5546 | 13.364 | 2.4 | 0.004 |
| 17 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_4` | norm_act | 5546 | 13.067 | 2.4 | 0.004 |
| 18 | `triton_poi_fused_gelu_mul_slice_1` | norm_act | 5664 | 11.779 | 2.1 | 0.004 |
| 19 | `triton_per_fused_add_linear_hybrid_mul_rms_norm_t_2` | norm_act | 4248 | 9.232 | 2.2 | 0.003 |
| 20 | `_g4_dhq_rescore` | other | 1416 | 8.645 | 6.1 | 0.003 |
| 21 | `reshape_and_cache_kernel_flash` | attention | 5664 | 8.419 | 1.5 | 0.003 |
| 22 | `triton_per_fused_add_linear_hybrid_rms_norm_t_0` | norm_act | 5664 | 8.370 | 1.5 | 0.003 |
| 23 | `_g4_dhq_stats` | other | 1416 | 8.042 | 5.7 | 0.003 |
| 24 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_sub_unsqueeze_view_3` | norm_act | 4248 | 7.636 | 1.8 | 0.003 |
| 25 | `triton_poi_fused_gelu_linear_hybrid_mul_slice_t_1` | norm_act | 5664 | 7.172 | 1.3 | 0.002 |
