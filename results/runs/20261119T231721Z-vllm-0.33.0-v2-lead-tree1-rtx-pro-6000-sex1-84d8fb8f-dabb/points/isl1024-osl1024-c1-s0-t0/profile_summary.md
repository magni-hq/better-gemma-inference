# Profile summary

> **PROFILED (torch profiler on).** Descriptive of the profiled window only; profiler overhead included. Never compare these timings, or this point's benchmark row, with the article.

- trace `rank0.1795130466121897217.pt.trace.json.gz` (7,636,740 bytes)

GPU span 3015.994 ms, busy 2853.760 ms, **idle fraction 0.054**; summed GPU op time 2865.163 ms (159916 GPU events, 96 distinct names).

## By kernel class

| bucket | ms | share |
|---|---:|---:|
| memcpy | 2.814 | 0.001 |
| attention | 288.847 | 0.101 |
| spec_decode | 2.511 | 0.001 |
| sampling | 22.886 | 0.008 |
| gemm | 1991.168 | 0.695 |
| norm_act | 131.018 | 0.046 |
| other | 425.919 | 0.149 |

## By model-runner phase

not available: no `gpu_model_runner: *` ranges (set VLLM_CUSTOM_SCOPES_FOR_PROFILING=1).

## Engine steps (`execute_context_*` annotations)

| steps | n | CPU ms mean | p50 | p90 | GPU kernel ms mean | gen reqs mean | gen tokens mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 110 | 5.731 | 5.547 | 5.827 | 19.770 | 0.982 | 48.109 |
| decode_only | 109 | 5.600 | 5.547 | 5.816 | 19.424 | 0.991 | 48.550 |
| with_prefill | 1 | 20.053 | 20.053 | 20.053 | 57.550 | 0.000 | 0.000 |

## Top 25 GPU ops by total time

| # | name | class | count | total ms | mean µs | share |
|---:|---|---|---:|---:|---:|---:|
| 1 | `nvjet_sm120_tst_mma_96x128x64_3_96x16x64_tmaAB_alignCD4_bz_TNNN` | gemm | 5184 | 900.993 | 173.8 | 0.315 |
| 2 | `nvjet_sm120_tst_mma_192x72x64_2_48x72x64_tmaAB_alignCD4_splitK_TNNN` | gemm | 5184 | 435.426 | 84.0 | 0.152 |
| 3 | `_w8a16_kernel` | other | 23544 | 223.579 | 9.5 | 0.078 |
| 4 | `nvjet_sm120_tst_mma_96x128x64_3_96x16x64_tmaAB_alignCD4_splitK_TNNN` | gemm | 4320 | 203.732 | 47.2 | 0.071 |
| 5 | `_tree_attn_partial` | attention | 5184 | 162.964 | 31.4 | 0.057 |
| 6 | `nvjet_sm120_tst_mma_96x256x64_2_48x64x64_tmaAB_alignCD4_bz_TNNN` | gemm | 108 | 161.953 | 1499.6 | 0.057 |
| 7 | `nvjet_sm120_tst_mma_128x80x64_3_32x40x64_tmaAB_alignCD4_splitK_TNNN` | gemm | 5184 | 149.315 | 28.8 | 0.052 |
| 8 | `_g4_dhq_int4_scan` | other | 1308 | 142.240 | 108.7 | 0.050 |
| 9 | `_tree_attn_merge` | attention | 5184 | 75.024 | 14.5 | 0.026 |
| 10 | `nvjet_sm120_tst_mma_64x72x64_5_16x72x64_tmaAB_alignCD4_bz_TNNN` | gemm | 864 | 45.270 | 52.4 | 0.016 |
| 11 | `kernel_unified_attention` | attention | 5232 | 42.911 | 8.2 | 0.015 |
| 12 | `void cublasLt::splitKreduce_kernel<32, 16, int, float, __nv_bfloat16, float, __nv_bfloat16, false...` | gemm | 14688 | 42.839 | 2.9 | 0.015 |
| 13 | `triton_red_fused_add_mul_rms_norm_2` | norm_act | 5232 | 29.183 | 5.6 | 0.010 |
| 14 | `nvjet_sm120_tst_mma_128x128x64_3_64x32x64_tmaAB_alignCD4_bz_TNNN` | gemm | 48 | 25.135 | 523.7 | 0.009 |
| 15 | `nvjet_sm120_tst_mma_160x128x64_2_80x32x64_tmaAB_alignCD4_bz_TNNN` | gemm | 136 | 23.740 | 174.6 | 0.008 |
| 16 | `triton_red_fused_add_rms_norm_0` | norm_act | 5232 | 21.250 | 4.1 | 0.007 |
| 17 | `reduce_segments` | other | 5232 | 19.346 | 3.7 | 0.007 |
| 18 | `void at::native::sbtopk::gatherTopK<float, unsigned int, 1, false>(at::cuda::detail::TensorInfo<f...` | sampling | 1308 | 18.361 | 14.0 | 0.006 |
| 19 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_3` | norm_act | 5123 | 12.578 | 2.5 | 0.004 |
| 20 | `triton_poi_fused_gelu_mul_slice_1` | norm_act | 5232 | 12.274 | 2.3 | 0.004 |
| 21 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_4` | norm_act | 5123 | 12.168 | 2.4 | 0.004 |
| 22 | `triton_per_fused_add_linear_hybrid_mul_rms_norm_t_2` | norm_act | 3924 | 8.504 | 2.2 | 0.003 |
| 23 | `_g4_dhq_rescore` | other | 1308 | 7.982 | 6.1 | 0.003 |
| 24 | `reshape_and_cache_kernel_flash` | attention | 5232 | 7.948 | 1.5 | 0.003 |
| 25 | `triton_per_fused_add_linear_hybrid_rms_norm_t_0` | norm_act | 5232 | 7.809 | 1.5 | 0.003 |
