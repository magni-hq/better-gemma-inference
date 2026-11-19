# Profile summary

> **PROFILED (torch profiler on).** Descriptive of the profiled window only; profiler overhead included. Never compare these timings, or this point's benchmark row, with the article.

- trace `rank0.1795072824803532907.pt.trace.json.gz` (5,704,614 bytes)

GPU span 3011.873 ms, busy 2960.082 ms, **idle fraction 0.017**; summed GPU op time 2965.123 ms (140189 GPU events, 81 distinct names).

## By kernel class

| bucket | ms | share |
|---|---:|---:|
| memcpy | 1.412 | 0.001 |
| attention | 192.115 | 0.065 |
| spec_decode | 3.451 | 0.001 |
| sampling | 22.012 | 0.007 |
| gemm | 2120.398 | 0.715 |
| norm_act | 156.045 | 0.053 |
| other | 469.689 | 0.158 |

## By model-runner phase

not available: no `gpu_model_runner: *` ranges (set VLLM_CUSTOM_SCOPES_FOR_PROFILING=1).

## Engine steps (`execute_context_*` annotations)

| steps | n | CPU ms mean | p50 | p90 | GPU kernel ms mean | gen reqs mean | gen tokens mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 101 | 3.924 | 3.609 | 4.329 | 23.010 | 0.980 | 12.743 |
| decode_only | 100 | 3.595 | 3.609 | 4.327 | 17.986 | 0.990 | 12.870 |
| with_prefill | 1 | 36.819 | 36.819 | 36.819 | 525.397 | 0.000 | 0.000 |

## Top 25 GPU ops by total time

| # | name | class | count | total ms | mean µs | share |
|---:|---|---|---:|---:|---:|---:|
| 1 | `nvjet_sm120_tst_mma_64x8x128_5_16x8x128_tmaAB_alignCD4_bz_TNNN` | gemm | 4752 | 823.308 | 173.3 | 0.278 |
| 2 | `nvjet_sm120_tst_mma_128x8x64_5_32x8x64_tmaAB_alignCD4_splitK_TNNN` | gemm | 4752 | 378.978 | 79.8 | 0.128 |
| 3 | `nvjet_sm120_tst_mma_256x128x64_2_64x64x64_tmaAB_alignCD4_bz_TNNN` | gemm | 96 | 267.371 | 2785.1 | 0.090 |
| 4 | `nvjet_sm120_tst_mma_256x16x64_2_64x16x64_tmaAB_alignCD4_splitK_TNNN` | gemm | 4752 | 216.415 | 45.5 | 0.073 |
| 5 | `_w8a16_kernel` | other | 21600 | 205.543 | 9.5 | 0.069 |
| 6 | `kernel_unified_attention` | attention | 9552 | 183.159 | 19.2 | 0.062 |
| 7 | `nvjet_sm120_tst_mma_128x160x64_2_64x40x64_tmaAB_alignCD4_bz_TNNN` | gemm | 96 | 145.553 | 1516.2 | 0.049 |
| 8 | `void cutlass::Kernel2<cutlass_75_wmma_tensorop_bf16_s161616gemm_bf16_32x32_64x2_tn_align1>(cutlas...` | gemm | 99 | 136.867 | 1382.5 | 0.046 |
| 9 | `_g4_dhq_int4_scan` | other | 1200 | 134.092 | 111.7 | 0.045 |
| 10 | `nvjet_sm120_tst_mma_128x16x128_2_32x16x128_tmaAB_alignCD4_splitK_TNNN` | gemm | 4752 | 127.493 | 26.8 | 0.043 |
| 11 | `_g4_pfa_gl_fwd` | other | 48 | 68.294 | 1422.8 | 0.023 |
| 12 | `reduce_segments` | other | 9552 | 45.049 | 4.7 | 0.015 |
| 13 | `triton_red_fused_add_mul_rms_norm_2` | norm_act | 4800 | 32.779 | 6.8 | 0.011 |
| 14 | `triton_poi_fused_gelu_mul_slice_1` | norm_act | 4800 | 31.121 | 6.5 | 0.011 |
| 15 | `triton_red_fused_add_rms_norm_0` | norm_act | 4800 | 23.920 | 5.0 | 0.008 |
| 16 | `void cublasLt::splitKreduce_kernel<32, 16, int, float, __nv_bfloat16, float, __nv_bfloat16, false...` | gemm | 14256 | 23.045 | 1.6 | 0.008 |
| 17 | `void at::native::sbtopk::gatherTopK<float, unsigned int, 1, false>(at::cuda::detail::TensorInfo<f...` | sampling | 1200 | 17.320 | 14.4 | 0.006 |
| 18 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_3` | norm_act | 4700 | 13.911 | 3.0 | 0.005 |
| 19 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_4` | norm_act | 4700 | 12.588 | 2.7 | 0.004 |
| 20 | `reshape_and_cache_kernel_flash` | attention | 4800 | 8.956 | 1.9 | 0.003 |
| 21 | `triton_per_fused_add_linear_hybrid_mul_rms_norm_t_2` | norm_act | 3600 | 7.984 | 2.2 | 0.003 |
| 22 | `_g4_dhq_rescore` | other | 1200 | 7.374 | 6.1 | 0.003 |
| 23 | `triton_per_fused_add_linear_hybrid_rms_norm_t_0` | norm_act | 4800 | 7.282 | 1.5 | 0.003 |
| 24 | `triton_per_fused_rms_norm_split_with_sizes_view_5` | norm_act | 4700 | 6.703 | 1.4 | 0.002 |
| 25 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_sub_unsqueeze_view_3` | norm_act | 3600 | 6.414 | 1.8 | 0.002 |
