# Profile summary

> **PROFILED (torch profiler on).** Descriptive of the profiled window only; profiler overhead included. Never compare these timings, or this point's benchmark row, with the article.

- trace `rank0.1795339964258747728.pt.trace.json.gz` (15,127,417 bytes)

GPU span 4011.296 ms, busy 3924.817 ms, **idle fraction 0.022**; summed GPU op time 3936.111 ms (271313 GPU events, 117 distinct names).

## By kernel class

| bucket | ms | share |
|---|---:|---:|
| memcpy | 15.780 | 0.004 |
| attention | 110.369 | 0.028 |
| spec_decode | 0.497 | 0.000 |
| sampling | 38.824 | 0.010 |
| gemm | 2687.198 | 0.683 |
| norm_act | 203.625 | 0.052 |
| other | 879.817 | 0.224 |

## By model-runner phase

not available: no `gpu_model_runner: *` ranges (set VLLM_CUSTOM_SCOPES_FOR_PROFILING=1).

## Engine steps (`execute_context_*` annotations)

| steps | n | CPU ms mean | p50 | p90 | GPU kernel ms mean | gen reqs mean | gen tokens mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 147 | 3.835 | 3.665 | 4.858 | 19.188 | 0.986 | 64.116 |
| decode_only | 146 | 3.710 | 3.659 | 4.808 | 18.931 | 0.993 | 64.555 |
| with_prefill | 1 | 22.075 | 22.075 | 22.075 | 56.673 | 0.000 | 0.000 |

## Top 25 GPU ops by total time

| # | name | class | count | total ms | mean µs | share |
|---:|---|---|---:|---:|---:|---:|
| 1 | `nvjet_sm120_tst_mma_96x192x64_2_48x48x64_tmaAB_alignCD4_bz_TNNN` | gemm | 6960 | 1281.767 | 184.2 | 0.326 |
| 2 | `nvjet_sm120_tst_mma_128x80x64_3_32x40x64_tmaAB_alignCD4_splitK_TNNN` | gemm | 13920 | 769.049 | 55.2 | 0.195 |
| 3 | `_w8a16_kernel` | other | 31536 | 314.986 | 10.0 | 0.080 |
| 4 | `nvjet_sm120_tst_mma_64x80x64_5_32x40x64_tmaAB_alignCD4_bz_TNNN` | gemm | 5800 | 273.365 | 47.1 | 0.070 |
| 5 | `nvjet_sm120_tst_mma_96x256x64_2_48x64x64_tmaAB_alignCD4_bz_TNNN` | gemm | 145 | 219.215 | 1511.8 | 0.056 |
| 6 | `_g4_dhq_int4_scan` | other | 1752 | 192.612 | 109.9 | 0.049 |
| 7 | `_g4_tva_fwd` | other | 6960 | 188.287 | 27.1 | 0.048 |
| 8 | `kernel_unified_attention` | attention | 7008 | 99.902 | 14.3 | 0.025 |
| 9 | `nvjet_sm120_tst_mma_64x88x64_5_16x88x64_tmaAB_alignCD4_bz_TNNN` | gemm | 1160 | 60.891 | 52.5 | 0.015 |
| 10 | `triton_red_fused_add_mul_rms_norm_2` | norm_act | 7008 | 39.631 | 5.7 | 0.010 |
| 11 | `triton_poi_fused_gelu_mul_slice_1` | norm_act | 7008 | 34.340 | 4.9 | 0.009 |
| 12 | `void at::native::bitonicSortKVInPlace<-2, -1, 16, 16, float, long, at::native::GTOp<float, true>,...` | other | 1606 | 32.891 | 20.5 | 0.008 |
| 13 | `void cublasLt::splitKreduce_kernel<32, 16, int, float, __nv_bfloat16, float, __nv_bfloat16, false...` | gemm | 13920 | 31.962 | 2.3 | 0.008 |
| 14 | `triton_red_fused_add_rms_norm_0` | norm_act | 7008 | 28.630 | 4.1 | 0.007 |
| 15 | `nvjet_sm120_tst_mma_128x128x64_3_64x32x64_tmaAB_alignCD4_bz_TNNN` | gemm | 48 | 25.172 | 524.4 | 0.006 |
| 16 | `void at::native::sbtopk::gatherTopK<float, unsigned int, 2, false>(at::cuda::detail::TensorInfo<f...` | sampling | 1606 | 24.980 | 15.6 | 0.006 |
| 17 | `triton_poi_fused_gelu_linear_hybrid_mul_slice_t_1` | norm_act | 7008 | 18.628 | 2.7 | 0.005 |
| 18 | `reduce_segments` | other | 7008 | 18.330 | 2.6 | 0.005 |
| 19 | `nvjet_sm120_tst_mma_128x144x64_2_32x72x64_tmaAB_alignCD4_bz_TNNN` | gemm | 96 | 17.117 | 178.3 | 0.004 |
| 20 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_3` | norm_act | 6862 | 16.746 | 2.4 | 0.004 |
| 21 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_4` | norm_act | 6862 | 16.608 | 2.4 | 0.004 |
| 22 | `triton_per_fused_add_linear_hybrid_mul_rms_norm_t_2` | norm_act | 5256 | 11.254 | 2.1 | 0.003 |
| 23 | `_g4_dhq_rescore` | other | 1752 | 10.699 | 6.1 | 0.003 |
| 24 | `reshape_and_cache_kernel_flash` | attention | 7008 | 10.467 | 1.5 | 0.003 |
| 25 | `triton_per_fused_add_linear_hybrid_rms_norm_t_0` | norm_act | 7008 | 10.193 | 1.5 | 0.003 |
