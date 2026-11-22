# Profile summary

> **PROFILED (torch profiler on).** Descriptive of the profiled window only; profiler overhead included. Never compare these timings, or this point's benchmark row, with the article.

- trace `rank0.1795380317648120759.pt.trace.json.gz` (21,312,741 bytes)

GPU span 2120.061 ms, busy 1940.756 ms, **idle fraction 0.085**; summed GPU op time 1941.909 ms (13968 GPU events, 97 distinct names).

## By kernel class

| bucket | ms | share |
|---|---:|---:|
| memcpy | 0.636 | 0.000 |
| attention | 259.243 | 0.134 |
| spec_decode | 0.331 | 0.000 |
| sampling | 4.297 | 0.002 |
| gemm | 1425.728 | 0.734 |
| norm_act | 109.244 | 0.056 |
| other | 142.430 | 0.073 |

## By model-runner phase

not available: no `gpu_model_runner: *` ranges (set VLLM_CUSTOM_SCOPES_FOR_PROFILING=1).

## Engine steps (`execute_context_*` annotations)

| steps | n | CPU ms mean | p50 | p90 | GPU kernel ms mean | gen reqs mean | gen tokens mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 15 | 37.562 | 46.620 | 51.887 | 119.684 | 61.200 | 306.000 |
| decode_only | 4 | 7.267 | 3.831 | 18.462 | 38.270 | 62.500 | 312.500 |
| with_prefill | 11 | 48.579 | 48.299 | 51.887 | 149.290 | 60.727 | 303.636 |

## Top 25 GPU ops by total time

| # | name | class | count | total ms | mean µs | share |
|---:|---|---|---:|---:|---:|---:|
| 1 | `nvjet_sm120_tst_mma_256x128x64_2_64x64x64_tmaAB_alignCD4_bz_TNNN` | gemm | 447 | 598.847 | 1339.7 | 0.308 |
| 2 | `kernel_unified_attention` | attention | 768 | 254.546 | 331.4 | 0.131 |
| 3 | `nvjet_sm120_tst_mma_128x128x64_3_64x32x64_tmaAB_alignCD4_bz_TNNN` | gemm | 312 | 216.797 | 694.9 | 0.112 |
| 4 | `nvjet_sm120_tst_mma_160x128x64_2_80x32x64_tmaAB_alignCD4_bz_TNNN` | gemm | 264 | 105.066 | 398.0 | 0.054 |
| 5 | `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x5_tn_align8>(cutla...` | gemm | 96 | 83.508 | 869.9 | 0.043 |
| 6 | `nvjet_sm120_tst_mma_96x256x64_2_48x64x64_tmaAB_alignCD4_bz_TNNN` | gemm | 152 | 79.755 | 524.7 | 0.041 |
| 7 | `nvjet_sm120_tst_mma_128x160x64_2_64x40x64_tmaAB_alignCD4_bz_TNNN` | gemm | 144 | 69.162 | 480.3 | 0.036 |
| 8 | `_g4_tva_fwd` | other | 192 | 62.656 | 326.3 | 0.032 |
| 9 | `nvjet_sm120_tst_mma_128x176x64_2_32x88x64_tmaAB_alignCD4_bz_TNNN` | gemm | 264 | 59.307 | 224.6 | 0.030 |
| 10 | `triton_poi_fused_gelu_mul_slice_1` | norm_act | 720 | 58.565 | 81.3 | 0.030 |
| 11 | `_g4_pfa_v4_fwd` | other | 528 | 56.508 | 107.0 | 0.029 |
| 12 | `nvjet_sm120_tst_mma_256x112x64_2_64x56x64_tmaAB_alignCD4_bz_TNNN` | gemm | 232 | 48.930 | 210.9 | 0.025 |
| 13 | `nvjet_sm120_tst_mma_128x224x64_2_64x56x64_tmaAB_alignCD4_bz_TNNN` | gemm | 192 | 48.801 | 254.2 | 0.025 |
| 14 | `nvjet_sm120_tst_mma_128x208x64_2_32x104x64_tmaAB_alignCD4_bz_TNNN` | gemm | 192 | 45.464 | 236.8 | 0.023 |
| 15 | `nvjet_sm120_tst_mma_128x112x64_3_32x56x64_tmaAB_alignCD4_splitK_TNNN` | gemm | 408 | 28.068 | 68.8 | 0.015 |
| 16 | `triton_red_fused_add_mul_rms_norm_2` | norm_act | 720 | 16.480 | 22.9 | 0.009 |
| 17 | `triton_red_fused_add_rms_norm_0` | norm_act | 720 | 12.427 | 17.3 | 0.006 |
| 18 | `nvjet_sm120_tst_mma_192x96x64_2_48x48x64_tmaAB_alignCD4_bz_TNNN` | gemm | 164 | 11.658 | 71.1 | 0.006 |
| 19 | `nvjet_sm120_tst_mma_256x96x64_2_64x48x64_tmaAB_alignCD4_bz_TNNN` | gemm | 56 | 11.622 | 207.5 | 0.006 |
| 20 | `_g4_dhq_int4_scan` | other | 60 | 11.225 | 187.1 | 0.006 |
| 21 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_3` | norm_act | 705 | 10.674 | 15.1 | 0.005 |
| 22 | `nvjet_sm120_tst_mma_128x32x32_9_64x16x32_tmaAB_alignCD4_bz_TNNN` | gemm | 224 | 6.286 | 28.1 | 0.003 |
| 23 | `nvjet_sm120_tst_mma_64x64x64_6_16x64x64_tmaAB_alignCD4_splitK_TNNN` | gemm | 504 | 5.863 | 11.6 | 0.003 |
| 24 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_4` | norm_act | 705 | 5.436 | 7.7 | 0.003 |
| 25 | `reshape_and_cache_kernel_flash` | attention | 720 | 4.697 | 6.5 | 0.002 |
