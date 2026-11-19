# Profile summary

> **PROFILED (torch profiler on).** Descriptive of the profiled window only; profiler overhead included. Never compare these timings, or this point's benchmark row, with the article.

- trace `rank0.1795057281882543215.pt.trace.json.gz` (2,915,369 bytes)

GPU span 3077.730 ms, busy 3024.239 ms, **idle fraction 0.017**; summed GPU op time 3026.304 ms (25961 GPU events, 96 distinct names).

## By kernel class

| bucket | ms | share |
|---|---:|---:|
| memcpy | 1.057 | 0.000 |
| attention | 603.566 | 0.199 |
| spec_decode | 0.571 | 0.000 |
| sampling | 6.023 | 0.002 |
| gemm | 2127.988 | 0.703 |
| norm_act | 154.381 | 0.051 |
| other | 132.719 | 0.044 |

## By model-runner phase

not available: no `gpu_model_runner: *` ranges (set VLLM_CUSTOM_SCOPES_FOR_PROFILING=1).

## Engine steps (`execute_context_*` annotations)

| steps | n | CPU ms mean | p50 | p90 | GPU kernel ms mean | gen reqs mean | gen tokens mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 28 | 22.948 | 27.658 | 32.020 | 98.384 | 62.000 | 310.000 |
| decode_only | 8 | 6.671 | 3.837 | 14.600 | 38.565 | 63.000 | 315.000 |
| with_prefill | 20 | 29.459 | 29.634 | 32.055 | 122.312 | 61.600 | 308.000 |

## Top 25 GPU ops by total time

| # | name | class | count | total ms | mean µs | share |
|---:|---|---|---:|---:|---:|---:|
| 1 | `nvjet_sm120_tst_mma_256x128x64_2_64x64x64_tmaAB_alignCD4_bz_TNNN` | gemm | 892 | 929.113 | 1041.6 | 0.307 |
| 2 | `kernel_unified_attention` | attention | 1792 | 596.780 | 333.0 | 0.197 |
| 3 | `nvjet_sm120_tst_mma_128x128x64_3_64x32x64_tmaAB_alignCD4_bz_TNNN` | gemm | 416 | 282.558 | 679.2 | 0.093 |
| 4 | `nvjet_sm120_tst_mma_128x208x64_2_32x104x64_tmaAB_alignCD4_bz_TNNN` | gemm | 864 | 204.405 | 236.6 | 0.068 |
| 5 | `nvjet_sm120_tst_mma_256x112x64_2_64x56x64_tmaAB_alignCD4_bz_TNNN` | gemm | 624 | 129.764 | 208.0 | 0.043 |
| 6 | `_g4_pfa_gl_fwd` | other | 960 | 90.073 | 93.8 | 0.030 |
| 7 | `nvjet_sm120_tst_mma_160x128x64_2_80x32x64_tmaAB_alignCD4_bz_TNNN` | gemm | 288 | 86.966 | 302.0 | 0.029 |
| 8 | `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x5_tn_align8>(cutla...` | gemm | 96 | 84.445 | 879.6 | 0.028 |
| 9 | `triton_poi_fused_gelu_mul_slice_1` | norm_act | 1344 | 80.096 | 59.6 | 0.026 |
| 10 | `nvjet_sm120_tst_mma_96x256x64_2_48x64x64_tmaAB_alignCD4_bz_TNNN` | gemm | 160 | 71.645 | 447.8 | 0.024 |
| 11 | `nvjet_sm120_tst_mma_128x224x64_2_64x56x64_tmaAB_alignCD4_bz_TNNN` | gemm | 192 | 61.725 | 321.5 | 0.020 |
| 12 | `nvjet_sm120_tst_mma_128x112x64_3_32x56x64_tmaAB_alignCD4_splitK_TNNN` | gemm | 816 | 56.044 | 68.7 | 0.018 |
| 13 | `nvjet_sm120_tst_mma_256x96x64_2_64x48x64_tmaAB_alignCD4_bz_TNNN` | gemm | 296 | 55.998 | 189.2 | 0.018 |
| 14 | `nvjet_sm120_tst_mma_128x160x64_2_64x40x64_tmaAB_alignCD4_bz_TNNN` | gemm | 184 | 47.761 | 259.6 | 0.016 |
| 15 | `nvjet_sm120_tst_mma_128x176x64_2_32x88x64_tmaAB_alignCD4_bz_TNNN` | gemm | 168 | 40.163 | 239.1 | 0.013 |
| 16 | `nvjet_sm120_tst_mma_192x96x64_2_48x48x64_tmaAB_alignCD4_bz_TNNN` | gemm | 328 | 23.039 | 70.2 | 0.008 |
| 17 | `triton_red_fused_add_mul_rms_norm_2` | norm_act | 1344 | 22.397 | 16.7 | 0.007 |
| 18 | `_g4_dhq_int4_scan` | other | 112 | 20.979 | 187.3 | 0.007 |
| 19 | `triton_red_fused_add_rms_norm_0` | norm_act | 1344 | 20.063 | 14.9 | 0.007 |
| 20 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_3` | norm_act | 1316 | 14.784 | 11.2 | 0.005 |
| 21 | `nvjet_sm120_tst_mma_128x32x32_9_64x16x32_tmaAB_alignCD4_bz_TNNN` | gemm | 416 | 11.684 | 28.1 | 0.004 |
| 22 | `nvjet_sm120_tst_mma_192x144x64_2_48x72x64_tmaAB_alignCD4_bz_TNNN` | gemm | 96 | 11.437 | 119.1 | 0.004 |
| 23 | `nvjet_sm120_tst_mma_64x64x64_6_16x64x64_tmaAB_alignCD4_splitK_TNNN` | gemm | 936 | 10.928 | 11.7 | 0.004 |
| 24 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_4` | norm_act | 1316 | 8.127 | 6.2 | 0.003 |
| 25 | `nvjet_sm120_tst_mma_144x192x64_2_144x24x64_tmaAB_alignCD4_bz_TNNN` | gemm | 40 | 7.622 | 190.6 | 0.003 |
