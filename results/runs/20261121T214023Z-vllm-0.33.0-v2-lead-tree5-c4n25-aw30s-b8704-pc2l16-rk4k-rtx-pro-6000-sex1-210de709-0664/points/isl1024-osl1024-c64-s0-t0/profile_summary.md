# Profile summary

> **PROFILED (torch profiler on).** Descriptive of the profiled window only; profiler overhead included. Never compare these timings, or this point's benchmark row, with the article.

- trace `rank0.1795297521197294371.pt.trace.json.gz` (3,815,820 bytes)

GPU span 4047.358 ms, busy 3783.389 ms, **idle fraction 0.065**; summed GPU op time 3785.631 ms (33468 GPU events, 94 distinct names).

## By kernel class

| bucket | ms | share |
|---|---:|---:|
| memcpy | 1.368 | 0.000 |
| attention | 794.277 | 0.210 |
| spec_decode | 0.781 | 0.000 |
| sampling | 10.270 | 0.003 |
| gemm | 2620.400 | 0.692 |
| norm_act | 184.853 | 0.049 |
| other | 173.683 | 0.046 |

## By model-runner phase

not available: no `gpu_model_runner: *` ranges (set VLLM_CUSTOM_SCOPES_FOR_PROFILING=1).

## Engine steps (`execute_context_*` annotations)

| steps | n | CPU ms mean | p50 | p90 | GPU kernel ms mean | gen reqs mean | gen tokens mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 36 | 21.155 | 24.751 | 26.829 | 95.264 | 63.000 | 313.889 |
| decode_only | 8 | 7.088 | 9.606 | 11.466 | 39.120 | 64.000 | 318.625 |
| with_prefill | 28 | 25.174 | 25.216 | 26.829 | 111.305 | 62.714 | 312.536 |

## Top 25 GPU ops by total time

| # | name | class | count | total ms | mean µs | share |
|---:|---|---|---:|---:|---:|---:|
| 1 | `nvjet_sm120_tst_mma_256x128x64_2_64x64x64_tmaAB_alignCD4_bz_TNNN` | gemm | 1332 | 1229.441 | 923.0 | 0.325 |
| 2 | `kernel_unified_attention` | attention | 2304 | 786.127 | 341.2 | 0.208 |
| 3 | `nvjet_sm120_tst_mma_128x208x64_2_32x104x64_tmaAB_alignCD4_bz_TNNN` | gemm | 1824 | 432.053 | 236.9 | 0.114 |
| 4 | `nvjet_sm120_tst_mma_128x128x64_3_64x32x64_tmaAB_alignCD4_bz_TNNN` | gemm | 320 | 199.819 | 624.4 | 0.053 |
| 5 | `nvjet_sm120_tst_mma_256x112x64_2_64x56x64_tmaAB_alignCD4_bz_TNNN` | gemm | 944 | 193.548 | 205.0 | 0.051 |
| 6 | `nvjet_sm120_tst_mma_160x128x64_2_80x32x64_tmaAB_alignCD4_bz_TNNN` | gemm | 440 | 133.850 | 304.2 | 0.035 |
| 7 | `_g4_pfa_v4_fwd` | other | 1344 | 117.465 | 87.4 | 0.031 |
| 8 | `nvjet_sm120_tst_mma_96x256x64_2_48x64x64_tmaAB_alignCD4_bz_TNNN` | gemm | 176 | 104.620 | 594.4 | 0.028 |
| 9 | `triton_poi_fused_gelu_mul_slice_1` | norm_act | 1728 | 95.581 | 55.3 | 0.025 |
| 10 | `nvjet_sm120_tst_mma_128x176x64_2_32x88x64_tmaAB_alignCD4_bz_TNNN` | gemm | 344 | 73.041 | 212.3 | 0.019 |
| 11 | `nvjet_sm120_tst_mma_128x112x64_3_32x56x64_tmaAB_alignCD4_splitK_TNNN` | gemm | 816 | 56.372 | 69.1 | 0.015 |
| 12 | `nvjet_sm120_tst_mma_128x224x64_2_64x56x64_tmaAB_alignCD4_bz_TNNN` | gemm | 144 | 42.486 | 295.0 | 0.011 |
| 13 | `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x5_tn_align8>(cutla...` | gemm | 48 | 42.191 | 879.0 | 0.011 |
| 14 | `_g4_dhq_int4_scan` | other | 144 | 26.949 | 187.1 | 0.007 |
| 15 | `triton_red_fused_add_mul_rms_norm_2` | norm_act | 1728 | 26.452 | 15.3 | 0.007 |
| 16 | `triton_red_fused_add_rms_norm_0` | norm_act | 1728 | 24.694 | 14.3 | 0.006 |
| 17 | `nvjet_sm120_tst_mma_192x96x64_2_48x48x64_tmaAB_alignCD4_bz_TNNN` | gemm | 328 | 23.202 | 70.7 | 0.006 |
| 18 | `nvjet_sm120_tst_mma_144x192x64_2_144x24x64_tmaAB_alignCD4_bz_TNNN` | gemm | 88 | 18.258 | 207.5 | 0.005 |
| 19 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_3` | norm_act | 1692 | 16.925 | 10.0 | 0.004 |
| 20 | `nvjet_sm120_tst_mma_256x96x64_2_64x48x64_tmaAB_alignCD4_bz_TNNN` | gemm | 88 | 16.885 | 191.9 | 0.004 |
| 21 | `nvjet_sm120_tst_mma_128x32x32_9_64x16x32_tmaAB_alignCD4_bz_TNNN` | gemm | 544 | 15.346 | 28.2 | 0.004 |
| 22 | `nvjet_sm120_tst_mma_64x64x64_6_16x64x64_tmaAB_alignCD4_splitK_TNNN` | gemm | 1224 | 14.272 | 11.7 | 0.004 |
| 23 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_4` | norm_act | 1692 | 9.969 | 5.9 | 0.003 |
| 24 | `reshape_and_cache_kernel_flash` | attention | 1728 | 8.150 | 4.7 | 0.002 |
| 25 | `void at::native::vectorized_elementwise_kernel<4, at::native::AUnaryFunctor<c10::BFloat16, c10::B...` | other | 36 | 8.135 | 226.0 | 0.002 |
