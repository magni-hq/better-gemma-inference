# Profile summary

> **PROFILED (torch profiler on).** Descriptive of the profiled window only; profiler overhead included. Never compare these timings, or this point's benchmark row, with the article.

- trace `rank0.1795057705556483029.pt.trace.json.gz` (4,494,091 bytes)

GPU span 3011.113 ms, busy 2994.323 ms, **idle fraction 0.006**; summed GPU op time 3006.992 ms (86074 GPU events, 89 distinct names).

## By kernel class

| bucket | ms | share |
|---|---:|---:|
| memcpy | 1.319 | 0.000 |
| attention | 721.447 | 0.240 |
| spec_decode | 2.465 | 0.001 |
| sampling | 18.233 | 0.006 |
| gemm | 1896.429 | 0.631 |
| norm_act | 121.445 | 0.040 |
| other | 245.654 | 0.082 |

## By model-runner phase

not available: no `gpu_model_runner: *` ranges (set VLLM_CUSTOM_SCOPES_FOR_PROFILING=1).

## Engine steps (`execute_context_*` annotations)

| steps | n | CPU ms mean | p50 | p90 | GPU kernel ms mean | gen reqs mean | gen tokens mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 78 | 4.767 | 2.368 | 21.789 | 31.025 | 15.769 | 141.923 |
| decode_only | 69 | 2.339 | 2.215 | 3.156 | 25.163 | 15.870 | 142.826 |
| with_prefill | 9 | 23.381 | 23.405 | 24.364 | 75.971 | 15.000 | 135.000 |

## Top 25 GPU ops by total time

| # | name | class | count | total ms | mean µs | share |
|---:|---|---|---:|---:|---:|---:|
| 1 | `kernel_unified_attention` | attention | 6240 | 714.524 | 114.5 | 0.238 |
| 2 | `nvjet_sm120_tst_mma_192x144x64_2_48x72x64_tmaAB_alignCD4_bz_TNNN` | gemm | 3312 | 593.496 | 179.2 | 0.197 |
| 3 | `nvjet_sm120_tst_mma_192x144x64_2_48x72x64_tmaAB_alignCD4_splitK_TNNN` | gemm | 3864 | 334.566 | 86.6 | 0.111 |
| 4 | `nvjet_sm120_tst_mma_256x128x64_2_64x64x64_tmaAB_alignCD4_bz_TNNN` | gemm | 432 | 282.197 | 653.2 | 0.094 |
| 5 | `nvjet_sm120_tst_mma_128x96x64_3_64x24x64_tmaAB_alignCD4_bz_TNNN` | gemm | 2460 | 129.798 | 52.8 | 0.043 |
| 6 | `nvjet_sm120_tst_mma_128x80x64_3_32x40x64_tmaAB_alignCD4_bz_TNNN` | gemm | 78 | 112.926 | 1447.8 | 0.038 |
| 7 | `_w8a16_kernel` | other | 9990 | 104.593 | 10.5 | 0.035 |
| 8 | `nvjet_sm120_tst_mma_128x192x64_2_64x48x64_tmaAB_alignCD4_bz_TNNN` | gemm | 384 | 84.367 | 219.7 | 0.028 |
| 9 | `_g4_dhq_int4_scan` | other | 624 | 73.514 | 117.8 | 0.024 |
| 10 | `nvjet_sm120_tst_mma_128x80x64_3_32x40x64_tmaAB_alignCD4_splitK_TNNN` | gemm | 2760 | 69.781 | 25.3 | 0.023 |
| 11 | `nvjet_sm120_tst_mma_128x176x64_2_32x88x64_tmaAB_alignCD4_bz_TNNN` | gemm | 288 | 59.762 | 207.5 | 0.020 |
| 12 | `nvjet_sm120_tst_mma_144x192x64_2_144x24x64_tmaAB_alignCD4_bz_TNNN` | gemm | 240 | 45.563 | 189.8 | 0.015 |
| 13 | `nvjet_sm120_tst_mma_128x208x64_2_32x104x64_tmaAB_alignCD4_bz_TNNN` | gemm | 192 | 45.136 | 235.1 | 0.015 |
| 14 | `nvjet_sm120_tst_mma_128x96x64_3_32x48x64_tmaAB_alignCD4_bz_TNNN` | gemm | 552 | 32.360 | 58.6 | 0.011 |
| 15 | `void cublasLt::splitKreduce_kernel<32, 16, int, float, __nv_bfloat16, float, __nv_bfloat16, false...` | gemm | 7245 | 32.257 | 4.5 | 0.011 |
| 16 | `_g4_pfa_gl_fwd` | other | 432 | 32.065 | 74.2 | 0.011 |
| 17 | `triton_poi_fused_gelu_mul_slice_1` | norm_act | 3744 | 29.087 | 7.8 | 0.010 |
| 18 | `triton_red_fused_add_mul_rms_norm_2` | norm_act | 3744 | 23.965 | 6.4 | 0.008 |
| 19 | `triton_red_fused_add_rms_norm_0` | norm_act | 3744 | 19.644 | 5.2 | 0.006 |
| 20 | `nvjet_sm120_tst_mma_64x136x64_3_16x136x64_tmaAB_alignCD4_bz_TNNN` | gemm | 369 | 18.770 | 50.9 | 0.006 |
| 21 | `nvjet_sm120_tst_mma_256x96x64_2_64x48x64_tmaAB_alignCD4_bz_TNNN` | gemm | 80 | 14.476 | 181.0 | 0.005 |
| 22 | `reduce_segments` | other | 1248 | 13.299 | 10.7 | 0.004 |
| 23 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_3` | norm_act | 3666 | 12.467 | 3.4 | 0.004 |
| 24 | `nvjet_sm120_tst_mma_256x112x64_2_64x56x64_tmaAB_alignCD4_bz_TNNN` | gemm | 56 | 11.169 | 199.5 | 0.004 |
| 25 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_4` | norm_act | 3666 | 10.777 | 2.9 | 0.004 |
