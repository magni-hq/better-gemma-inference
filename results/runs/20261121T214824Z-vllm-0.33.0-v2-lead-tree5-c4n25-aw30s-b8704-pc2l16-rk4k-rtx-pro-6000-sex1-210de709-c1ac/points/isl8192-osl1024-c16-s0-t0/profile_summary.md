# Profile summary

> **PROFILED (torch profiler on).** Descriptive of the profiled window only; profiler overhead included. Never compare these timings, or this point's benchmark row, with the article.

- trace `rank0.1795298012426859916.pt.trace.json.gz` (3,718,097 bytes)

GPU span 4021.983 ms, busy 3996.152 ms, **idle fraction 0.006**; summed GPU op time 4005.850 ms (80913 GPU events, 83 distinct names).

## By kernel class

| bucket | ms | share |
|---|---:|---:|
| memcpy | 1.314 | 0.000 |
| attention | 991.521 | 0.247 |
| spec_decode | 2.223 | 0.001 |
| sampling | 16.447 | 0.004 |
| gemm | 2406.661 | 0.601 |
| norm_act | 200.792 | 0.050 |
| other | 386.890 | 0.097 |

## By model-runner phase

not available: no `gpu_model_runner: *` ranges (set VLLM_CUSTOM_SCOPES_FOR_PROFILING=1).

## Engine steps (`execute_context_*` annotations)

| steps | n | CPU ms mean | p50 | p90 | GPU kernel ms mean | gen reqs mean | gen tokens mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 67 | 3.342 | 1.996 | 3.040 | 48.907 | 15.955 | 175.507 |
| decode_only | 64 | 2.168 | 1.995 | 2.974 | 28.816 | 16.000 | 176.000 |
| with_prefill | 3 | 28.372 | 28.810 | 29.835 | 477.513 | 15.000 | 165.000 |

## Top 25 GPU ops by total time

| # | name | class | count | total ms | mean µs | share |
|---:|---|---|---:|---:|---:|---:|
| 1 | `kernel_unified_attention` | attention | 5896 | 980.279 | 166.3 | 0.245 |
| 2 | `nvjet_sm120_tst_mma_256x128x64_2_64x64x64_tmaAB_alignCD4_bz_TNNN` | gemm | 315 | 796.084 | 2527.3 | 0.199 |
| 3 | `nvjet_sm120_tst_mma_192x176x64_2_48x88x64_tmaAB_alignCD4_bz_TNNN` | gemm | 3072 | 549.688 | 178.9 | 0.137 |
| 4 | `nvjet_sm120_tst_mma_128x112x64_3_32x56x64_tmaAB_alignCD4_splitK_TNNN` | gemm | 6144 | 393.365 | 64.0 | 0.098 |
| 5 | `nvjet_sm120_tst_mma_128x176x64_2_32x88x64_tmaAB_alignCD4_bz_TNNN` | gemm | 104 | 219.262 | 2108.3 | 0.055 |
| 6 | `nvjet_sm120_tst_mma_128x96x64_3_32x48x64_tmaAB_alignCD4_bz_TNNN` | gemm | 2560 | 137.201 | 53.6 | 0.034 |
| 7 | `nvjet_sm120_tst_mma_128x160x64_2_64x40x64_tmaAB_alignCD4_bz_TNNN` | gemm | 96 | 130.163 | 1355.9 | 0.033 |
| 8 | `_g4_pfa_v4_fwd` | other | 144 | 128.353 | 891.3 | 0.032 |
| 9 | `_w8a16_kernel` | other | 10908 | 114.343 | 10.5 | 0.029 |
| 10 | `_g4_dhq_int4_scan` | other | 670 | 78.649 | 117.4 | 0.020 |
| 11 | `triton_poi_fused_gelu_mul_slice_1` | norm_act | 3216 | 71.869 | 22.3 | 0.018 |
| 12 | `nvjet_sm120_tst_mma_128x128x64_3_64x64x64_tmaAB_alignCD4_bz_TNNN` | gemm | 40 | 53.473 | 1336.8 | 0.013 |
| 13 | `nvjet_sm120_tst_mma_96x256x64_2_48x64x64_tmaAB_alignCD4_bz_TNNN` | gemm | 88 | 52.831 | 600.4 | 0.013 |
| 14 | `triton_red_fused_add_mul_rms_norm_2` | norm_act | 3216 | 37.638 | 11.7 | 0.009 |
| 15 | `reduce_segments` | other | 1206 | 35.743 | 29.6 | 0.009 |
| 16 | `nvjet_sm120_tst_mma_128x96x64_3_64x24x64_tmaAB_alignCD4_bz_TNNN` | gemm | 576 | 30.735 | 53.4 | 0.008 |
| 17 | `triton_red_fused_add_rms_norm_0` | norm_act | 3216 | 26.861 | 8.4 | 0.007 |
| 18 | `void cublasLt::splitKreduce_kernel<32, 16, int, float, __nv_bfloat16, float, __nv_bfloat16, false...` | gemm | 6720 | 25.668 | 3.8 | 0.006 |
| 19 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_3` | norm_act | 3149 | 19.965 | 6.3 | 0.005 |
| 20 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_4` | norm_act | 3149 | 13.161 | 4.2 | 0.003 |
| 21 | `void at::native::sbtopk::gatherTopK<float, unsigned int, 2, false>(at::cuda::detail::TensorInfo<f...` | sampling | 670 | 11.391 | 17.0 | 0.003 |
| 22 | `reshape_and_cache_kernel_flash` | attention | 3216 | 11.243 | 3.5 | 0.003 |
| 23 | `nvjet_sm120_tst_mma_128x96x64_3_64x24x64_tmaAB_alignCD4_splitK_TNNN` | gemm | 576 | 8.249 | 14.3 | 0.002 |
| 24 | `triton_per_fused_rms_norm_split_with_sizes_view_5` | norm_act | 3149 | 7.830 | 2.5 | 0.002 |
| 25 | `nvjet_sm120_tst_mma_192x112x64_2_48x56x64_tmaAB_alignCD4_bz_TNNN` | gemm | 256 | 7.326 | 28.6 | 0.002 |
