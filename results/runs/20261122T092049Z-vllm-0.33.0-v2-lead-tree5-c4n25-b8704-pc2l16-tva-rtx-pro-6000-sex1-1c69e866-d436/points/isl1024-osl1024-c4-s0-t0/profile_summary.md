# Profile summary

> **PROFILED (torch profiler on).** Descriptive of the profiled window only; profiler overhead included. Never compare these timings, or this point's benchmark row, with the article.

- trace `rank0.1795339562142022679.pt.trace.json.gz` (10,274,601 bytes)

GPU span 3024.440 ms, busy 2991.832 ms, **idle fraction 0.011**; summed GPU op time 3007.148 ms (177102 GPU events, 118 distinct names).

## By kernel class

| bucket | ms | share |
|---|---:|---:|
| memcpy | 7.200 | 0.002 |
| attention | 201.607 | 0.067 |
| spec_decode | 0.227 | 0.000 |
| sampling | 27.133 | 0.009 |
| gemm | 1977.325 | 0.657 |
| norm_act | 126.626 | 0.042 |
| other | 667.031 | 0.222 |

## By model-runner phase

not available: no `gpu_model_runner: *` ranges (set VLLM_CUSTOM_SCOPES_FOR_PROFILING=1).

## Engine steps (`execute_context_*` annotations)

| steps | n | CPU ms mean | p50 | p90 | GPU kernel ms mean | gen reqs mean | gen tokens mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 95 | 3.445 | 2.461 | 4.420 | 22.393 | 3.937 | 102.358 |
| decode_only | 92 | 2.810 | 2.457 | 4.117 | 20.832 | 3.967 | 103.152 |
| with_prefill | 3 | 22.916 | 22.923 | 22.951 | 70.275 | 3.000 | 78.000 |

## Top 25 GPU ops by total time

| # | name | class | count | total ms | mean µs | share |
|---:|---|---|---:|---:|---:|---:|
| 1 | `nvjet_sm120_tst_mma_112x192x64_2_112x24x64_tmaAB_alignCD4_bz_TNNN` | gemm | 4272 | 839.402 | 196.5 | 0.279 |
| 2 | `nvjet_sm120_tst_mma_128x112x64_3_32x56x64_tmaAB_alignCD4_splitK_TNNN` | gemm | 8544 | 494.183 | 57.8 | 0.164 |
| 3 | `_w8a16_kernel` | other | 20520 | 215.349 | 10.5 | 0.072 |
| 4 | `kernel_unified_attention` | attention | 4560 | 194.447 | 42.6 | 0.065 |
| 5 | `nvjet_sm120_tst_mma_192x128x64_2_96x32x64_tmaAB_alignCD4_splitK_TNNN` | gemm | 3560 | 178.239 | 50.1 | 0.059 |
| 6 | `_g4_tva_fwd` | other | 4560 | 174.194 | 38.2 | 0.058 |
| 7 | `nvjet_sm120_tst_mma_96x256x64_2_48x64x64_tmaAB_alignCD4_bz_TNNN` | gemm | 95 | 145.674 | 1533.4 | 0.048 |
| 8 | `_g4_dhq_int4_scan` | other | 1140 | 130.989 | 114.9 | 0.044 |
| 9 | `nvjet_sm120_tst_mma_256x128x64_2_64x64x64_tmaAB_alignCD4_bz_TNNN` | gemm | 144 | 93.265 | 647.7 | 0.031 |
| 10 | `nvjet_sm120_tst_mma_128x176x64_2_32x88x64_tmaAB_alignCD4_bz_TNNN` | gemm | 288 | 59.601 | 206.9 | 0.020 |
| 11 | `void cublasLt::splitKreduce_kernel<32, 16, int, float, __nv_bfloat16, float, __nv_bfloat16, false...` | gemm | 12392 | 52.858 | 4.3 | 0.018 |
| 12 | `nvjet_sm120_tst_mma_64x104x64_4_16x104x64_tmaAB_alignCD4_bz_TNNN` | gemm | 712 | 38.183 | 53.6 | 0.013 |
| 13 | `nvjet_sm120_tst_mma_96x192x64_2_48x48x64_tmaAB_alignCD4_bz_TNNN` | gemm | 144 | 26.646 | 185.0 | 0.009 |
| 14 | `triton_red_fused_add_mul_rms_norm_2` | norm_act | 4560 | 26.308 | 5.8 | 0.009 |
| 15 | `void at::native::sbtopk::gatherTopK<float, unsigned int, 2, false>(at::cuda::detail::TensorInfo<f...` | sampling | 2280 | 24.129 | 10.6 | 0.008 |
| 16 | `void at::native::bitonicSortKVInPlace<2, -1, 16, 16, float, long, at::native::GTOp<float, true>, ...` | other | 1140 | 23.739 | 20.8 | 0.008 |
| 17 | `nvjet_sm120_tst_mma_256x96x64_2_64x48x64_tmaAB_alignCD4_bz_TNNN` | gemm | 120 | 21.467 | 178.9 | 0.007 |
| 18 | `triton_red_fused_add_rms_norm_0` | norm_act | 4560 | 19.788 | 4.3 | 0.007 |
| 19 | `triton_poi_fused_gelu_mul_slice_1` | norm_act | 4560 | 18.144 | 4.0 | 0.006 |
| 20 | `_g4_pfa_v4_fwd` | other | 144 | 16.185 | 112.4 | 0.005 |
| 21 | `nvjet_sm120_tst_mma_128x80x64_3_32x40x64_tmaAB_alignCD4_splitK_TNNN` | gemm | 288 | 16.101 | 55.9 | 0.005 |
| 22 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_3` | norm_act | 4465 | 11.975 | 2.7 | 0.004 |
| 23 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_4` | norm_act | 4465 | 11.640 | 2.6 | 0.004 |
| 24 | `void at::native::_scatter_gather_elementwise_kernel<128, 8, at::native::_cuda_scatter_gather_inte...` | other | 2850 | 9.340 | 3.3 | 0.003 |
| 25 | `void at::native::_scatter_gather_elementwise_kernel<128, 8, at::native::_cuda_scatter_gather_inte...` | other | 950 | 8.846 | 9.3 | 0.003 |
