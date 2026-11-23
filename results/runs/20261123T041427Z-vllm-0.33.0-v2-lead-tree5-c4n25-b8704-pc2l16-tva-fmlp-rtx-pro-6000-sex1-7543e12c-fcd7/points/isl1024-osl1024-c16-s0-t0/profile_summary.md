# Profile summary

> **PROFILED (torch profiler on).** Descriptive of the profiled window only; profiler overhead included. Never compare these timings, or this point's benchmark row, with the article.

- trace `rank0.1795407540290677582.pt.trace.json.gz` (17,028,770 bytes)

GPU span 2015.740 ms, busy 1964.449 ms, **idle fraction 0.025**; summed GPU op time 1972.302 ms (68184 GPU events, 85 distinct names).

## By kernel class

| bucket | ms | share |
|---|---:|---:|
| memcpy | 1.210 | 0.001 |
| attention | 205.478 | 0.104 |
| spec_decode | 1.822 | 0.001 |
| sampling | 15.205 | 0.008 |
| gemm | 1202.704 | 0.610 |
| norm_act | 78.344 | 0.040 |
| other | 467.541 | 0.237 |

## By model-runner phase

not available: no `gpu_model_runner: *` ranges (set VLLM_CUSTOM_SCOPES_FOR_PROFILING=1).

## Engine steps (`execute_context_*` annotations)

| steps | n | CPU ms mean | p50 | p90 | GPU kernel ms mean | gen reqs mean | gen tokens mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 57 | 5.635 | 3.436 | 4.398 | 25.519 | 15.930 | 174.175 |
| decode_only | 55 | 3.506 | 3.411 | 4.274 | 23.672 | 15.964 | 175.600 |
| with_prefill | 2 | 64.200 | 52.674 | 75.726 | 76.312 | 15.000 | 135.000 |

## Top 25 GPU ops by total time

| # | name | class | count | total ms | mean µs | share |
|---:|---|---|---:|---:|---:|---:|
| 1 | `nvjet_sm120_tst_mma_192x176x64_2_48x88x64_tmaAB_alignCD4_bz_TNNN` | gemm | 2640 | 472.913 | 179.1 | 0.240 |
| 2 | `nvjet_sm120_tst_mma_128x112x64_3_32x56x64_tmaAB_alignCD4_splitK_TNNN` | gemm | 5280 | 338.608 | 64.1 | 0.172 |
| 3 | `_g4_tva_fwd` | other | 2640 | 267.066 | 101.2 | 0.135 |
| 4 | `kernel_unified_attention` | attention | 2360 | 200.801 | 85.1 | 0.102 |
| 5 | `nvjet_sm120_tst_mma_128x96x64_3_32x48x64_tmaAB_alignCD4_bz_TNNN` | gemm | 2200 | 115.047 | 52.3 | 0.058 |
| 6 | `_w8a16_kernel` | other | 9198 | 96.694 | 10.5 | 0.049 |
| 7 | `nvjet_sm120_tst_mma_256x128x64_2_64x64x64_tmaAB_alignCD4_bz_TNNN` | gemm | 55 | 82.576 | 1501.4 | 0.042 |
| 8 | `_g4_dhq_int4_scan` | other | 566 | 66.594 | 117.7 | 0.034 |
| 9 | `kernel_cutlass_kernel_g4_fused_gemmSm120FusedMlpKernel_object_at__CopyAtom_ThrID10_TVLayoutSrc181...` | gemm | 96 | 66.549 | 693.2 | 0.034 |
| 10 | `nvjet_sm120_tst_mma_128x192x64_2_64x48x64_tmaAB_alignCD4_bz_TNNN` | gemm | 192 | 41.892 | 218.2 | 0.021 |
| 11 | `nvjet_sm120_tst_mma_128x96x64_3_64x24x64_tmaAB_alignCD4_bz_TNNN` | gemm | 495 | 25.786 | 52.1 | 0.013 |
| 12 | `void cublasLt::splitKreduce_kernel<32, 16, int, float, __nv_bfloat16, float, __nv_bfloat16, false...` | gemm | 5775 | 22.020 | 3.8 | 0.011 |
| 13 | `triton_red_fused_add_mul_rms_norm_1` | norm_act | 2736 | 16.727 | 6.1 | 0.009 |
| 14 | `nvjet_sm120_tst_mma_144x192x64_2_144x24x64_tmaAB_alignCD4_bz_TNNN` | gemm | 80 | 15.116 | 188.9 | 0.008 |
| 15 | `triton_red_fused_add_gate_up_act_rms_norm_0` | norm_act | 2736 | 13.248 | 4.8 | 0.007 |
| 16 | `_gelu_pairs_kernel` | norm_act | 2640 | 10.726 | 4.1 | 0.005 |
| 17 | `void at::native::sbtopk::gatherTopK<float, unsigned int, 2, false>(at::cuda::detail::TensorInfo<f...` | sampling | 566 | 9.641 | 17.0 | 0.005 |
| 18 | `_g4_pfa_v4_fwd` | other | 96 | 8.284 | 86.3 | 0.004 |
| 19 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_2` | norm_act | 2736 | 8.275 | 3.0 | 0.004 |
| 20 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_3` | norm_act | 2679 | 7.313 | 2.7 | 0.004 |
| 21 | `nvjet_sm120_tst_mma_128x96x64_3_64x24x64_tmaAB_alignCD4_splitK_TNNN` | gemm | 495 | 7.309 | 14.8 | 0.004 |
| 22 | `nvjet_sm120_tst_mma_192x112x64_2_48x56x64_tmaAB_alignCD4_bz_TNNN` | gemm | 220 | 6.485 | 29.5 | 0.003 |
| 23 | `void at::native::vectorized_elementwise_kernel<4, at::native::tanh_kernel_cuda(at::TensorIterator...` | other | 57 | 5.063 | 88.8 | 0.003 |
| 24 | `triton_per_fused_add_linear_hybrid_mul_rms_norm_t_2` | norm_act | 1698 | 4.806 | 2.8 | 0.002 |
| 25 | `reshape_and_cache_kernel_flash` | attention | 2736 | 4.677 | 1.7 | 0.002 |
