# Profile summary

> **PROFILED (torch profiler on).** Descriptive of the profiled window only; profiler overhead included. Never compare these timings, or this point's benchmark row, with the article.

- trace `rank0.1795035270755475339.pt.trace.json.gz` (6,167,782 bytes)

GPU span 3018.283 ms, busy 2978.681 ms, **idle fraction 0.013**; summed GPU op time 2984.188 ms (152732 GPU events, 81 distinct names).

## By kernel class

| bucket | ms | share |
|---|---:|---:|
| memcpy | 2.026 | 0.001 |
| attention | 107.675 | 0.036 |
| spec_decode | 3.166 | 0.001 |
| sampling | 21.560 | 0.007 |
| gemm | 2508.733 | 0.841 |
| norm_act | 134.860 | 0.045 |
| other | 206.167 | 0.069 |

## By model-runner phase

not available: no `gpu_model_runner: *` ranges (set VLLM_CUSTOM_SCOPES_FOR_PROFILING=1).

## Engine steps (`execute_context_*` annotations)

| steps | n | CPU ms mean | p50 | p90 | GPU kernel ms mean | gen reqs mean | gen tokens mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 138 | 1.728 | 1.460 | 2.079 | 16.970 | 0.986 | 6.899 |
| decode_only | 137 | 1.600 | 1.460 | 1.990 | 16.692 | 0.993 | 6.949 |
| with_prefill | 1 | 19.317 | 19.317 | 19.317 | 55.052 | 0.000 | 0.000 |

## Top 25 GPU ops by total time

| # | name | class | count | total ms | mean µs | share |
|---:|---|---|---:|---:|---:|---:|
| 1 | `nvjet_sm120_tst_mma_64x8x128_5_16x8x128_tmaAB_alignCD4_bz_TNNN` | gemm | 9272 | 1082.920 | 116.8 | 0.363 |
| 2 | `nvjet_sm120_tst_mma_128x8x64_5_32x8x64_tmaAB_alignCD4_splitK_TNNN` | gemm | 13790 | 637.782 | 46.2 | 0.214 |
| 3 | `nvjet_sm120_tst_mma_64x8x64_10_16x8x64_tmaAB_alignCD4_bz_TNNN` | gemm | 7208 | 299.601 | 41.6 | 0.100 |
| 4 | `void cutlass::Kernel2<cutlass_75_wmma_tensorop_bf16_s161616gemm_bf16_32x32_64x2_tn_align1>(cutlas...` | gemm | 136 | 184.698 | 1358.1 | 0.062 |
| 5 | `_g4_dhq_fp8_scan` | other | 822 | 149.814 | 182.3 | 0.050 |
| 6 | `nvjet_sm120_tst_mma_256x8x64_2_64x8x64_tmaAB_alignCD4_splitK_TNNN` | gemm | 5440 | 123.888 | 22.8 | 0.042 |
| 7 | `kernel_unified_attention` | attention | 9816 | 97.967 | 10.0 | 0.033 |
| 8 | `nvjet_sm120_tst_mma_128x8x64_5_32x8x64_tmaAB_alignCD4_bz_TNNN` | gemm | 3974 | 88.273 | 22.2 | 0.030 |
| 9 | `reduce_segments` | other | 9816 | 38.141 | 3.9 | 0.013 |
| 10 | `triton_red_fused_add_mul_rms_norm_2` | norm_act | 6576 | 35.091 | 5.3 | 0.012 |
| 11 | `void cublasLt::splitKreduce_kernel<32, 16, int, float, __nv_bfloat16, float, __nv_bfloat16, false...` | gemm | 20454 | 27.208 | 1.3 | 0.009 |
| 12 | `triton_red_fused_add_rms_norm_0` | norm_act | 6576 | 25.796 | 3.9 | 0.009 |
| 13 | `nvjet_sm120_tst_mma_128x128x64_3_64x32x64_tmaAB_alignCD4_bz_TNNN` | gemm | 48 | 25.058 | 522.0 | 0.008 |
| 14 | `triton_poi_fused_gelu_mul_slice_1` | norm_act | 9864 | 17.440 | 1.8 | 0.006 |
| 15 | `nvjet_sm120_tst_mma_128x144x64_2_32x72x64_tmaAB_alignCD4_bz_TNNN` | gemm | 96 | 16.786 | 174.9 | 0.006 |
| 16 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_4` | norm_act | 6439 | 14.718 | 2.3 | 0.005 |
| 17 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_3` | norm_act | 6439 | 13.592 | 2.1 | 0.005 |
| 18 | `nvjet_sm120_tst_mma_64x8x128_5_16x8x128_tmaAB_alignCD4_splitK_TNNN` | gemm | 1224 | 13.565 | 11.1 | 0.004 |
| 19 | `void at::native::sbtopk::gatherTopK<float, unsigned int, 1, false>(at::cuda::detail::TensorInfo<f...` | sampling | 822 | 11.486 | 14.0 | 0.004 |
| 20 | `reshape_and_cache_kernel_flash` | attention | 6576 | 9.708 | 1.5 | 0.003 |
| 21 | `triton_per_fused_add_mul_rms_norm_2` | norm_act | 3288 | 7.718 | 2.3 | 0.003 |
| 22 | `nvjet_sm120_tst_mma_128x176x64_2_32x88x64_tmaAB_alignCD4_bz_TNNN` | gemm | 48 | 7.606 | 158.5 | 0.003 |
| 23 | `triton_per_fused_rms_norm_split_with_sizes_view_5` | norm_act | 6439 | 6.946 | 1.1 | 0.002 |
| 24 | `triton_per_fused_add_rms_norm_0` | norm_act | 3288 | 5.400 | 1.6 | 0.002 |
| 25 | `_resample_kernel` | sampling | 136 | 5.380 | 39.6 | 0.002 |
