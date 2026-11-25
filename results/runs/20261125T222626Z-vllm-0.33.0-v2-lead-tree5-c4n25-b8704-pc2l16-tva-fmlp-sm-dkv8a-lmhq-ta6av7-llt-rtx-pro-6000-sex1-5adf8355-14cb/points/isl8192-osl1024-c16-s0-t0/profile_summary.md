# Profile summary

> **PROFILED (torch profiler on).** Descriptive of the profiled window only; profiler overhead included. Never compare these timings, or this point's benchmark row, with the article.

- trace `rank0.1795645944974769669.pt.trace.json.gz` (5,480,013 bytes)

GPU span 4379.148 ms, busy 4352.187 ms, **idle fraction 0.006**; summed GPU op time 4366.876 ms (118970 GPU events, 96 distinct names).

## By kernel class

| bucket | ms | share |
|---|---:|---:|
| memcpy | 2.247 | 0.001 |
| attention | 425.447 | 0.097 |
| spec_decode | 3.270 | 0.001 |
| sampling | 27.453 | 0.006 |
| gemm | 2672.508 | 0.612 |
| norm_act | 150.938 | 0.035 |
| other | 1085.012 | 0.248 |

## By model-runner phase

not available: no `gpu_model_runner: *` ranges (set VLLM_CUSTOM_SCOPES_FOR_PROFILING=1).

## Engine steps (`execute_context_*` annotations)

| steps | n | CPU ms mean | p50 | p90 | GPU kernel ms mean | gen reqs mean | gen tokens mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 103 | 3.607 | 2.943 | 4.041 | 33.011 | 15.951 | 174.903 |
| decode_only | 100 | 2.904 | 2.913 | 3.883 | 24.721 | 15.990 | 175.890 |
| with_prefill | 3 | 27.021 | 31.133 | 33.003 | 309.336 | 14.667 | 142.000 |

## Top 25 GPU ops by total time

| # | name | class | count | total ms | mean µs | share |
|---:|---|---|---:|---:|---:|---:|
| 1 | `kernel_cutlass_kernel_g4_fused_gemmSm120FusedMlpKernel_object_at__CopyAtom_ThrID10_TVLayoutSrc140...` | gemm | 4802 | 842.497 | 175.4 | 0.193 |
| 2 | `_g4_tva_fwd` | other | 4800 | 662.287 | 138.0 | 0.152 |
| 3 | `nvjet_sm120_tst_mma_128x112x64_3_32x56x64_tmaAB_alignCD4_splitK_TNNN` | gemm | 9696 | 594.990 | 61.4 | 0.136 |
| 4 | `kernel_unified_attention` | attention | 4248 | 413.083 | 97.2 | 0.095 |
| 5 | `kernel_cutlass_kernel_g4_fused_gemmSm120FusedMlpKernel_object_at__CopyAtom_ThrID10_TVLayoutSrc181...` | gemm | 94 | 377.781 | 4019.0 | 0.086 |
| 6 | `nvjet_sm120_tst_mma_256x128x64_2_64x64x64_tmaAB_alignCD4_bz_TNNN` | gemm | 157 | 214.685 | 1367.4 | 0.049 |
| 7 | `nvjet_sm120_tst_mma_128x96x64_3_32x48x64_tmaAB_alignCD4_bz_TNNN` | gemm | 4000 | 203.594 | 50.9 | 0.047 |
| 8 | `_w8a16_kernel` | other | 16668 | 175.053 | 10.5 | 0.040 |
| 9 | `nvjet_sm120_tst_mma_128x160x64_2_64x40x64_tmaAB_alignCD4_bz_TNNN` | gemm | 102 | 127.757 | 1252.5 | 0.029 |
| 10 | `_g4_dhq_int4_scan` | other | 1026 | 120.516 | 117.5 | 0.028 |
| 11 | `nvjet_sm120_tst_mma_128x176x64_2_32x88x64_tmaAB_alignCD4_bz_TNNN` | gemm | 54 | 110.174 | 2040.3 | 0.025 |
| 12 | `_g4_pfa_v4_fwd` | other | 144 | 87.087 | 604.8 | 0.020 |
| 13 | `nvjet_sm120_tst_mma_128x128x64_3_64x64x64_tmaAB_alignCD4_bz_TNNN` | gemm | 40 | 48.135 | 1203.4 | 0.011 |
| 14 | `nvjet_sm120_tst_mma_128x96x64_3_64x24x64_tmaAB_alignCD4_bz_TNNN` | gemm | 900 | 45.510 | 50.6 | 0.010 |
| 15 | `triton_red_fused_add_mul_rms_norm_1` | norm_act | 4944 | 41.487 | 8.4 | 0.009 |
| 16 | `void cublasLt::splitKreduce_kernel<32, 16, int, float, __nv_bfloat16, float, __nv_bfloat16, false...` | gemm | 10600 | 40.592 | 3.8 | 0.009 |
| 17 | `triton_red_fused_add_gate_up_act_rms_norm_0` | norm_act | 4841 | 29.115 | 6.0 | 0.007 |
| 18 | `nvjet_sm120_tst_mma_96x256x64_2_48x64x64_tmaAB_alignCD4_bz_TNNN` | gemm | 40 | 22.008 | 550.2 | 0.005 |
| 19 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_2` | norm_act | 4944 | 21.658 | 4.4 | 0.005 |
| 20 | `void at::native::sbtopk::gatherTopK<float, unsigned int, 2, false>(at::cuda::detail::TensorInfo<f...` | sampling | 1026 | 17.272 | 16.8 | 0.004 |
| 21 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_3` | norm_act | 4841 | 16.038 | 3.3 | 0.004 |
| 22 | `nvjet_sm120_tst_mma_128x96x64_3_64x24x64_tmaAB_alignCD4_splitK_TNNN` | gemm | 900 | 12.939 | 14.4 | 0.003 |
| 23 | `reshape_and_cache_kernel_flash` | attention | 5150 | 12.364 | 2.4 | 0.003 |
| 24 | `nvjet_sm120_tst_mma_192x112x64_2_48x56x64_tmaAB_alignCD4_bz_TNNN` | gemm | 400 | 11.483 | 28.7 | 0.003 |
| 25 | `reduce_segments` | other | 1050 | 10.527 | 10.0 | 0.002 |
