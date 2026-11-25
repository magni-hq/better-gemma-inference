# Profile summary

> **PROFILED (torch profiler on).** Descriptive of the profiled window only; profiler overhead included. Never compare these timings, or this point's benchmark row, with the article.

- trace `rank0.1795644639831746290.pt.trace.json.gz` (6,604,724 bytes)

GPU span 4034.495 ms, busy 4001.185 ms, **idle fraction 0.008**; summed GPU op time 4014.214 ms (124613 GPU events, 99 distinct names).

## By kernel class

| bucket | ms | share |
|---|---:|---:|
| memcpy | 2.368 | 0.001 |
| attention | 349.543 | 0.087 |
| spec_decode | 3.447 | 0.001 |
| sampling | 27.799 | 0.007 |
| gemm | 2634.859 | 0.656 |
| norm_act | 134.307 | 0.034 |
| other | 861.891 | 0.215 |

## By model-runner phase

not available: no `gpu_model_runner: *` ranges (set VLLM_CUSTOM_SCOPES_FOR_PROFILING=1).

## Engine steps (`execute_context_*` annotations)

| steps | n | CPU ms mean | p50 | p90 | GPU kernel ms mean | gen reqs mean | gen tokens mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 109 | 5.651 | 2.353 | 26.082 | 28.976 | 15.761 | 169.872 |
| decode_only | 96 | 2.431 | 2.173 | 3.706 | 22.943 | 15.906 | 174.969 |
| with_prefill | 13 | 29.435 | 28.686 | 32.029 | 73.528 | 14.692 | 132.231 |

## Top 25 GPU ops by total time

| # | name | class | count | total ms | mean µs | share |
|---:|---|---|---:|---:|---:|---:|
| 1 | `kernel_cutlass_kernel_g4_fused_gemmSm120FusedMlpKernel_object_at__CopyAtom_ThrID10_TVLayoutSrc140...` | gemm | 4621 | 812.272 | 175.8 | 0.202 |
| 2 | `nvjet_sm120_tst_mma_128x112x64_3_32x56x64_tmaAB_alignCD4_splitK_TNNN` | gemm | 9216 | 565.928 | 61.4 | 0.141 |
| 3 | `_g4_tva_fwd` | other | 4608 | 462.526 | 100.4 | 0.115 |
| 4 | `kernel_cutlass_kernel_g4_fused_gemmSm120FusedMlpKernel_object_at__CopyAtom_ThrID10_TVLayoutSrc181...` | gemm | 611 | 407.087 | 666.3 | 0.101 |
| 5 | `kernel_unified_attention` | attention | 4880 | 339.209 | 69.5 | 0.085 |
| 6 | `nvjet_sm120_tst_mma_128x96x64_3_32x48x64_tmaAB_alignCD4_bz_TNNN` | gemm | 3840 | 195.035 | 50.8 | 0.049 |
| 7 | `_w8a16_kernel` | other | 17424 | 182.908 | 10.5 | 0.046 |
| 8 | `nvjet_sm120_tst_mma_256x128x64_2_64x64x64_tmaAB_alignCD4_bz_TNNN` | gemm | 96 | 143.704 | 1496.9 | 0.036 |
| 9 | `_g4_dhq_int4_scan` | other | 1064 | 124.701 | 117.2 | 0.031 |
| 10 | `nvjet_sm120_tst_mma_128x176x64_2_32x88x64_tmaAB_alignCD4_bz_TNNN` | gemm | 564 | 117.111 | 207.6 | 0.029 |
| 11 | `nvjet_sm120_tst_mma_128x208x64_2_32x104x64_tmaAB_alignCD4_bz_TNNN` | gemm | 282 | 65.968 | 233.9 | 0.016 |
| 12 | `nvjet_sm120_tst_mma_128x192x64_2_64x48x64_tmaAB_alignCD4_bz_TNNN` | gemm | 282 | 61.442 | 217.9 | 0.015 |
| 13 | `_g4_pfa_v4_fwd` | other | 624 | 52.177 | 83.6 | 0.013 |
| 14 | `nvjet_sm120_tst_mma_144x192x64_2_144x24x64_tmaAB_alignCD4_bz_TNNN` | gemm | 240 | 45.265 | 188.6 | 0.011 |
| 15 | `nvjet_sm120_tst_mma_128x96x64_3_64x24x64_tmaAB_alignCD4_bz_TNNN` | gemm | 864 | 44.013 | 50.9 | 0.011 |
| 16 | `nvjet_sm120_tst_mma_96x256x64_2_48x64x64_tmaAB_alignCD4_bz_TNNN` | gemm | 240 | 43.264 | 180.3 | 0.011 |
| 17 | `void cublasLt::splitKreduce_kernel<32, 16, int, float, __nv_bfloat16, float, __nv_bfloat16, false...` | gemm | 10106 | 38.596 | 3.8 | 0.010 |
| 18 | `triton_red_fused_add_mul_rms_norm_1` | norm_act | 5232 | 34.363 | 6.6 | 0.009 |
| 19 | `triton_red_fused_add_gate_up_act_rms_norm_0` | norm_act | 5123 | 26.562 | 5.2 | 0.007 |
| 20 | `void at::native::sbtopk::gatherTopK<float, unsigned int, 2, false>(at::cuda::detail::TensorInfo<f...` | sampling | 1064 | 18.224 | 17.1 | 0.004 |
| 21 | `nvjet_sm120_tst_mma_128x160x64_2_64x40x64_tmaAB_alignCD4_bz_TNNN` | gemm | 94 | 18.062 | 192.1 | 0.004 |
| 22 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_2` | norm_act | 5232 | 17.965 | 3.4 | 0.004 |
| 23 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_3` | norm_act | 5123 | 15.227 | 3.0 | 0.004 |
| 24 | `nvjet_sm120_tst_mma_256x112x64_2_64x56x64_tmaAB_alignCD4_bz_TNNN` | gemm | 72 | 14.178 | 196.9 | 0.004 |
| 25 | `nvjet_sm120_tst_mma_128x80x64_3_32x40x64_tmaAB_alignCD4_bz_TNNN` | gemm | 9 | 13.137 | 1459.7 | 0.003 |
