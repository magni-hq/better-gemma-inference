# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

# Modified for Gemma 4 12B (prefill linears): derived from NVIDIA/cutlass v4.8.0
# examples/python/CuTeDSL/cute/blackwell_geforce/kernel/dense_gemm/dense_gemm.py via kernels/cute_gemm/fused_gemm_pp.py
# (the epilogue-tuned fused gate_up kernel, D-162). Same mainloop (TMA loads, mma.sync m16n8k16, persistent,
# warp-specialised, fence-free release, split k-tile schedule); the fused GELU epilogue is replaced by a plain
# BF16 store of the fp32 accumulators, 16 B per thread through an N permutation of the tiled MMA.

"""Dense prefill GEMM on sm_120: C = A . B^T, BF16 in / fp32 accumulate / BF16 out (CuTe DSL).

    C[m, n] = sum_k A[m, k] * B[n, k]          (nn.Linear: x [M, K] times weight [N, K], no bias)

A (M, K, 1) K-major, B (N, K, 1) K-major, C (M, N, 1) N-major, all BF16. Requirements (checked by the caller):
N % BN == 0, K % BK == 0, C's row stride % 8 == 0 and a 16 B aligned base (16 B vector stores), M any (TMA zero-fills
the A tail; rows >= M are not stored).

Why: on the RTX PRO 6000 (188 SMs) cuBLAS 13.10 runs Gemma 4 12B's qkv / o / down projections at 380-420 TFLOPS at
prefill sizes, while this mainloop without an epilogue reaches 425-435 (kernels/fused_mlp_pp_bench.py ``_ez``), and
the tile shape can be chosen per (N, K, M) against wave quantization. Numerics: one fp32 accumulation per output in
k order, one RN rounding to BF16; bit-identical to cuBLAS 13.10 at every Gemma 4 shape and M measured
(kernels/dense_gemm_pp_bench.py, kernels/prefill_dense_check.py) except the BK = 32 tile (other k grouping).
``sched="base"`` (the example's schedule without the release fence) produced WRONG outputs (a few dozen elements,
abs err ~0.3) at some shapes in results/kernels/20261126T152403Z-dense_gemm_pp_bench-7d7499: it is rejected.
"""

import torch  # noqa: F401  (callers pass torch tensors through cutlass.cute.runtime.from_dlpack)

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.pipeline as pipeline
import cutlass.utils.hopper_helpers as sm90_utils


def _rank_up(t, n):
    """View of ``t`` with ``n`` trailing size-1 modes (cute.gemm wants (V, M) x (V, N) -> (V, M, N) operands)."""
    lay = t.layout
    for _ in range(n):   # trace-time Python loop
        lay = cute.append(lay, cute.make_layout(1))
    return cute.make_tensor(t.iterator, lay)


class Sm120DenseGemmPPKernel:
    def __init__(self, acc_dtype, tile_shape_mnk, max_ab_stage=8, atom_layout=(4, 2, 1), raster_along_m=True,
                 swizzle_size=1, sched="split", k_unroll=1):
        """``tile_shape_mnk`` (BM, BN, BK); ``atom_layout`` the 8 MMA warps' (M, N, 1) arrangement (BN / (8 * WN)
        must be a multiple of 4: each thread stores 8 consecutive outputs); ``sched="split"`` / ``"base"`` as in
        fused_gemm_pp.py; ``raster_along_m`` / ``swizzle_size`` the persistent scheduler's tile order."""
        self.acc_dtype = acc_dtype
        self.cluster_shape_mnk = (1, 1, 1)
        self.tile_shape_mnk = tuple(tile_shape_mnk)
        self.max_ab_stage = max_ab_stage
        self.raster_along_m = bool(raster_along_m)
        self.swizzle_size = int(swizzle_size)
        if sched != "split":   # "base" without a release fence gave wrong elements (see the module docstring)
            raise ValueError("only sched='split' is supported")
        self.sched = sched
        self.k_unroll = int(k_unroll)
        self.atom_layout = tuple(atom_layout)
        assert self.atom_layout[0] * self.atom_layout[1] * self.atom_layout[2] == 8
        assert self.tile_shape_mnk[1] % (8 * self.atom_layout[1] * 4) == 0, "BN / (8 * WN) must be a multiple of 4"
        assert self.tile_shape_mnk[0] % (16 * self.atom_layout[0]) == 0
        self.num_mma_warps = 8
        self.threads_per_cta = (self.num_mma_warps + 4) * 32   # + 1 DMA warp (padded to a warpgroup)
        self.smem_capacity = cutlass.memory.get_smem_capacity_in_bytes()
        self.buffer_align_bytes = 1024
        self.load_register_requirement = 40
        self.mma_register_requirement = 232

    def _setup_attributes(self):
        self.mma_inst_mnk = (16, 8, 16)
        op = cute.nvgpu.warp.MmaF16BF16Op(self.a_dtype, self.acc_dtype, self.mma_inst_mnk)
        tC = cute.make_layout(self.atom_layout)
        # N permutation: MMA-space column i = e + 2t + 8w + 8*WN*r (e: element of the thread's column pair, t: lane % 4,
        # w: N-warp, r: repetition) goes to e + 2*(r % 4) + 8t + 32w + 32*WN*(r // 4), so each thread's accumulators
        # cover runs of 8 consecutive columns (one 16 B store per run and row). Same products and k-order per output.
        wn = self.atom_layout[1]
        reps = self.tile_shape_mnk[1] // (8 * wn)
        perm_n = cute.make_layout((2, 4, wn, 4, reps // 4), stride=(1, 8, 32, 2, 32 * wn))
        permutation_mnk = (self.atom_layout[0] * self.mma_inst_mnk[0], perm_n,
                           self.atom_layout[2] * self.mma_inst_mnk[2])
        self.tiled_mma = cute.make_tiled_mma(op, tC, permutation_mnk=permutation_mnk)
        self.cta_layout_mnk = cute.make_layout(self.cluster_shape_mnk)

        # No epilogue staging: all shared memory (minus barriers) goes to A/B stages.
        bm, bn, bk = self.tile_shape_mnk
        ab_bytes = (bm * bk * self.a_dtype.width + bn * bk * self.b_dtype.width) // 8
        budget = self.smem_capacity - 1024 - 1024
        self.ab_stage = min(budget // ab_bytes, self.max_ab_stage)
        print(f"Computed pipeline stages: ab_stage={self.ab_stage}, epi_stage=0")
        if self.ab_stage < 2:
            raise ValueError("not enough shared memory for 2 A/B stages")
        self.a_smem_layout_staged = sm90_utils.make_smem_layout_a(
            self.a_layout, self.tile_shape_mnk, self.a_dtype, self.ab_stage)
        self.b_smem_layout_staged = sm90_utils.make_smem_layout_b(
            self.b_layout, self.tile_shape_mnk, self.b_dtype, self.ab_stage)

    @cute.jit
    def __call__(self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, max_active_clusters: cutlass.Constexpr,
                 stream: cuda.CUstream):
        """a (M, K, L) K-major, b (N, K, L) K-major, c (M, N, L) N-major."""
        self.a_dtype = a.element_type
        self.b_dtype = b.element_type
        self.c_dtype = c.element_type
        self.a_layout = cutlass.tensor_utils.LayoutEnum.from_tensor(a)
        self.b_layout = cutlass.tensor_utils.LayoutEnum.from_tensor(b)
        if cutlass.const_expr(self.a_dtype != self.b_dtype or self.a_dtype.width != 16):
            raise TypeError("a and b must both be 16-bit and of one dtype")
        self._setup_attributes()
        tma_atom_a, tma_tensor_a = self._make_tma_atoms_and_tensors(
            a, self.a_smem_layout_staged, (self.tile_shape_mnk[0], self.tile_shape_mnk[2]))
        tma_atom_b, tma_tensor_b = self._make_tma_atoms_and_tensors(
            b, self.b_smem_layout_staged, (self.tile_shape_mnk[1], self.tile_shape_mnk[2]))
        tile_sched_params, grid = self._compute_grid(c, self.tile_shape_mnk, max_active_clusters)

        @cute.struct
        class SharedStorage:
            sA: cute.struct.Align[
                cute.struct.MemRange[self.a_dtype, cute.cosize(self.a_smem_layout_staged)], self.buffer_align_bytes]
            sB: cute.struct.Align[
                cute.struct.MemRange[self.b_dtype, cute.cosize(self.b_smem_layout_staged)], self.buffer_align_bytes]
            mainloop_pipeline_array_ptr: cute.struct.MemRange[cutlass.Int64, self.ab_stage * 2]

        self.shared_storage = SharedStorage
        self.kernel(tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b, c, self.tiled_mma, self.cta_layout_mnk,
                    self.a_smem_layout_staged, self.b_smem_layout_staged, tile_sched_params).launch(
            grid=grid, block=[self.threads_per_cta, 1, 1], cluster=list(self.cluster_shape_mnk), stream=stream,
            min_blocks_per_mp=1)
        return

    @cute.kernel
    def kernel(self, tma_atom_a: cute.CopyAtom, mA_mkl: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_nkl: cute.Tensor,
               mC_mnl: cute.Tensor, tiled_mma: cute.TiledMma, cta_layout_mnk: cute.Layout,
               a_smem_layout_staged: cute.ComposedLayout, b_smem_layout_staged: cute.ComposedLayout,
               tile_sched_params: utils.PersistentTileSchedulerParams):
        """Persistent dense GEMM: mainloop as fused_gemm_pp.py, register -> global BF16 epilogue."""
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if warp_idx == 0:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_a)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_b)
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cluster_coord_mnk = cta_layout_mnk.get_flat_coord(cta_rank_in_cluster)

        a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, 0))
        b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, 0))
        tma_copy_bytes = cute.size_in_bytes(self.a_dtype, a_smem_layout) + cute.size_in_bytes(self.b_dtype,
                                                                                               b_smem_layout)
        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        mainloop_pipeline_array_ptr = storage.mainloop_pipeline_array_ptr.data_ptr()
        mainloop_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        mainloop_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Warp, self.num_mma_warps)
        cta_layout_vmnk = cute.make_layout((1, *cta_layout_mnk.shape))
        mainloop_pipeline = pipeline.PipelineTmaAsync.create(
            num_stages=self.ab_stage,
            producer_group=mainloop_pipeline_producer_group,
            consumer_group=mainloop_pipeline_consumer_group,
            tx_count=tma_copy_bytes,
            barrier_storage=mainloop_pipeline_array_ptr,
            cta_layout_vmnk=cta_layout_vmnk,
            enable_multicast_signaling=True,
        )

        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)

        # (bM, bK, loopM, loopK, loopL) / (bN, bK, loopN, loopK, loopL) / (bM, bN, loopM, loopN, loopL)
        gA_mkl = cute.local_tile(mA_mkl, cute.slice_(self.tile_shape_mnk, (None, 0, None)), (None, None, None))
        gB_nkl = cute.local_tile(mB_nkl, cute.slice_(self.tile_shape_mnk, (0, None, None)), (None, None, None))
        gC_mnl = cute.local_tile(mC_mnl, cute.slice_(self.tile_shape_mnk, (None, None, 0)), (None, None, None))

        thr_mma = tiled_mma.get_slice(tidx)
        a_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (0, None, 0)).shape)
        tAsA, tAgA = cute.nvgpu.cpasync.tma_partition(
            tma_atom_a, cluster_coord_mnk[1], a_cta_layout, cute.group_modes(sA, 0, 2), cute.group_modes(gA_mkl, 0, 2))
        b_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (None, 0, 0)).shape)
        tBsB, tBgB = cute.nvgpu.cpasync.tma_partition(
            tma_atom_b, cluster_coord_mnk[0], b_cta_layout, cute.group_modes(sB, 0, 2), cute.group_modes(gB_nkl, 0, 2))

        tCsA = thr_mma.partition_A(sA)
        tCsB = thr_mma.partition_B(sB)
        tCrA = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])
        tCrB = tiled_mma.make_fragment_B(tCsB[None, None, None, 0])

        # (m, n) tile coordinates of every accumulator element of this thread
        cC = cute.make_identity_tensor((self.tile_shape_mnk[0], self.tile_shape_mnk[1]))
        tCcC = thr_mma.partition_C(cC)
        accumulators = cute.make_rmem_tensor(tCcC.shape[:3], self.acc_dtype)

        pipeline.sync(barrier_id=1)
        k_tile_cnt = cute.size(gA_mkl, mode=[3])
        tile_sched = utils.StaticPersistentTileScheduler.create(
            tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim())
        work_tile = tile_sched.initial_work_tile_info()
        mainloop_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.ab_stage)
        mainloop_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stage)

        if warp_idx < self.num_mma_warps:
            cute.arch.setmaxregister_increase(self.mma_register_requirement)
            num_k_blocks = cute.size(tCrA, mode=[2])
            mma_m = cute.size(accumulators, mode=[1])
            mma_n = cute.size(accumulators, mode=[2])
            n_half = mma_n // 2

            atom_copy_ldmatrix_A = cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(self.a_layout.is_m_major_a(), 4), self.a_dtype)
            atom_copy_ldmatrix_B = cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(self.b_layout.is_n_major_b(), 4), self.b_dtype)
            smem_tiled_copy_A = cute.make_tiled_copy_A(atom_copy_ldmatrix_A, tiled_mma)
            smem_tiled_copy_B = cute.make_tiled_copy_B(atom_copy_ldmatrix_B, tiled_mma)
            thr_copy_ldmatrix_A = smem_tiled_copy_A.get_slice(tidx)
            thr_copy_ldmatrix_B = smem_tiled_copy_B.get_slice(tidx)
            tCsA_copy_view = thr_copy_ldmatrix_A.partition_S(sA)
            tCrA_copy_view = thr_copy_ldmatrix_A.retile(tCrA)
            tCsB_copy_view = thr_copy_ldmatrix_B.partition_S(sB)
            tCrB_copy_view = thr_copy_ldmatrix_B.retile(tCrB)

            while work_tile.is_valid_tile:
                tile_coord_mnl = work_tile.tile_idx
                gC_slice = gC_mnl[(None, None, *tile_coord_mnl)]
                accumulators.fill(0.0)
                mainloop_consumer_state.reset_count()

                peek_ab_full_status = cutlass.Boolean(1)
                if mainloop_consumer_state.count < k_tile_cnt:
                    peek_ab_full_status = mainloop_pipeline.consumer_try_wait(mainloop_consumer_state)
                mainloop_pipeline.consumer_wait(mainloop_consumer_state, peek_ab_full_status)
                tCsA_p = tCsA_copy_view[None, None, None, mainloop_consumer_state.index]
                tCsB_p = tCsB_copy_view[None, None, None, mainloop_consumer_state.index]
                cute.copy(smem_tiled_copy_A, tCsA_p[None, None, 0], tCrA_copy_view[None, None, 0])
                cute.copy(smem_tiled_copy_B, tCsB_p[None, None, 0], tCrB_copy_view[None, None, 0])

                for k_tile in range(0, k_tile_cnt - 1, 1, unroll=self.k_unroll):
                    for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                        k_block_next = 0 if k_block_idx + 1 == num_k_blocks else k_block_idx + 1
                        if cutlass.const_expr(self.sched == "split" and k_block_idx == num_k_blocks - 1):
                            # fragments of this k-block are in registers: free the stage, keep the tensor pipe busy
                            # with half the k-block while the barrier test and the next ldmatrix are in flight
                            mainloop_pipeline.consumer_release(mainloop_consumer_state)
                            mainloop_consumer_state.advance()
                            for n_i in cutlass.range_constexpr(n_half):
                                for m_i in cutlass.range_constexpr(mma_m):
                                    acc_mn = _rank_up(accumulators[(None, m_i, n_i)], 2)
                                    cute.gemm(tiled_mma, acc_mn, _rank_up(tCrA[(None, m_i, k_block_idx)], 1),
                                              _rank_up(tCrB[(None, n_i, k_block_idx)], 1), acc_mn)
                            peek_ab_full_status = mainloop_pipeline.consumer_try_wait(mainloop_consumer_state)
                            tCsA_p = tCsA_copy_view[None, None, None, mainloop_consumer_state.index]
                            tCsB_p = tCsB_copy_view[None, None, None, mainloop_consumer_state.index]
                            mainloop_pipeline.consumer_wait(mainloop_consumer_state, peek_ab_full_status)
                            cute.copy(smem_tiled_copy_A, tCsA_p[None, None, k_block_next],
                                      tCrA_copy_view[None, None, k_block_next])
                            cute.copy(smem_tiled_copy_B, tCsB_p[None, None, k_block_next],
                                      tCrB_copy_view[None, None, k_block_next])
                            for n_i in cutlass.range_constexpr(n_half, mma_n):
                                for m_i in cutlass.range_constexpr(mma_m):
                                    acc_mn = _rank_up(accumulators[(None, m_i, n_i)], 2)
                                    cute.gemm(tiled_mma, acc_mn, _rank_up(tCrA[(None, m_i, k_block_idx)], 1),
                                              _rank_up(tCrB[(None, n_i, k_block_idx)], 1), acc_mn)
                        else:
                            if k_block_idx == num_k_blocks - 1:
                                mainloop_pipeline.consumer_release(mainloop_consumer_state)
                                mainloop_consumer_state.advance()
                                peek_ab_full_status = cutlass.Boolean(1)
                                peek_ab_full_status = mainloop_pipeline.consumer_try_wait(mainloop_consumer_state)
                                tCsA_p = tCsA_copy_view[None, None, None, mainloop_consumer_state.index]
                                tCsB_p = tCsB_copy_view[None, None, None, mainloop_consumer_state.index]
                                mainloop_pipeline.consumer_wait(mainloop_consumer_state, peek_ab_full_status)
                            cute.copy(smem_tiled_copy_A, tCsA_p[None, None, k_block_next],
                                      tCrA_copy_view[None, None, k_block_next])
                            cute.copy(smem_tiled_copy_B, tCsB_p[None, None, k_block_next],
                                      tCrB_copy_view[None, None, k_block_next])
                            cute.gemm(tiled_mma, accumulators, tCrA[None, None, k_block_idx],
                                      tCrB[None, None, k_block_idx], accumulators)
                # last k_tile
                for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                    k_block_next = 0 if k_block_idx + 1 == num_k_blocks else k_block_idx + 1
                    if k_block_idx == num_k_blocks - 1:
                        mainloop_pipeline.consumer_release(mainloop_consumer_state)
                        mainloop_consumer_state.advance()
                    if k_block_next > 0:
                        cute.copy(smem_tiled_copy_A, tCsA_p[None, None, k_block_next],
                                  tCrA_copy_view[None, None, k_block_next])
                        cute.copy(smem_tiled_copy_B, tCsB_p[None, None, k_block_next],
                                  tCrB_copy_view[None, None, k_block_next])
                    cute.gemm(tiled_mma, accumulators, tCrA[None, None, k_block_idx], tCrB[None, None, k_block_idx],
                              accumulators)

                # EPILOGUE: C = BF16(acc), 8 consecutive outputs (16 B) per thread, row and run
                m_rem = cute.size(mC_mnl, mode=[0]) - tile_coord_mnl[0] * self.tile_shape_mnk[0]
                for mi in cutlass.range_constexpr(mma_m):
                    for vh in cutlass.range_constexpr(cute.size(accumulators, mode=[0]) // 2):
                        for gi in cutlass.range_constexpr(mma_n // 4):
                            crd = tCcC[(2 * vh, mi, 4 * gi)]
                            frag = cute.make_rmem_tensor((8,), self.c_dtype)
                            for r in cutlass.range_constexpr(4):
                                frag[2 * r] = accumulators[(2 * vh, mi, 4 * gi + r)].to(self.c_dtype)
                                frag[2 * r + 1] = accumulators[(2 * vh + 1, mi, 4 * gi + r)].to(self.c_dtype)
                            if crd[0] < m_rem:
                                off = cute.crd2idx((crd[0], crd[1]), gC_slice.layout)
                                ptr = cute.make_ptr(self.c_dtype, gC_slice.iterator.toint() + off * 2,
                                                    cute.AddressSpace.gmem, assumed_align=16)
                                cute.autovec_copy(frag, cute.make_tensor(ptr, cute.make_layout(8)))

                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
        elif warp_idx == self.num_mma_warps:
            cute.arch.setmaxregister_decrease(self.load_register_requirement)
            while work_tile.is_valid_tile:
                tile_coord_mnl = work_tile.tile_idx
                tAgA_mkl = tAgA[(None, tile_coord_mnl[0], None, tile_coord_mnl[2])]
                tBgB_nkl = tBgB[(None, tile_coord_mnl[1], None, tile_coord_mnl[2])]
                mainloop_producer_state.reset_count()
                for k_tile in range(0, k_tile_cnt, 1, unroll=1):
                    mainloop_pipeline.producer_acquire(mainloop_producer_state)
                    tAgA_k = tAgA_mkl[(None, mainloop_producer_state.count)]
                    tAsA_pipe = tAsA[(None, mainloop_producer_state.index)]
                    tBgB_k = tBgB_nkl[(None, mainloop_producer_state.count)]
                    tBsB_pipe = tBsB[(None, mainloop_producer_state.index)]
                    cute.copy(tma_atom_a, tAgA_k, tAsA_pipe,
                              tma_bar_ptr=mainloop_pipeline.producer_get_barrier(mainloop_producer_state), mcast_mask=0)
                    cute.copy(tma_atom_b, tBgB_k, tBsB_pipe,
                              tma_bar_ptr=mainloop_pipeline.producer_get_barrier(mainloop_producer_state), mcast_mask=0)
                    mainloop_pipeline.producer_commit(mainloop_producer_state)
                    mainloop_producer_state.advance()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            mainloop_pipeline.producer_tail(mainloop_producer_state)
        else:
            cute.arch.setmaxregister_decrease(self.load_register_requirement)
        return

    def _compute_grid(self, c, tile_shape_mnk, max_active_clusters):
        c_shape = cute.slice_(tile_shape_mnk, (None, None, 0))
        gc = cute.zipped_divide(c, tiler=c_shape)
        num_ctas_mnl = gc[(0, (None, None, None))].shape
        if self.raster_along_m and self.swizzle_size == 1:
            tile_sched_params = utils.PersistentTileSchedulerParams(num_ctas_mnl, self.cluster_shape_mnk)
        else:  # raises TypeError on a CuTe DSL without these knobs (no silent fallback)
            tile_sched_params = utils.PersistentTileSchedulerParams(
                num_ctas_mnl, self.cluster_shape_mnk, swizzle_size=self.swizzle_size,
                raster_along_m=self.raster_along_m)
        grid = utils.StaticPersistentTileScheduler.get_grid_shape(tile_sched_params, max_active_clusters)
        return tile_sched_params, grid

    @staticmethod
    def _make_tma_atoms_and_tensors(tensor, smem_layout_staged, smem_tile):
        smem_layout = cute.slice_(smem_layout_staged, (None, None, 0))
        return cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(), tensor, smem_layout, smem_tile, num_multicast=1)
