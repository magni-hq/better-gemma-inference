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

# Modified for Gemma 4 12B (fused prefill MLP activation): derived from NVIDIA/cutlass v4.8.0
# examples/python/CuTeDSL/cute/blackwell_geforce/kernel/dense_gemm/dense_gemm.py via kernels/cute_gemm/fused_gemm.py
# (the served kernel, D-136). This file is the mainloop-tuning variant: same operands, tiles, k-order and fused
# GELU_tanh*mul epilogue, so outputs are bit-identical to fused_gemm.py; only the instruction schedule differs.

"""Fused gate_up GEMM + GELU_tanh*mul on sm_120, mainloop-tuned variant of ``fused_gemm.Sm120FusedMlpKernel``.

    O[m, j] = GELU_tanh(A[m] . B[2j]) * (A[m] . B[2j+1])     (operands and layouts as in fused_gemm.py)

Knobs (``release_fence=True, sched="base"`` reproduces fused_gemm.py's schedule exactly):
  * ``release_fence``: the example's ``fence.proxy.async`` before every consumer release. The consumers only READ the
    stage (ldmatrix), and an mbarrier arrive already orders those reads before the producer's next TMA write (CUTLASS's
    sm90 pipelines release without a proxy fence).
  * ``sched="split"``: at the last k-block of each k-tile, release the stage, issue the first half of that k-block's
    MMAs, THEN wait for the next stage and issue its first ldmatrix, then the second half of the MMAs. The tensor pipe
    keeps queued work while the warp tests the barrier and while the next fragments load (``"base"`` waits before
    issuing any of the k-block's MMAs, so every k-tile boundary can drain the pipe).
  * ``k_unroll``: unroll factor of the dynamic k-tile loop.
  * ``vec_store`` ("ptr" | "assume" | "cs" | "ef"): permute the tiled MMA's N so each thread owns 8 consecutive
    outputs, store them as one 16 B vector (cs / ef add streaming / L2 evict-first hints). Needs O's row stride % 8 == 0
    and a 16 B aligned base. Use with a 64-column warp tile (t256x128 default atoms, or t128x256 atom 2x4).
  * ``fast_div``: branch-free division (``_DIV_ASM``) with an exact-range check and an exact redo of out-of-range
    groups: bit-identical to ``n / d`` but without the per-element FCHK branch that serialises the epilogue.
    ``batch_epi``: one range check per tile (whole epilogue in one basic block). ``tail_opt``: extra tweaks (slower).
  * ``occupancy=2`` (4 MMA warps per CTA, two CTAs per SM): measured slower (128x128 tiles).
  * ``cluster_n=2`` (A multicast across a 1x2 cluster): DEADLOCKED on the first call (pipeline arrive counts / remote
    release not right yet); the constructor now rejects it (the plumbing stays for a later fix).
  * ``epilogue`` / ``diag``: timing-only diagnostics ("store_gate", "none", "alias", diag "nostore" / "nomath").

Results (kernels/fused_mlp_pp_bench.py, RTX PRO 6000, 2026-11-26): the gap to cuBLAS was the epilogue, not the
mainloop (with no epilogue the kernel runs 425-435 TFLOPS, above cuBLAS's 415-420). Best bit-identical variants,
``t256x128x64 vec_store="ptr" fast_div batch_epi`` (M multiple of 256) and ``t128x256x64 atom (2,4,1)`` (same knobs),
are 1.025-1.029x the served kernel hot at M = 4096 / 8704 (1.024x at 7234 with the 128-row tile): under the 3 % bar,
served behind G4_FUSED_MLP_PP=1 (src/g4bench/patches/fused_mlp.py) at M >= 3072.
"""

import torch  # noqa: F401  (callers pass torch tensors through cutlass.cute.runtime.from_dlpack)

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.pipeline as pipeline
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass._mlir.dialects import llvm

# 16 B global store with an L2 streaming / evict-first hint (the output is written once and never re-read by this
# kernel, so it should not evict the A / B tiles the TMA loads keep re-reading from L2).
_ST_ASM = {
    "cs": "st.global.cs.v4.b32 [$0], {$1, $2, $3, $4};",
    "ef": "{ .reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
          "st.global.L2::cache_hint.v4.b32 [$0], {$1, $2, $3, $4}, pol; }",
}


# Branch-free fp32 division n / d: the same reciprocal + 2-FMA-correction sequence as the fast path of the compiler's
# IEEE div.rn.f32 (correctly rounded whenever no operand / intermediate leaves the normal range). The compiler's own
# division adds an FCHK range test + a branch to a slow-path call per element, which splits the epilogue into one
# basic block per output and serialises the exp -> rcp -> fma latency chains. Callers range-check with _DIV_OK and
# redo the (rare) out-of-range groups with the exact division, so results are bit-identical to ``n / d``.
_DIV_ASM = ("{ .reg .f32 r, e, y, q, nd; neg.f32 nd, $2; rcp.approx.ftz.f32 r, $2; fma.rn.f32 e, nd, r, 0f3F800000; "
            "fma.rn.f32 y, r, e, r; mul.rn.f32 q, $1, y; fma.rn.f32 e, nd, q, $1; fma.rn.f32 $0, y, e, q; }")
# 1 iff 1 <= d < 2^64 and 2^-60 < |n| < 2^64 (NaN -> 0): the fast path above is exact there.
_DIV_OK = ("{ .reg .f32 an; .reg .pred p, q; abs.f32 an, $1; setp.lt.f32 p, $2, 0f5F800000; "
           "setp.ge.and.f32 p, $2, 0f3F800000, p; setp.lt.and.f32 p, an, 0f5F800000, p; "
           "setp.gt.and.f32 p, an, 0f21800000, p; selp.u32 $0, 1, 0, p; }")


def _fast_div(n, d):
    from cutlass._mlir import ir
    res = llvm.inline_asm(ir.F32Type.get(), [n.ir_value(), d.ir_value()], _DIV_ASM, "=f,f,f",
                          has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)
    return cutlass.Float32(res)


def _div_ok(n, d):
    from cutlass._mlir import ir
    res = llvm.inline_asm(ir.IntegerType.get_signless(32), [n.ir_value(), d.ir_value()], _DIV_OK, "=r,f,f",
                          has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)
    return cutlass.Int32(res)


# BF16 rounding of a (gate, up) pair with one cvt.rn.bf16x2 (same RN rounding as two scalar conversions), then the
# two halves back to fp32 by bit placement.
_PACK = "cvt.rn.bf16x2.f32 $0, $2, $1;"          # $0 = {hi: up, lo: gate}
_LO_F32 = "{ .reg .b32 t; shl.b32 t, $1, 16; mov.b32 $0, t; }"
_HI_F32 = "{ .reg .b32 t; and.b32 t, $1, 0xffff0000; mov.b32 $0, t; }"


def _round_pair(g, u):
    from cutlass._mlir import ir
    i32 = ir.IntegerType.get_signless(32)
    f32 = ir.F32Type.get()
    kw = dict(has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)
    p = llvm.inline_asm(i32, [g.ir_value(), u.ir_value()], _PACK, "=r,f,f", **kw)
    g2 = llvm.inline_asm(f32, [p], _LO_F32, "=f,r", **kw)
    u2 = llvm.inline_asm(f32, [p], _HI_F32, "=f,r", **kw)
    return cutlass.Float32(g2), cutlass.Float32(u2)


def _asm_f32(asm, *args):
    from cutlass._mlir import ir
    res = llvm.inline_asm(ir.F32Type.get(), [a.ir_value() for a in args], asm, "=f" + ",f" * len(args),
                          has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)
    return cutlass.Float32(res)


_MAX = "max.f32 $0, $1, $2;"
_MAX_ABS = "{ .reg .f32 a; abs.f32 a, $2; max.f32 $0, $1, a; }"
_MIN_ABS = "{ .reg .f32 a; abs.f32 a, $2; min.f32 $0, $1, a; }"
# 1 iff den_max < 2^64 and 2^-60 < min|n| and max|n| < 2^64 (every quotient of the tile in the exact range)
_TILE_OK = ("{ .reg .pred p; setp.lt.f32 p, $1, 0f5F800000; setp.gt.and.f32 p, $2, 0f21800000, p; "
            "setp.lt.and.f32 p, $3, 0f5F800000, p; selp.u32 $0, 1, 0, p; }")


def _tile_ok(den_max, an_min, an_max):
    from cutlass._mlir import ir
    res = llvm.inline_asm(ir.IntegerType.get_signless(32), [den_max.ir_value(), an_min.ir_value(), an_max.ir_value()],
                          _TILE_OK, "=r,f,f,f", has_side_effects=False, is_align_stack=False,
                          asm_dialect=llvm.AsmDialect.AD_ATT)
    return cutlass.Int32(res)


def _st_global_v4(kind, addr, w0, w1, w2, w3):
    llvm.inline_asm(None, [addr.ir_value(), w0.ir_value(), w1.ir_value(), w2.ir_value(), w3.ir_value()],
                    _ST_ASM[kind], "l,r,r,r,r", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT)


def _rank_up(t, n):
    """View of ``t`` with ``n`` trailing size-1 modes (cute.gemm wants (V, M) x (V, N) -> (V, M, N) operands)."""
    lay = t.layout
    for _ in range(n):   # trace-time Python loop
        lay = cute.append(lay, cute.make_layout(1))
    return cute.make_tensor(t.iterator, lay)


def interleave(w):
    """[2I, K] (gate rows, then up rows) -> [2I, K] with row 2j = gate j, row 2j+1 = up j (a copy)."""
    two_i, k = w.shape
    return w.view(2, two_i // 2, k).transpose(0, 1).reshape(two_i, k).contiguous()


class Sm120FusedMlpPPKernel:
    def __init__(self, acc_dtype, tile_shape_mnk, round_inputs=True, max_ab_stage=8, atom_layout=(4, 2, 1),
                 raster_along_m=True, swizzle_size=1, epilogue="gelu", release_fence=False, sched="split",
                 k_unroll=1, vec_store=None, fast_div=False, batch_epi=False, occupancy=1, diag=None,
                 tail_opt=False, cluster_n=1):
        """Defaults = the served kernel (D-136). Tuning knobs (kernels/fused_mlp_tile_sweep.py): ``max_ab_stage`` caps
        the A/B pipeline depth (smem-limited), ``atom_layout`` the 8 MMA warps' (M, N, 1) arrangement,
        ``raster_along_m`` / ``swizzle_size`` the persistent scheduler's tile order (passed only when not default).
        ``epilogue="store_gate"`` is a timing-only diagnostic (writes BF16(gate), no activation)."""
        self.acc_dtype = acc_dtype
        # cluster_n = 2: CTA pairs on adjacent N tiles (same M tile) share A through TMA multicast (each loads half the
        # A tile for both), cutting the L2 -> SM bytes per CTA by 1/3 at 256x128.
        if cluster_n != 1:   # the 1x2 multicast pipeline deadlocks on the first call (2026-11-26): disabled
            raise NotImplementedError("cluster_n=2 deadlocks (A multicast pipeline); only cluster_n=1 is supported")
        self.cluster_shape_mnk = (1, int(cluster_n), 1)
        self.tile_shape_mnk = tuple(tile_shape_mnk)
        assert self.tile_shape_mnk[1] % 2 == 0
        self.round_inputs = round_inputs
        self.max_ab_stage = max_ab_stage
        self.raster_along_m = bool(raster_along_m)
        self.swizzle_size = int(swizzle_size)
        assert epilogue in ("gelu", "store_gate", "none", "alias")
        self.epilogue = epilogue
        self.release_fence = bool(release_fence)
        assert sched in ("base", "split")
        self.sched = sched
        self.k_unroll = int(k_unroll)
        assert vec_store in (None, "ptr", "assume", "cs", "ef")
        self.vec_store = vec_store
        self.fast_div = bool(fast_div)
        self.batch_epi = bool(batch_epi)
        assert diag in (None, "nostore", "nomath")   # timing-only diagnostics of the batched epilogue
        self.diag = diag
        # tail_opt (batched epilogue only): last k-block's MMAs issued row-block by row-block so the epilogue of the
        # first rows can start while the rest drain; paired BF16 rounding; one uniform full-tile store branch.
        self.tail_opt = bool(tail_opt)
        assert not self.fast_div or vec_store is not None, "fast_div is implemented in the vec_store epilogue"
        self.tiled_mma = None
        self.num_mcast_ctas_a = None
        self.num_mcast_ctas_b = None
        self.is_a_mcast = False
        self.is_b_mcast = False

        # occupancy 2: two persistent CTAs per SM (4 MMA warps each), so one CTA's epilogue overlaps the other's
        # mainloop; each CTA gets half the shared memory and registers.
        self.occupancy = int(occupancy)
        assert self.occupancy in (1, 2)
        self.atom_layout = tuple(atom_layout)
        assert self.atom_layout[0] * self.atom_layout[1] * self.atom_layout[2] == (8 if self.occupancy == 1 else 4)
        self.num_mma_warps = (
            self.atom_layout[0] * self.atom_layout[1] * self.atom_layout[2]
        )
        self.num_threads_per_warp = 32
        self.threads_per_cta = (
            self.num_mma_warps + 4  # 1 warp for DMA
        ) * self.num_threads_per_warp
        self.smem_capacity = cutlass.memory.get_smem_capacity_in_bytes()

        self.ab_stage = None
        self.a_smem_layout_staged = None
        self.b_smem_layout_staged = None
        self.shared_storage = None
        self.buffer_align_bytes = 1024
        self.load_register_requirement = 40
        self.mma_register_requirement = 232 if self.occupancy == 1 else 216

    def _setup_attributes(self):
        self.mma_inst_mnk = (16, 8, 16)
        op = cute.nvgpu.warp.MmaF16BF16Op(
            self.a_dtype,
            self.acc_dtype,
            self.mma_inst_mnk,
        )
        tC = cute.make_layout(self.atom_layout)
        permutation_mnk = (
            self.atom_layout[0] * self.mma_inst_mnk[0],
            self.atom_layout[1] * self.mma_inst_mnk[1] * 2,
            self.atom_layout[2] * self.mma_inst_mnk[2],
        )
        if self.vec_store is not None:
            # N permutation so that each thread's accumulator columns cover 8 CONSECUTIVE outputs (16 interleaved
            # gate/up columns) per run: MMA-space column i = e + 2t + 8w + 16r (e: gate/up, t: lane % 4, w: N-warp,
            # r: repetition) goes to e + 2*(r % 8) + 16t + 64w + 64*WN*(r // 8). Same products and k-order per
            # output element (bit-identical), but the epilogue can store 16 B per thread instead of 2 B.
            wn = self.atom_layout[1]
            bn = self.tile_shape_mnk[1]
            reps = bn // (8 * wn)
            assert reps % 8 == 0, "vec_store needs >= 8 N repetitions per warp"
            perm_n = cute.make_layout((2, 4, wn, 8, reps // 8), stride=(1, 16, 64, 2, 64 * wn))
            permutation_mnk = (permutation_mnk[0], perm_n, permutation_mnk[2])
        self.tiled_mma = cute.make_tiled_mma(
            op,
            tC,
            permutation_mnk=permutation_mnk,
        )

        self.cta_layout_mnk = cute.make_layout(self.cluster_shape_mnk)
        self.num_mcast_ctas_a = self.cluster_shape_mnk[1]
        self.num_mcast_ctas_b = self.cluster_shape_mnk[0]
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1

        # No epilogue staging: all shared memory (minus barriers) goes to A/B stages.
        bm, bn, bk = self.tile_shape_mnk
        ab_bytes = (bm * bk * self.a_dtype.width + bn * bk * self.b_dtype.width) // 8
        budget = (self.smem_capacity - 1024 - 1024 if self.occupancy == 1
                  else self.smem_capacity // 2 - 1024 - 64)   # A/B 1024-aligned first, barriers last
        self.ab_stage = min(budget // ab_bytes, self.max_ab_stage)
        print(f"Computed pipeline stages: ab_stage={self.ab_stage}, epi_stage=0")
        if self.ab_stage < 2:
            raise ValueError("not enough shared memory for 2 A/B stages")

        self.a_smem_layout_staged = sm90_utils.make_smem_layout_a(
            self.a_layout, self.tile_shape_mnk, self.a_dtype, self.ab_stage)
        self.b_smem_layout_staged = sm90_utils.make_smem_layout_b(
            self.b_layout, self.tile_shape_mnk, self.b_dtype, self.ab_stage)

    @cute.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        o: cute.Tensor,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        """a (M, K, L) K-major, b (2I, K, L) K-major interleaved gate/up rows, o (M, I, L) N-major."""
        self.a_dtype = a.element_type
        self.b_dtype = b.element_type
        self.c_dtype = o.element_type
        self.a_layout = cutlass.tensor_utils.LayoutEnum.from_tensor(a)
        self.b_layout = cutlass.tensor_utils.LayoutEnum.from_tensor(b)
        if cutlass.const_expr(self.a_dtype != self.b_dtype or self.a_dtype.width != 16):
            raise TypeError("a and b must both be 16-bit and of one dtype")

        self._setup_attributes()
        if cutlass.const_expr(self.vec_store == "assume"):
            # row stride of O is a multiple of 8 elements (I = 15360; checked by the caller): 16 B row alignment
            o = cute.make_tensor(o.iterator, cute.make_layout(
                o.shape, stride=(cute.assume(o.stride[0], divby=8), o.stride[1], cute.assume(o.stride[2], divby=8))))

        tma_atom_a, tma_tensor_a = self._make_tma_atoms_and_tensors(
            a,
            self.a_smem_layout_staged,
            (self.tile_shape_mnk[0], self.tile_shape_mnk[2]),
            self.num_mcast_ctas_a,
        )
        tma_atom_b, tma_tensor_b = self._make_tma_atoms_and_tensors(
            b,
            self.b_smem_layout_staged,
            (self.tile_shape_mnk[1], self.tile_shape_mnk[2]),
            self.num_mcast_ctas_b,
        )

        # Output tiles (BM, BN/2) of O are in 1:1 correspondence with (BM, BN) tiles of the interleaved product.
        tile_sched_params, grid = self._compute_grid(
            o,
            (self.tile_shape_mnk[0], self.tile_shape_mnk[1] // 2, self.tile_shape_mnk[2]),
            max_active_clusters * self.occupancy // cute.size(self.cluster_shape_mnk),
        )

        @cute.struct
        class SharedStorage:
            sA: cute.struct.Align[
                cute.struct.MemRange[
                    self.a_dtype, cute.cosize(self.a_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[
                    self.b_dtype, cute.cosize(self.b_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]
            mainloop_pipeline_array_ptr: cute.struct.MemRange[
                cutlass.Int64, self.ab_stage * 2
            ]

        self.shared_storage = SharedStorage

        self.kernel(
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            o,
            self.tiled_mma,
            self.cta_layout_mnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            tile_sched_params,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=list(self.cluster_shape_mnk),
            stream=stream,
            min_blocks_per_mp=self.occupancy,
        )
        return

    #  GPU device kernel
    @cute.kernel
    def kernel(
        self,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        mO_mnl: cute.Tensor,
        tiled_mma: cute.TiledMma,
        cta_layout_mnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        tile_sched_params: utils.PersistentTileSchedulerParams,
    ):
        """Persistent fused GEMM: mainloop as the example, fused GELU_tanh*mul register->global epilogue."""

        # ///////////////////////////////////////////////////////////////////////////////
        #  Get cta/warp/thread idx
        # ///////////////////////////////////////////////////////////////////////////////
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)
        # bidx, bidy, bidz = cute.arch.block_idx()
        # bdimx, bdimy, bdimz = cute.arch.grid_dim()

        # /////////////////////////////////////////////////////////////////////////////
        #  Prefetch Tma desc
        # /////////////////////////////////////////////////////////////////////////////
        if warp_idx == 0:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_a)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_b)

        cta_rank_in_cluster = cute.arch.make_warp_uniform(
            cute.arch.block_idx_in_cluster()
        )
        cluster_coord_mnk = cta_layout_mnk.get_flat_coord(cta_rank_in_cluster)

        # ///////////////////////////////////////////////////////////////////////////////
        # Get mcast mask
        # ///////////////////////////////////////////////////////////////////////////////
        a_mcast_mask = cute.make_layout_image_mask(
            cta_layout_mnk, cluster_coord_mnk, mode=1
        )
        b_mcast_mask = cute.make_layout_image_mask(
            cta_layout_mnk, cluster_coord_mnk, mode=0
        )

        a_mcast_mask = a_mcast_mask if self.is_a_mcast else 0
        b_mcast_mask = b_mcast_mask if self.is_b_mcast else 0
        a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, 0))
        b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, 0))
        tma_copy_bytes = cute.size_in_bytes(
            self.a_dtype, a_smem_layout
        ) + cute.size_in_bytes(self.b_dtype, b_smem_layout)

        # /////////////////////////////////////////////////////////////////////////////
        #  Alloc and init AB full/empty + ACC full mbar (pipeline)
        # /////////////////////////////////////////////////////////////////////////////
        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        # mbar arrays
        mainloop_pipeline_array_ptr = storage.mainloop_pipeline_array_ptr.data_ptr()

        # Threads/warps participating in this pipeline
        mainloop_pipeline_producer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread
        )
        mainloop_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Warp,
            self.num_mma_warps * (self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1),
        )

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

        #  Cluster arrive after barrier init
        if cute.size(self.cluster_shape_mnk) > 1:
            cute.arch.cluster_arrive_relaxed()

        # ///////////////////////////////////////////////////////////////////////////////
        #  Generate smem tensor A/B
        # ///////////////////////////////////////////////////////////////////////////////
        sA = storage.sA.get_tensor(
            a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner
        )
        sB = storage.sB.get_tensor(
            b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner
        )

        # ///////////////////////////////////////////////////////////////////////////////
        #  Local_tile partition global tensors
        # ///////////////////////////////////////////////////////////////////////////////
        # (bM, bK, loopM, loopK, loopL)
        gA_mkl = cute.local_tile(
            mA_mkl,
            cute.slice_(self.tile_shape_mnk, (None, 0, None)),
            (None, None, None),
        )
        # (bN, bK, loopN, loopK, loopL)
        gB_nkl = cute.local_tile(
            mB_nkl,
            cute.slice_(self.tile_shape_mnk, (0, None, None)),
            (None, None, None),
        )
        # (bM, bN/2, loopM, loopN, loopL): output tiles
        gO_mnl = cute.local_tile(
            mO_mnl,
            (self.tile_shape_mnk[0], self.tile_shape_mnk[1] // 2),
            (None, None, None),
        )

        # //////////////////////////////////////////////////////////////////////////////
        #  Partition global tensor for TiledMMA_A/B/C
        # //////////////////////////////////////////////////////////////////////////////
        thr_mma = tiled_mma.get_slice(tidx)

        # //////////////////////////////////////////////////////////////////////////////
        #  Partition shared tensor for TMA load A/B
        # //////////////////////////////////////////////////////////////////////////////
        #  TMA load A partition_S/D
        a_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (0, None, 0)).shape)
        a_cta_crd = cluster_coord_mnk[1]
        tAsA, tAgA = cute.nvgpu.cpasync.tma_partition(
            tma_atom_a,
            a_cta_crd,
            a_cta_layout,
            cute.group_modes(sA, 0, 2),
            cute.group_modes(gA_mkl, 0, 2),
        )

        # TMA load B partition_S/D
        b_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (None, 0, 0)).shape)
        b_cta_crd = cluster_coord_mnk[0]
        tBsB, tBgB = cute.nvgpu.cpasync.tma_partition(
            tma_atom_b,
            b_cta_crd,
            b_cta_layout,
            cute.group_modes(sB, 0, 2),
            cute.group_modes(gB_nkl, 0, 2),
        )

        #  Make frangments
        tCsA = thr_mma.partition_A(sA)
        tCsB = thr_mma.partition_B(sB)
        tCrA = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])
        tCrB = tiled_mma.make_fragment_B(tCsB[None, None, None, 0])

        # (m, n) tile coordinates of every accumulator element of this thread
        cC = cute.make_identity_tensor((self.tile_shape_mnk[0], self.tile_shape_mnk[1]))
        tCcC = thr_mma.partition_C(cC)
        acc_shape = tCcC.shape[:3]
        accumulators = cute.make_rmem_tensor(acc_shape, self.acc_dtype)

        # cluster wait for barrier init
        if cute.size(self.cluster_shape_mnk) > 1:
            cute.arch.cluster_wait()
        else:
            pipeline.sync(barrier_id=1)

        k_tile_cnt = cute.size(gA_mkl, mode=[3])

        # Create the tile scheduler
        tile_sched = utils.StaticPersistentTileScheduler.create(
            tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
        )
        work_tile = tile_sched.initial_work_tile_info()

        # Create the pipeline states for producer and consumer
        mainloop_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.ab_stage
        )
        mainloop_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.ab_stage
        )

        # MMA warp group
        if warp_idx < self.num_mma_warps:
            cute.arch.setmaxregister_increase(self.mma_register_requirement)

            num_k_blocks = cute.size(tCrA, mode=[2])
            mma_m = cute.size(accumulators, mode=[1])
            mma_n = cute.size(accumulators, mode=[2])
            n_half = mma_n // 2

            # ///////////////////////////////////////////////////////////////////////////////
            # Copy Atom A/B retiling for TMA load A/B
            # ///////////////////////////////////////////////////////////////////////////////
            atom_copy_ldmatrix_A = cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(self.a_layout.is_m_major_a(), 4),
                self.a_dtype,
            )
            atom_copy_ldmatrix_B = cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(self.b_layout.is_n_major_b(), 4),
                self.b_dtype,
            )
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
                gO_slice = gO_mnl[(None, None, *tile_coord_mnl)]
                if cutlass.const_expr(self.epilogue == "alias"):
                    gO_slice = gO_mnl[(None, None, 0, tile_coord_mnl[1], tile_coord_mnl[2])]
                # Clear the accumulator
                accumulators.fill(0.0)

                # /////////////////////////////////////////////////////////////////////////////
                #  Pipelined MAINLOOP
                # /////////////////////////////////////////////////////////////////////////////

                mainloop_consumer_state.reset_count()

                peek_ab_full_status = cutlass.Boolean(1)
                if mainloop_consumer_state.count < k_tile_cnt:
                    peek_ab_full_status = mainloop_pipeline.consumer_try_wait(
                        mainloop_consumer_state
                    )

                #  Wait for TMA copies to complete
                mainloop_pipeline.consumer_wait(
                    mainloop_consumer_state, peek_ab_full_status
                )
                # tCsA_p: (MMA, (4, MMA_M / 4), MMA_K), tCsA_p: (MMA, (4, MMA_N / 4), MMA_K)
                tCsA_p = tCsA_copy_view[None, None, None, mainloop_consumer_state.index]
                tCsB_p = tCsB_copy_view[None, None, None, mainloop_consumer_state.index]
                cute.copy(
                    smem_tiled_copy_A,
                    tCsA_p[None, None, 0],
                    tCrA_copy_view[None, None, 0],
                )
                cute.copy(
                    smem_tiled_copy_B,
                    tCsB_p[None, None, 0],
                    tCrB_copy_view[None, None, 0],
                )

                for k_tile in range(0, k_tile_cnt - 1, 1, unroll=self.k_unroll):
                    # unroll the loop
                    for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                        k_block_next = (
                            0 if k_block_idx + 1 == num_k_blocks else k_block_idx + 1
                        )

                        if cutlass.const_expr(self.sched == "split" and k_block_idx == num_k_blocks - 1):
                            # this k-block's fragments are in registers: free the stage, keep the tensor pipe busy
                            # with half the k-block while the barrier test and the next ldmatrix are in flight
                            if cutlass.const_expr(self.release_fence):
                                cute.arch.fence_view_async_shared()
                            mainloop_pipeline.consumer_release(mainloop_consumer_state)
                            mainloop_consumer_state.advance()
                            for n_i in cutlass.range_constexpr(n_half):
                                for m_i in cutlass.range_constexpr(mma_m):
                                    acc_mn = _rank_up(accumulators[(None, m_i, n_i)], 2)
                                    cute.gemm(
                                        tiled_mma,
                                        acc_mn,
                                        _rank_up(tCrA[(None, m_i, k_block_idx)], 1),
                                        _rank_up(tCrB[(None, n_i, k_block_idx)], 1),
                                        acc_mn,
                                    )
                            peek_ab_full_status = mainloop_pipeline.consumer_try_wait(
                                mainloop_consumer_state
                            )
                            tCsA_p = tCsA_copy_view[
                                None, None, None, mainloop_consumer_state.index
                            ]
                            tCsB_p = tCsB_copy_view[
                                None, None, None, mainloop_consumer_state.index
                            ]
                            mainloop_pipeline.consumer_wait(
                                mainloop_consumer_state, peek_ab_full_status
                            )
                            cute.copy(
                                smem_tiled_copy_A,
                                tCsA_p[None, None, k_block_next],
                                tCrA_copy_view[None, None, k_block_next],
                            )
                            cute.copy(
                                smem_tiled_copy_B,
                                tCsB_p[None, None, k_block_next],
                                tCrB_copy_view[None, None, k_block_next],
                            )
                            for n_i in cutlass.range_constexpr(n_half, mma_n):
                                for m_i in cutlass.range_constexpr(mma_m):
                                    acc_mn = _rank_up(accumulators[(None, m_i, n_i)], 2)
                                    cute.gemm(
                                        tiled_mma,
                                        acc_mn,
                                        _rank_up(tCrA[(None, m_i, k_block_idx)], 1),
                                        _rank_up(tCrB[(None, n_i, k_block_idx)], 1),
                                        acc_mn,
                                    )
                        else:
                            if k_block_idx == num_k_blocks - 1:
                                if cutlass.const_expr(self.release_fence):
                                    cute.arch.fence_view_async_shared()
                                mainloop_pipeline.consumer_release(mainloop_consumer_state)
                                mainloop_consumer_state.advance()

                                peek_ab_full_status = cutlass.Boolean(1)
                                peek_ab_full_status = mainloop_pipeline.consumer_try_wait(
                                    mainloop_consumer_state
                                )

                                # tCsA_p: (MMA, (4, MMA_M / 4), MMA_K), tCsA_p: (MMA, (4, MMA_N / 4), MMA_K)
                                tCsA_p = tCsA_copy_view[
                                    None, None, None, mainloop_consumer_state.index
                                ]
                                tCsB_p = tCsB_copy_view[
                                    None, None, None, mainloop_consumer_state.index
                                ]
                                mainloop_pipeline.consumer_wait(
                                    mainloop_consumer_state, peek_ab_full_status
                                )

                            # Copy data from smem to tCrA/tCrB for the next k_block
                            cute.copy(
                                smem_tiled_copy_A,
                                tCsA_p[None, None, k_block_next],
                                tCrA_copy_view[None, None, k_block_next],
                            )
                            cute.copy(
                                smem_tiled_copy_B,
                                tCsB_p[None, None, k_block_next],
                                tCrB_copy_view[None, None, k_block_next],
                            )
                            # Gemm of the current k_block
                            cute.gemm(
                                tiled_mma,
                                accumulators,
                                tCrA[None, None, k_block_idx],
                                tCrB[None, None, k_block_idx],
                                accumulators,
                            )
                # end of for loop
                # Hoist out last k_tile
                for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                    k_block_next = (
                        0 if k_block_idx + 1 == num_k_blocks else k_block_idx + 1
                    )

                    if k_block_idx == num_k_blocks - 1:
                        if cutlass.const_expr(self.release_fence):
                            cute.arch.fence_view_async_shared()
                        mainloop_pipeline.consumer_release(mainloop_consumer_state)
                        mainloop_consumer_state.advance()

                    if k_block_next > 0:
                        cute.copy(
                            smem_tiled_copy_A,
                            tCsA_p[None, None, k_block_next],
                            tCrA_copy_view[None, None, k_block_next],
                        )
                        cute.copy(
                            smem_tiled_copy_B,
                            tCsB_p[None, None, k_block_next],
                            tCrB_copy_view[None, None, k_block_next],
                        )
                    # Gemm of the current k_block
                    if cutlass.const_expr(self.tail_opt and k_block_idx == num_k_blocks - 1):
                        for m_i in cutlass.range_constexpr(mma_m):
                            for n_i in cutlass.range_constexpr(mma_n):
                                acc_mn = _rank_up(accumulators[(None, m_i, n_i)], 2)
                                cute.gemm(
                                    tiled_mma,
                                    acc_mn,
                                    _rank_up(tCrA[(None, m_i, k_block_idx)], 1),
                                    _rank_up(tCrB[(None, n_i, k_block_idx)], 1),
                                    acc_mn,
                                )
                    else:
                        cute.gemm(
                            tiled_mma,
                            accumulators,
                            tCrA[None, None, k_block_idx],
                            tCrB[None, None, k_block_idx],
                            accumulators,
                        )

                # /////////////////////////////////////////////////////////////////////////////
                #  EPILOG: O[m, j] = GELU_tanh(acc[m, 2j]) * acc[m, 2j+1], register -> global
                # /////////////////////////////////////////////////////////////////////////////
                m_rem = cute.size(mO_mnl, mode=[0]) - tile_coord_mnl[0] * self.tile_shape_mnk[0]
                if cutlass.const_expr(self.fast_div and self.batch_epi and self.epilogue in ("gelu", "alias")):
                    # whole tile in one basic block: every output's exp / rcp chain can overlap the others; one
                    # (rarely taken) exact-division redo if any quotient left the fast path's exact range
                    n_vh = cute.size(accumulators, mode=[0]) // 2
                    groups = [(mi, vh, gi) for mi in range(mma_m) for vh in range(n_vh) for gi in range(mma_n // 8)]
                    frags = [cute.make_rmem_tensor((8,), self.c_dtype) for _ in groups]
                    den_max = cutlass.Float32(1.0)
                    an_max = cutlass.Float32(0.0)
                    an_min = cutlass.Float32(1.0)
                    for q_i, (mi, vh, gi) in enumerate(groups):
                        for r in cutlass.range_constexpr(8):
                            g = accumulators[(2 * vh, mi, 8 * gi + r)]
                            u = accumulators[(2 * vh + 1, mi, 8 * gi + r)]
                            if cutlass.const_expr(self.round_inputs and self.tail_opt):
                                g, u = _round_pair(g, u)
                            elif cutlass.const_expr(self.round_inputs):
                                g = g.to(cutlass.BFloat16).to(cutlass.Float32)
                                u = u.to(cutlass.BFloat16).to(cutlass.Float32)
                            # -2 * round(C * w) == round(-2C * w) exactly (power-of-two scale): one FMUL less
                            x2 = cutlass.Float32(-1.5957691216057308) * (g + cutlass.Float32(0.044715) * g * g * g)
                            if cutlass.const_expr(self.diag == "nomath"):
                                frags[q_i][r] = g.to(self.c_dtype)
                            else:
                                num = g * u
                                den = cutlass.Float32(1.0) + cute.math.exp(x2)
                                den_max = _asm_f32(_MAX, den_max, den)
                                an_max = _asm_f32(_MAX_ABS, an_max, num)
                                an_min = _asm_f32(_MIN_ABS, an_min, num)
                                frags[q_i][r] = _fast_div(num, den).to(self.c_dtype)
                    act = cutlass.Float32(0.0)
                    if _tile_ok(den_max, an_min, an_max) == 0:
                        for q_i, (mi, vh, gi) in enumerate(groups):
                            for r in cutlass.range_constexpr(8):
                                g = accumulators[(2 * vh, mi, 8 * gi + r)]
                                u = accumulators[(2 * vh + 1, mi, 8 * gi + r)]
                                if cutlass.const_expr(self.round_inputs):
                                    g = g.to(cutlass.BFloat16).to(cutlass.Float32)
                                    u = u.to(cutlass.BFloat16).to(cutlass.Float32)
                                v = cutlass.Float32(0.7978845608028654) * (
                                    g + cutlass.Float32(0.044715) * g * g * g)
                                act = g * u / (cutlass.Float32(1.0) + cute.math.exp(cutlass.Float32(-2.0) * v))
                                frags[q_i][r] = act.to(self.c_dtype)
                    if cutlass.const_expr(self.diag == "nostore"):
                        m_rem = m_rem + cutlass.Int32(an_max != cutlass.Float32(1234.5)) * (-m_rem - 1)
                    if cutlass.const_expr(self.tail_opt):
                        if m_rem >= self.tile_shape_mnk[0]:   # full tile: no per-row guards
                            for q_i, (mi, vh, gi) in enumerate(groups):
                                crd = tCcC[(2 * vh, mi, 8 * gi)]
                                off = cute.crd2idx((crd[0], crd[1] // 2), gO_slice.layout)
                                ptr = cute.make_ptr(self.c_dtype, gO_slice.iterator.toint() + off * 2,
                                                    cute.AddressSpace.gmem, assumed_align=16)
                                cute.autovec_copy(frags[q_i], cute.make_tensor(ptr, cute.make_layout(8)))
                        else:
                            for q_i, (mi, vh, gi) in enumerate(groups):
                                crd = tCcC[(2 * vh, mi, 8 * gi)]
                                if crd[0] < m_rem:
                                    off = cute.crd2idx((crd[0], crd[1] // 2), gO_slice.layout)
                                    ptr = cute.make_ptr(self.c_dtype, gO_slice.iterator.toint() + off * 2,
                                                        cute.AddressSpace.gmem, assumed_align=16)
                                    cute.autovec_copy(frags[q_i], cute.make_tensor(ptr, cute.make_layout(8)))
                    else:
                        for q_i, (mi, vh, gi) in enumerate(groups):
                            crd = tCcC[(2 * vh, mi, 8 * gi)]
                            if crd[0] < m_rem:
                                off = cute.crd2idx((crd[0], crd[1] // 2), gO_slice.layout)
                                ptr = cute.make_ptr(self.c_dtype, gO_slice.iterator.toint() + off * 2,
                                                    cute.AddressSpace.gmem, assumed_align=16)
                                cute.autovec_copy(frags[q_i], cute.make_tensor(ptr, cute.make_layout(8)))
                elif cutlass.const_expr(self.vec_store is not None and self.epilogue in ("gelu", "alias")):
                    for mi in cutlass.range_constexpr(mma_m):
                        for vh in cutlass.range_constexpr(cute.size(accumulators, mode=[0]) // 2):
                            for gi in cutlass.range_constexpr(mma_n // 8):
                                crd = tCcC[(2 * vh, mi, 8 * gi)]
                                frag = cute.make_rmem_tensor((8,), self.c_dtype)
                                n_ok = cutlass.Int32(0)
                                for r in cutlass.range_constexpr(8):
                                    g = accumulators[(2 * vh, mi, 8 * gi + r)]
                                    u = accumulators[(2 * vh + 1, mi, 8 * gi + r)]
                                    if cutlass.const_expr(self.round_inputs):
                                        g = g.to(cutlass.BFloat16).to(cutlass.Float32)
                                        u = u.to(cutlass.BFloat16).to(cutlass.Float32)
                                    v = cutlass.Float32(0.7978845608028654) * (
                                        g + cutlass.Float32(0.044715) * g * g * g)
                                    if cutlass.const_expr(self.fast_div):
                                        num = g * u
                                        den = cutlass.Float32(1.0) + cute.math.exp(cutlass.Float32(-2.0) * v)
                                        n_ok = n_ok + _div_ok(num, den)
                                        frag[r] = _fast_div(num, den).to(self.c_dtype)
                                    else:
                                        act = g * u / (cutlass.Float32(1.0) + cute.math.exp(cutlass.Float32(-2.0) * v))
                                        frag[r] = act.to(self.c_dtype)
                                if cutlass.const_expr(self.fast_div):
                                    act = cutlass.Float32(0.0)   # defined on both paths of the dynamic if
                                    if n_ok != 8:   # rare: some quotient outside the fast path's exact range
                                        for r in cutlass.range_constexpr(8):
                                            g = accumulators[(2 * vh, mi, 8 * gi + r)]
                                            u = accumulators[(2 * vh + 1, mi, 8 * gi + r)]
                                            if cutlass.const_expr(self.round_inputs):
                                                g = g.to(cutlass.BFloat16).to(cutlass.Float32)
                                                u = u.to(cutlass.BFloat16).to(cutlass.Float32)
                                            v = cutlass.Float32(0.7978845608028654) * (
                                                g + cutlass.Float32(0.044715) * g * g * g)
                                            act = g * u / (cutlass.Float32(1.0) + cute.math.exp(
                                                cutlass.Float32(-2.0) * v))
                                            frag[r] = act.to(self.c_dtype)
                                if crd[0] < m_rem:
                                    if cutlass.const_expr(self.vec_store == "assume"):
                                        dst = cute.local_tile(gO_slice, (1, 8), (crd[0], crd[1] // 16))
                                        cute.autovec_copy(frag, dst[(0, None)])
                                    elif cutlass.const_expr(self.vec_store in ("cs", "ef")):
                                        off = cute.crd2idx((crd[0], crd[1] // 2), gO_slice.layout)
                                        addr = gO_slice.iterator.toint() + cutlass.Int64(off) * 2
                                        f32 = cute.recast_tensor(frag, cutlass.Int32)
                                        _st_global_v4(self.vec_store, cutlass.Int64(addr), f32[0], f32[1], f32[2],
                                                      f32[3])
                                    else:
                                        off = cute.crd2idx((crd[0], crd[1] // 2), gO_slice.layout)
                                        ptr = cute.make_ptr(self.c_dtype, gO_slice.iterator.toint() + off * 2,
                                                            cute.AddressSpace.gmem, assumed_align=16)
                                        cute.autovec_copy(frag, cute.make_tensor(ptr, cute.make_layout(8)))
                else:
                    for mi in cutlass.range_constexpr(cute.size(accumulators, mode=[1])):
                        for ni in cutlass.range_constexpr(cute.size(accumulators, mode=[2])):
                            for vh in cutlass.range_constexpr(cute.size(accumulators, mode=[0]) // 2):
                                crd = tCcC[(2 * vh, mi, ni)]
                                g = accumulators[(2 * vh, mi, ni)]
                                u = accumulators[(2 * vh + 1, mi, ni)]
                                if cutlass.const_expr(self.epilogue == "store_gate"):
                                    if crd[0] < m_rem:
                                        gO_slice[(crd[0], crd[1] // 2)] = g.to(self.c_dtype)
                                elif cutlass.const_expr(self.epilogue == "none"):
                                    # timing-only: the accumulators stay live but (almost) nothing is stored
                                    if g == cutlass.Float32(1234.5):
                                        gO_slice[(crd[0], crd[1] // 2)] = u.to(self.c_dtype)
                                else:
                                    if cutlass.const_expr(self.round_inputs):
                                        g = g.to(cutlass.BFloat16).to(cutlass.Float32)
                                        u = u.to(cutlass.BFloat16).to(cutlass.Float32)
                                    v = cutlass.Float32(0.7978845608028654) * (
                                        g + cutlass.Float32(0.044715) * g * g * g)
                                    act = g * u / (cutlass.Float32(1.0) + cute.math.exp(cutlass.Float32(-2.0) * v))
                                    if crd[0] < m_rem:
                                        gO_slice[(crd[0], crd[1] // 2)] = act.to(self.c_dtype)

                # Advance to the next work tile
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
                # End of for k_tile loop
            # End of while loop
        # End of MMA warp group
        # Start of DMA warp group
        elif warp_idx == self.num_mma_warps:
            cute.arch.setmaxregister_decrease(self.load_register_requirement)

            while work_tile.is_valid_tile:
                tile_coord_mnl = work_tile.tile_idx
                tAgA_mkl = tAgA[(None, tile_coord_mnl[0], None, tile_coord_mnl[2])]
                tBgB_nkl = tBgB[(None, tile_coord_mnl[1], None, tile_coord_mnl[2])]

                mainloop_producer_state.reset_count()

                for k_tile in range(0, k_tile_cnt, 1, unroll=1):
                    # /////////////////////////////////////////////////////////////////////////////
                    #  Wait for A/B buffers to be empty before loading into them
                    #  Also sets the transaction barrier for the A/B buffers
                    # /////////////////////////////////////////////////////////////////////////////
                    mainloop_pipeline.producer_acquire(mainloop_producer_state)

                    # /////////////////////////////////////////////////////////////////////////////
                    #  Slice to global/shared memref to current k_tile
                    # /////////////////////////////////////////////////////////////////////////////
                    tAgA_k = tAgA_mkl[(None, mainloop_producer_state.count)]
                    tAsA_pipe = tAsA[(None, mainloop_producer_state.index)]

                    tBgB_k = tBgB_nkl[(None, mainloop_producer_state.count)]
                    tBsB_pipe = tBsB[(None, mainloop_producer_state.index)]

                    # /////////////////////////////////////////////////////////////////////////////
                    #  TMA load A/B
                    # /////////////////////////////////////////////////////////////////////////////
                    cute.copy(
                        tma_atom_a,
                        tAgA_k,
                        tAsA_pipe,
                        tma_bar_ptr=mainloop_pipeline.producer_get_barrier(
                            mainloop_producer_state
                        ),
                        mcast_mask=a_mcast_mask,
                    )
                    cute.copy(
                        tma_atom_b,
                        tBgB_k,
                        tBsB_pipe,
                        tma_bar_ptr=mainloop_pipeline.producer_get_barrier(
                            mainloop_producer_state
                        ),
                        mcast_mask=b_mcast_mask,
                    )
                    # Mainloop pipeline's producer commit is a NOP
                    mainloop_pipeline.producer_commit(mainloop_producer_state)
                    mainloop_producer_state.advance()

                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            # end of while loop

            # Wait A/B buffer empty
            mainloop_pipeline.producer_tail(mainloop_producer_state)
        else:
            cute.arch.setmaxregister_decrease(self.load_register_requirement)
        return

    def _compute_grid(
        self,
        c: cute.Tensor,
        tile_shape_mnk: tuple[int, int, int],
        max_active_clusters: cutlass.Constexpr,
    ) -> tuple[int, int, int]:
        """Compute grid shape for the output tensor C.

        :param c: The output tensor C
        :type c: cute.Tensor
        :param tile_shape_mnk: The shape (M, N, K) of the CTA tile.
        :type tile_shape_mnk: tuple[int, int, int]

        :return: Grid shape for kernel launch.
        :rtype: tuple[int, int, int]
        """

        c_shape = cute.slice_(tile_shape_mnk, (None, None, 0))
        gc = cute.zipped_divide(c, tiler=c_shape)
        num_ctas_mnl = gc[(0, (None, None, None))].shape
        cluster_shape_mnl = self.cluster_shape_mnk
        if self.raster_along_m and self.swizzle_size == 1:
            tile_sched_params = utils.PersistentTileSchedulerParams(
                num_ctas_mnl, cluster_shape_mnl
            )
        else:  # raises TypeError on a CuTe DSL without these knobs (no silent fallback)
            tile_sched_params = utils.PersistentTileSchedulerParams(
                num_ctas_mnl, cluster_shape_mnl,
                swizzle_size=self.swizzle_size, raster_along_m=self.raster_along_m,
            )
        grid = utils.StaticPersistentTileScheduler.get_grid_shape(
            tile_sched_params, max_active_clusters
        )
        return tile_sched_params, grid

    @staticmethod
    def _make_tma_atoms_and_tensors(
        tensor: cute.Tensor,
        smem_layout_staged: cute.ComposedLayout,
        smem_tile: tuple[int, int],
        mcast_dim: int,
    ) -> tuple[cute.CopyAtom, cute.Tensor]:
        """Create TMA atoms and tensors for input tensors.

        :param tensor: Input tensor (A or B)
        :type tensor: cute.Tensor
        :param smem_layout_staged: Shared memory layout for the tensor
        :type smem_layout_staged: cute.ComposedLayout
        :param smem_tile: Shared memory tile shape
        :type smem_tile: Tuple[int, int]
        :param mcast_dim: Multicast dimension
        :type mcast_dim: int

        :return: TMA atom and tensor
        :rtype: Tuple[cute.CopyAtom, cute.Tensor]
        """
        op = (
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp()
            if mcast_dim == 1
            else cute.nvgpu.cpasync.CopyBulkTensorTileG2SMulticastOp()
        )

        smem_layout = cute.slice_(smem_layout_staged, (None, None, 0))
        tma_atom, tma_tensor = cute.nvgpu.cpasync.make_tiled_tma_atom(
            op,
            tensor,
            smem_layout,
            smem_tile,
            num_multicast=mcast_dim,
        )
        return tma_atom, tma_tensor


