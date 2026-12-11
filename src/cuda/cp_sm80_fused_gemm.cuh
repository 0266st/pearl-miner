/* Ampere SM80+ INT8 Tensor Core fused GEMM + in-register milestone XOR + BLAKE3 jackpot.
 *
 * Computes 128x128 CTAs (64 contiguous 16x16 hash tiles per CTA, CP_TILE_LAYOUT_CONTIGUOUS_16x16)
 * using mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 and 3-stage cp.async pipeline.
 * Zero C_hist global memory traffic; 48 KiB shared memory per CTA (2 CTAs/SM on sm_86).
 */
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>

#include "cp_config.h"
#include "cp_cutlass.h"
#include "cp_gpu.cuh"

namespace cp_sm80 {

constexpr int kCtaM = 128;
constexpr int kCtaN = 128;
constexpr int kCtaK = 64;
constexpr int kStages = 3;
constexpr int kThreads = 256; /* 8 warps: 4 in M x 2 in N */
constexpr int kTilesPerCta = (kCtaM / 16) * (kCtaN / 16); /* 64 */
constexpr size_t kStageBytes = static_cast<size_t>(kCtaM) * kCtaK; /* 8192 B */
constexpr size_t kSmemBytes = static_cast<size_t>(kStages) * 2 * kStageBytes; /* 49152 B */

static_assert(kCtaM == CP_CUTLASS_CTA_M && kCtaN == CP_CUTLASS_CTA_N,
              "SM80 CTA shape must match CP_CUTLASS_CTA_M/N");
static_assert(R_RANK == 2 * kCtaK, "R_RANK must be 2 * kCtaK (128)");
static_assert(K_DIM % R_RANK == 0, "K_DIM must be a multiple of R_RANK");

__device__ __forceinline__ uint32_t rotl32(uint32_t x, int s) {
    return (x << s) | (x >> (32 - s));
}

__device__ __forceinline__ bool target_ok(const uint32_t digest[8],
                                          const uint32_t bound[8]) {
    for (int w = 7; w >= 0; --w) {
        if (digest[w] < bound[w]) return true;
        if (digest[w] > bound[w]) return false;
    }
    return true;
}

__device__ __forceinline__ uint32_t smem_swizzle_offset(int row, int col16) {
    return static_cast<uint32_t>(((row << 2) | (col16 ^ ((row >> 1) & 3))) << 4);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)

__device__ __forceinline__ void cp_async_cg_16(uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :
        : "r"(smem_addr), "l"(gmem_ptr)
        : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1,
                                            uint32_t& r2, uint32_t& r3,
                                            uint32_t smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

#endif /* __CUDA_ARCH__ >= 800 */

struct Sm80JackpotArgs {
    uint32_t bound[8];
    const uint32_t* d_a_key8;
    int* d_found;
    int* d_out_t_rows;
    int* d_out_t_cols;
    int row_period0;
    int col_period0;
    int enabled;
};

template <bool StepMajor>
__global__ __launch_bounds__(kThreads, 2)
void fused_gemm_16x16_kernel(
    const int8_t* __restrict__ d_A,
    const int8_t* __restrict__ d_B,
    int full_M,
    int full_N,
    int grid_m,
    int grid_n,
    Sm80JackpotArgs jp)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    /* 2D CTA swizzle (group of 8 rows in M) for L2 reuse of B strips. */
    constexpr int kGroupM = 8;
    const int cta_linear = static_cast<int>(blockIdx.x);
    const int group_size = kGroupM * grid_n;
    const int group_id = cta_linear / group_size;
    const int first_m = group_id * kGroupM;
    const int group_rows = (first_m + kGroupM <= grid_m) ? kGroupM : (grid_m - first_m);
    const int in_group = cta_linear % group_size;
    const int cta_m = first_m + (in_group % group_rows);
    const int cta_n = in_group / group_rows;

    if (cta_m >= grid_m || cta_n >= grid_n) return;
    if (jp.enabled && jp.d_found != nullptr && *jp.d_found != 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int warp_m = warp_id & 3; /* 0..3 -> rows warp_m*32 .. +31 */
    const int warp_n = warp_id >> 2; /* 0..1 -> cols warp_n*64 .. +63 */

    extern __shared__ uint8_t smem_raw[];
    const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
    const uint32_t smem_A_base = smem_base;
    const uint32_t smem_B_base = smem_base + static_cast<uint32_t>(kStages * kStageBytes);

    /* Per-thread global load coordinates: 2 int4 loads for A and 2 int4 loads for B. */
    const int ld_r0 = tid >> 2;        /* 0..63 */
    const int ld_r1 = ld_r0 + 64;      /* 64..127 */
    const int ld_c16 = tid & 3;        /* 0..3 (16-byte chunks along K=64) */

    const uint32_t smem_wr0 = smem_swizzle_offset(ld_r0, ld_c16);
    const uint32_t smem_wr1 = smem_swizzle_offset(ld_r1, ld_c16);

    const int g_row0 = cta_m * kCtaM + ld_r0;
    const int g_row1 = cta_m * kCtaM + ld_r1;
    const int g_col0 = cta_n * kCtaN + ld_r0;
    const int g_col1 = cta_n * kCtaN + ld_r1;

    constexpr size_t stride_k = StepMajor ? static_cast<size_t>(R_RANK) : static_cast<size_t>(K_DIM);
    const size_t step_plane_A = static_cast<size_t>(full_M) * static_cast<size_t>(R_RANK);
    const size_t step_plane_B = static_cast<size_t>(full_N) * static_cast<size_t>(R_RANK);

    const int8_t* A_row0_base = d_A + static_cast<size_t>(g_row0) * stride_k + ld_c16 * 16;
    const int8_t* A_row1_base = d_A + static_cast<size_t>(g_row1) * stride_k + ld_c16 * 16;
    const int8_t* B_row0_base = d_B + static_cast<size_t>(g_col0) * stride_k + ld_c16 * 16;
    const int8_t* B_row1_base = d_B + static_cast<size_t>(g_col1) * stride_k + ld_c16 * 16;

    auto load_stage = [&](int k_tile, int stage) {
        size_t off_A, off_B;
        if constexpr (StepMajor) {
            const size_t s = static_cast<size_t>(k_tile >> 1);
            const size_t k_in = static_cast<size_t>((k_tile & 1) * kCtaK);
            off_A = s * step_plane_A + k_in;
            off_B = s * step_plane_B + k_in;
        } else {
            const size_t k_off = static_cast<size_t>(k_tile) * kCtaK;
            off_A = k_off;
            off_B = k_off;
        }
        const uint32_t st_off = static_cast<uint32_t>(stage * kStageBytes);
        cp_async_cg_16(smem_A_base + st_off + smem_wr0, A_row0_base + off_A);
        cp_async_cg_16(smem_A_base + st_off + smem_wr1, A_row1_base + off_A);
        cp_async_cg_16(smem_B_base + st_off + smem_wr0, B_row0_base + off_B);
        cp_async_cg_16(smem_B_base + st_off + smem_wr1, B_row1_base + off_B);
        cp_async_commit();
    };

    /* Accumulators: 2 (mi) x 4 (ni) tiles of 16x16, 8 int32/lane per 16x16 tile. */
    int32_t acc[2][4][8];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 8; ++r)
                acc[mi][ni][r] = 0;

    /* Distributed jackpot words across warp (4 regs/lane, 0 smem during mainloop). */
    uint32_t jp_word[4] = {0u, 0u, 0u, 0u};

    /* Precompute kk=0 ldmatrix offsets; kk=1 is identically (off ^ 32u). */
    uint32_t ldm_A_off[2];
    uint32_t ldm_B_off[4];
    {
        const int a_c16 = lane_id >> 4;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int a_row = warp_m * 32 + mi * 16 + (lane_id & 15);
            ldm_A_off[mi] = smem_swizzle_offset(a_row, a_c16);
        }
        const int b_c16 = (lane_id >> 3) & 1;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int b_row = warp_n * 64 + ni * 16 + ((lane_id >> 4) << 3) + (lane_id & 7);
            ldm_B_off[ni] = smem_swizzle_offset(b_row, b_c16);
        }
    }

    constexpr int kTotalTiles = K_DIM / kCtaK; /* 64 */
    constexpr int kMilestones = K_DIM / R_RANK; /* 32 */

    /* Prologue: prime kStages - 1 = 2 stages. */
    load_stage(0, 0);
    load_stage(1, 1);

    int smem_read = 0;
    int smem_write = kStages - 1;

    auto run_k_tile = [&](int k_tile) {
        cp_async_wait<kStages - 2>();
        __syncthreads();

        const uint32_t rd_off = static_cast<uint32_t>(smem_read * kStageBytes);
        const uint32_t a_rd_base = smem_A_base + rd_off;
        const uint32_t b_rd_base = smem_B_base + rd_off;

        const int next_tile = k_tile + (kStages - 1);
        if (next_tile < kTotalTiles) {
            load_stage(next_tile, smem_write);
        } else {
            cp_async_commit();
        }

        /* Double-buffered B fragment across ni = 0..3 to hide ldmatrix latency. */
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const uint32_t k_xor = kk ? 32u : 0u;
            uint32_t a_frag[2][4];
            uint32_t b_frag[2][4];

            ldmatrix_x4(a_frag[0][0], a_frag[0][1], a_frag[0][2], a_frag[0][3],
                        a_rd_base + (ldm_A_off[0] ^ k_xor));
            ldmatrix_x4(a_frag[1][0], a_frag[1][1], a_frag[1][2], a_frag[1][3],
                        a_rd_base + (ldm_A_off[1] ^ k_xor));
            ldmatrix_x4(b_frag[0][0], b_frag[0][1], b_frag[0][2], b_frag[0][3],
                        b_rd_base + (ldm_B_off[0] ^ k_xor));

            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int cur = ni & 1;
                const int nxt = cur ^ 1;
                if (ni < 3) {
                    ldmatrix_x4(b_frag[nxt][0], b_frag[nxt][1],
                                b_frag[nxt][2], b_frag[nxt][3],
                                b_rd_base + (ldm_B_off[ni + 1] ^ k_xor));
                }

                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_m16n8k32_s8(acc[mi][ni][0], acc[mi][ni][1],
                                    acc[mi][ni][2], acc[mi][ni][3],
                                    a_frag[mi][0], a_frag[mi][1],
                                    a_frag[mi][2], a_frag[mi][3],
                                    b_frag[cur][0], b_frag[cur][1]);
                    mma_m16n8k32_s8(acc[mi][ni][4], acc[mi][ni][5],
                                    acc[mi][ni][6], acc[mi][ni][7],
                                    a_frag[mi][0], a_frag[mi][1],
                                    a_frag[mi][2], a_frag[mi][3],
                                    b_frag[cur][2], b_frag[cur][3]);
                }
            }
        }

        smem_read = (smem_read + 1 == kStages) ? 0 : (smem_read + 1);
        smem_write = (smem_write + 1 == kStages) ? 0 : (smem_write + 1);
    };

    const int lane_mi = lane_id >> 4;
    const int lane_w = lane_id & 15;

    for (int ms = 0; ms < kMilestones; ++ms) {
        run_k_tile(ms * 2);
        run_k_tile(ms * 2 + 1);

        const int target_word = ms & 15;
        const bool is_my_word = (lane_w == target_word);

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const bool match = is_my_word && (lane_mi == mi);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                uint32_t xv = static_cast<uint32_t>(acc[mi][ni][0])
                            ^ static_cast<uint32_t>(acc[mi][ni][1])
                            ^ static_cast<uint32_t>(acc[mi][ni][2])
                            ^ static_cast<uint32_t>(acc[mi][ni][3])
                            ^ static_cast<uint32_t>(acc[mi][ni][4])
                            ^ static_cast<uint32_t>(acc[mi][ni][5])
                            ^ static_cast<uint32_t>(acc[mi][ni][6])
                            ^ static_cast<uint32_t>(acc[mi][ni][7]);
                xv ^= __shfl_xor_sync(0xffffffffu, xv, 16);
                xv ^= __shfl_xor_sync(0xffffffffu, xv, 8);
                xv ^= __shfl_xor_sync(0xffffffffu, xv, 4);
                xv ^= __shfl_xor_sync(0xffffffffu, xv, 2);
                xv ^= __shfl_xor_sync(0xffffffffu, xv, 1);
                if (match) {
                    jp_word[ni] = rotl32(jp_word[ni], 13) ^ xv;
                }
            }
        }
    }

    cp_async_wait<0>();
    __syncthreads();

    if (!jp.enabled || jp.d_found == nullptr || jp.d_a_key8 == nullptr)
        return;
    if (*jp.d_found != 0)
        return;

    /* Reuse shared memory to gather each warp's 8 tiles x 16 words (4 KiB total). */
    uint32_t* s_jp = reinterpret_cast<uint32_t*>(smem_raw);
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int tile_idx = warp_id * 8 + lane_mi * 4 + ni;
        s_jp[(tile_idx << 4) + lane_w] = jp_word[ni];
    }
    __syncwarp();

    /* Lanes 0..7 each finalize one of this warp's 8 16x16 tiles with BLAKE3. */
    if (lane_id < 8) {
        const int tile_idx = warp_id * 8 + lane_id;
        uint32_t msg[16];
        #pragma unroll
        for (int w = 0; w < 16; ++w) {
            msg[w] = s_jp[(tile_idx << 4) + w];
        }

        uint32_t digest[8];
        b3_compress64(jp.d_a_key8, msg, digest);

        if (target_ok(digest, jp.bound)) {
            if (atomicCAS(jp.d_found, 0, 1) == 0) {
                const int mi = lane_id >> 2;
                const int ni = lane_id & 3;
                *jp.d_out_t_rows = (jp.row_period0 + cta_m) * kCtaM + warp_m * 32 + mi * 16;
                *jp.d_out_t_cols = (jp.col_period0 + cta_n) * kCtaN + warp_n * 64 + ni * 16;
            }
        }
    }
#else
    (void)d_A; (void)d_B; (void)full_M; (void)full_N;
    (void)grid_m; (void)grid_n; (void)jp;
#endif
}

/* 128x256x64 CTA, 4-stage cp.async (96 KiB smem, 1 CTA/SM on sm_86),
 * 8 warps (2 in M x 4 in N), each warp computes 64x64 (16 tiles of 16x16).
 * 25% less global/L2 traffic and 50% higher MMA/ldmatrix ratio than 128x128. */
constexpr int kBigCtaM = 128;
constexpr int kBigCtaN = 256;
constexpr int kBigStages = 4;
constexpr size_t kBigStageABytes = static_cast<size_t>(kBigCtaM) * kCtaK; /* 8192 B */
constexpr size_t kBigStageBBytes = static_cast<size_t>(kBigCtaN) * kCtaK; /* 16384 B */
constexpr size_t kBigSmemBytes = static_cast<size_t>(kBigStages) * (kBigStageABytes + kBigStageBBytes); /* 98304 B = 96 KiB */

template <bool StepMajor>
__global__ __launch_bounds__(kThreads, 1)
void fused_gemm_128x256_16x16_kernel(
    const int8_t* __restrict__ d_A,
    const int8_t* __restrict__ d_B,
    int full_M,
    int full_N,
    int grid_m,
    int grid_n256,
    Sm80JackpotArgs jp)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kGroupM = 16;
    const int cta_linear = static_cast<int>(blockIdx.x);
    const int group_size = kGroupM * grid_n256;
    const int group_id = cta_linear / group_size;
    const int first_m = group_id * kGroupM;
    const int group_rows = (first_m + kGroupM <= grid_m) ? kGroupM : (grid_m - first_m);
    const int in_group = cta_linear % group_size;
    const int cta_m = first_m + (in_group % group_rows);
    const int cta_n = in_group / group_rows;

    if (cta_m >= grid_m || cta_n >= grid_n256) return;
    if (jp.enabled && jp.d_found != nullptr && *jp.d_found != 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int warp_m = warp_id & 1; /* 0..1 -> rows warp_m*64 .. +63 */
    const int warp_n = warp_id >> 1; /* 0..3 -> cols warp_n*64 .. +63 */

    extern __shared__ uint8_t smem_raw[];
    const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
    const uint32_t smem_A_base = smem_base;
    const uint32_t smem_B_base = smem_base + static_cast<uint32_t>(kBigStages * kBigStageABytes);

    const int ld_r0 = tid >> 2;   /* 0..63 */
    const int ld_c16 = tid & 3;   /* 0..3 */

    const uint32_t smem_wr0 = smem_swizzle_offset(ld_r0, ld_c16);
    const uint32_t smem_wr1 = smem_swizzle_offset(ld_r0 + 64, ld_c16);
    const uint32_t smem_wr2 = smem_swizzle_offset(ld_r0 + 128, ld_c16);
    const uint32_t smem_wr3 = smem_swizzle_offset(ld_r0 + 192, ld_c16);

    constexpr size_t stride_k = StepMajor ? static_cast<size_t>(R_RANK) : static_cast<size_t>(K_DIM);
    const size_t step_plane_A = static_cast<size_t>(full_M) * static_cast<size_t>(R_RANK);
    const size_t step_plane_B = static_cast<size_t>(full_N) * static_cast<size_t>(R_RANK);

    const int g_row0 = cta_m * kBigCtaM + ld_r0;
    const int g_col0 = cta_n * kBigCtaN + ld_r0;

    const int8_t* A_row0_base = d_A + static_cast<size_t>(g_row0) * stride_k + ld_c16 * 16;
    const int8_t* A_row1_base = d_A + static_cast<size_t>(g_row0 + 64) * stride_k + ld_c16 * 16;
    const int8_t* B_row0_base = d_B + static_cast<size_t>(g_col0) * stride_k + ld_c16 * 16;
    const int8_t* B_row1_base = d_B + static_cast<size_t>(g_col0 + 64) * stride_k + ld_c16 * 16;
    const int8_t* B_row2_base = d_B + static_cast<size_t>(g_col0 + 128) * stride_k + ld_c16 * 16;
    const int8_t* B_row3_base = d_B + static_cast<size_t>(g_col0 + 192) * stride_k + ld_c16 * 16;

    auto load_stage = [&](int k_tile, int stage) {
        size_t off_A, off_B;
        if constexpr (StepMajor) {
            const size_t s = static_cast<size_t>(k_tile >> 1);
            const size_t k_in = static_cast<size_t>((k_tile & 1) * kCtaK);
            off_A = s * step_plane_A + k_in;
            off_B = s * step_plane_B + k_in;
        } else {
            const size_t k_off = static_cast<size_t>(k_tile) * kCtaK;
            off_A = k_off;
            off_B = k_off;
        }
        const uint32_t st_A = smem_A_base + static_cast<uint32_t>(stage * kBigStageABytes);
        const uint32_t st_B = smem_B_base + static_cast<uint32_t>(stage * kBigStageBBytes);
        cp_async_cg_16(st_A + smem_wr0, A_row0_base + off_A);
        cp_async_cg_16(st_A + smem_wr1, A_row1_base + off_A);
        cp_async_cg_16(st_B + smem_wr0, B_row0_base + off_B);
        cp_async_cg_16(st_B + smem_wr1, B_row1_base + off_B);
        cp_async_cg_16(st_B + smem_wr2, B_row2_base + off_B);
        cp_async_cg_16(st_B + smem_wr3, B_row3_base + off_B);
        cp_async_commit();
    };

    /* 4x4 tiles of 16x16 per warp = 128 int32 accumulators per thread. */
    int32_t acc[4][4][8];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 8; ++r)
                acc[mi][ni][r] = 0;

    /* 16 tiles x 16 words / 32 lanes = 8 regs/lane:
     * lanes 0..15 hold mi=0 (jp[0..3]) & mi=1 (jp[4..7]);
     * lanes 16..31 hold mi=2 (jp[0..3]) & mi=3 (jp[4..7]). */
    uint32_t jp_word[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};

    uint32_t ldm_A_off[4];
    uint32_t ldm_B_off[4];
    {
        const int a_c16 = lane_id >> 4;
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int a_row = warp_m * 64 + mi * 16 + (lane_id & 15);
            ldm_A_off[mi] = smem_swizzle_offset(a_row, a_c16);
        }
        const int b_c16 = (lane_id >> 3) & 1;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int b_row = warp_n * 64 + ni * 16 + ((lane_id >> 4) << 3) + (lane_id & 7);
            ldm_B_off[ni] = smem_swizzle_offset(b_row, b_c16);
        }
    }

    constexpr int kTotalTiles = K_DIM / kCtaK; /* 64 */
    constexpr int kMilestones = K_DIM / R_RANK; /* 32 */

    /* Prologue: prime kBigStages - 1 = 3 stages. */
    load_stage(0, 0);
    load_stage(1, 1);
    load_stage(2, 2);

    int smem_read = 0;
    int smem_write = 3;

    auto run_k_tile = [&](int k_tile) {
        cp_async_wait<kBigStages - 2>();
        __syncthreads();

        const uint32_t a_rd_base = smem_A_base + static_cast<uint32_t>(smem_read * kBigStageABytes);
        const uint32_t b_rd_base = smem_B_base + static_cast<uint32_t>(smem_read * kBigStageBBytes);

        const int next_tile = k_tile + (kBigStages - 1);
        const bool do_load = (next_tile < kTotalTiles);
        size_t next_off_A = 0, next_off_B = 0;
        if (do_load) {
            if constexpr (StepMajor) {
                const size_t s = static_cast<size_t>(next_tile >> 1);
                const size_t k_in = static_cast<size_t>((next_tile & 1) * kCtaK);
                next_off_A = s * step_plane_A + k_in;
                next_off_B = s * step_plane_B + k_in;
            } else {
                const size_t k_off = static_cast<size_t>(next_tile) * kCtaK;
                next_off_A = k_off;
                next_off_B = k_off;
            }
        }
        const uint32_t wr_A = smem_A_base + static_cast<uint32_t>(smem_write * kBigStageABytes);
        const uint32_t wr_B = smem_B_base + static_cast<uint32_t>(smem_write * kBigStageBBytes);

        /* Pipeline kk=0 and kk=1, interleaving the 6 cp.async loads across kk=0
         * so the LSU queue never stalls ahead of the initial ldmatrix burst. */
        uint32_t a_frag[4][4];
        uint32_t b_frag[2][4];

        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                        a_rd_base + ldm_A_off[mi]);
        }
        ldmatrix_x4(b_frag[0][0], b_frag[0][1], b_frag[0][2], b_frag[0][3],
                    b_rd_base + ldm_B_off[0]);

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const uint32_t k_xor = kk ? 32u : 0u;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int cur = ni & 1;
                const int nxt = cur ^ 1;
                if (ni < 3) {
                    ldmatrix_x4(b_frag[nxt][0], b_frag[nxt][1],
                                b_frag[nxt][2], b_frag[nxt][3],
                                b_rd_base + (ldm_B_off[ni + 1] ^ k_xor));
                } else if (kk == 0) {
                    /* Prefetch kk=1 B[0] during kk=0 ni=3 MMAs. */
                    ldmatrix_x4(b_frag[0][0], b_frag[0][1],
                                b_frag[0][2], b_frag[0][3],
                                b_rd_base + (ldm_B_off[0] ^ 32u));
                }

                /* Interleave cp.async issue with Tensor Core MMA bursts in kk=0. */
                if (kk == 0) {
                    if (ni == 0 && do_load) {
                        cp_async_cg_16(wr_A + smem_wr0, A_row0_base + next_off_A);
                        cp_async_cg_16(wr_A + smem_wr1, A_row1_base + next_off_A);
                    } else if (ni == 1 && do_load) {
                        cp_async_cg_16(wr_B + smem_wr0, B_row0_base + next_off_B);
                        cp_async_cg_16(wr_B + smem_wr1, B_row1_base + next_off_B);
                    } else if (ni == 2) {
                        if (do_load) {
                            cp_async_cg_16(wr_B + smem_wr2, B_row2_base + next_off_B);
                            cp_async_cg_16(wr_B + smem_wr3, B_row3_base + next_off_B);
                        }
                        cp_async_commit();
                    }
                }

                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    mma_m16n8k32_s8(acc[mi][ni][0], acc[mi][ni][1],
                                    acc[mi][ni][2], acc[mi][ni][3],
                                    a_frag[mi][0], a_frag[mi][1],
                                    a_frag[mi][2], a_frag[mi][3],
                                    b_frag[cur][0], b_frag[cur][1]);
                    mma_m16n8k32_s8(acc[mi][ni][4], acc[mi][ni][5],
                                    acc[mi][ni][6], acc[mi][ni][7],
                                    a_frag[mi][0], a_frag[mi][1],
                                    a_frag[mi][2], a_frag[mi][3],
                                    b_frag[cur][2], b_frag[cur][3]);
                    if (kk == 0 && ni == 3) {
                        /* Immediately reload a_frag[mi] for kk=1 once kk=0 is done with it. */
                        ldmatrix_x4(a_frag[mi][0], a_frag[mi][1],
                                    a_frag[mi][2], a_frag[mi][3],
                                    a_rd_base + (ldm_A_off[mi] ^ 32u));
                    }
                }
            }
        }

        smem_read = (smem_read + 1) & 3;
        smem_write = (smem_write + 1) & 3;
    };

    const int lane_half = lane_id >> 4;
    const int lane_w = lane_id & 15;

    for (int ms = 0; ms < kMilestones; ++ms) {
        run_k_tile(ms * 2);
        run_k_tile(ms * 2 + 1);

        const int target_word = ms & 15;
        const bool is_my_word = (lane_w == target_word);

        /* Width-outer warp-shuffle XOR across all 16 tiles for full SHFL ILP. */
        uint32_t xv[16];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int t = (mi << 2) | ni;
                xv[t] = static_cast<uint32_t>(acc[mi][ni][0])
                      ^ static_cast<uint32_t>(acc[mi][ni][1])
                      ^ static_cast<uint32_t>(acc[mi][ni][2])
                      ^ static_cast<uint32_t>(acc[mi][ni][3])
                      ^ static_cast<uint32_t>(acc[mi][ni][4])
                      ^ static_cast<uint32_t>(acc[mi][ni][5])
                      ^ static_cast<uint32_t>(acc[mi][ni][6])
                      ^ static_cast<uint32_t>(acc[mi][ni][7]);
            }
        }
        #pragma unroll
        for (int t = 0; t < 16; ++t) xv[t] ^= __shfl_xor_sync(0xffffffffu, xv[t], 16);
        #pragma unroll
        for (int t = 0; t < 16; ++t) xv[t] ^= __shfl_xor_sync(0xffffffffu, xv[t], 8);
        #pragma unroll
        for (int t = 0; t < 16; ++t) xv[t] ^= __shfl_xor_sync(0xffffffffu, xv[t], 4);
        #pragma unroll
        for (int t = 0; t < 16; ++t) xv[t] ^= __shfl_xor_sync(0xffffffffu, xv[t], 2);
        #pragma unroll
        for (int t = 0; t < 16; ++t) xv[t] ^= __shfl_xor_sync(0xffffffffu, xv[t], 1);

        if (is_my_word) {
            if (lane_half == 0) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    jp_word[ni] = rotl32(jp_word[ni], 13) ^ xv[ni];
                    jp_word[4 + ni] = rotl32(jp_word[4 + ni], 13) ^ xv[4 + ni];
                }
            } else {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    jp_word[ni] = rotl32(jp_word[ni], 13) ^ xv[8 + ni];
                    jp_word[4 + ni] = rotl32(jp_word[4 + ni], 13) ^ xv[12 + ni];
                }
            }
        }
    }

    cp_async_wait<0>();
    __syncthreads();

    if (!jp.enabled || jp.d_found == nullptr || jp.d_a_key8 == nullptr)
        return;
    if (*jp.d_found != 0)
        return;

    /* Reuse shared memory to gather each warp's 16 tiles x 16 words (8 KiB total). */
    uint32_t* s_jp = reinterpret_cast<uint32_t*>(smem_raw);
    const int mi0 = lane_half * 2;
    const int mi1 = mi0 + 1;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int t0 = warp_id * 16 + mi0 * 4 + ni;
        const int t1 = warp_id * 16 + mi1 * 4 + ni;
        s_jp[(t0 << 4) + lane_w] = jp_word[ni];
        s_jp[(t1 << 4) + lane_w] = jp_word[4 + ni];
    }
    __syncwarp();

    /* Lanes 0..15 each finalize one of this warp's 16 16x16 tiles with BLAKE3. */
    if (lane_id < 16) {
        const int tile_idx = warp_id * 16 + lane_id;
        uint32_t msg[16];
        #pragma unroll
        for (int w = 0; w < 16; ++w) {
            msg[w] = s_jp[(tile_idx << 4) + w];
        }

        uint32_t digest[8];
        b3_compress64(jp.d_a_key8, msg, digest);

        if (target_ok(digest, jp.bound)) {
            if (atomicCAS(jp.d_found, 0, 1) == 0) {
                const int mi = lane_id >> 2;
                const int ni = lane_id & 3;
                *jp.d_out_t_rows = (jp.row_period0 + cta_m) * kBigCtaM + warp_m * 64 + mi * 16;
                *jp.d_out_t_cols = jp.col_period0 * kCtaN + cta_n * kBigCtaN + warp_n * 64 + ni * 16;
            }
        }
    }
#else
    (void)d_A; (void)d_B; (void)full_M; (void)full_N;
    (void)grid_m; (void)grid_n256; (void)jp;
#endif
}

inline int launch_period_batch(
    const int8_t* d_A,
    const int8_t* d_B,
    int full_M,
    int full_N,
    int row_batch_count,
    int col_batch_count,
    int step_major,
    const CpCutlassJackpotLaunch* jackpot)
{
    static bool attr_set = false;
    static bool big_ok = false;
    if (!attr_set) {
        cudaError_t err1 = cudaFuncSetAttribute(
            fused_gemm_16x16_kernel<false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kSmemBytes));
        cudaError_t err2 = cudaFuncSetAttribute(
            fused_gemm_16x16_kernel<true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kSmemBytes));
        if (err1 != cudaSuccess || err2 != cudaSuccess) {
            fprintf(stderr, "[sm80-fused] cudaFuncSetAttribute failed: %s / %s\n",
                    cudaGetErrorString(err1), cudaGetErrorString(err2));
            return -1;
        }
        cudaError_t err3 = cudaFuncSetAttribute(
            fused_gemm_128x256_16x16_kernel<false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kBigSmemBytes));
        cudaError_t err4 = cudaFuncSetAttribute(
            fused_gemm_128x256_16x16_kernel<true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kBigSmemBytes));
        big_ok = (err3 == cudaSuccess && err4 == cudaSuccess);
        if (!big_ok) {
            cudaGetLastError(); /* clear unsupported smem error on <100 KiB GPUs */
        }
        attr_set = true;
    }

    Sm80JackpotArgs jp{};
    if (jackpot != nullptr) {
        jp.enabled = 1;
        jp.d_a_key8 = jackpot->d_a_key8;
        jp.d_found = jackpot->d_found;
        jp.d_out_t_rows = jackpot->d_out_t_rows;
        jp.d_out_t_cols = jackpot->d_out_t_cols;
        jp.row_period0 = jackpot->row_period0;
        jp.col_period0 = jackpot->col_period0;
        for (int i = 0; i < 8; ++i) jp.bound[i] = jackpot->bound[i];
    }

    static const bool force_128x128 = (getenv("CP_SM80_128X128") != nullptr);
    if (big_ok && !force_128x128 && (col_batch_count & 1) == 0) {
        const int grid_n256 = col_batch_count >> 1;
        const int num_ctas = row_batch_count * grid_n256;
        if (step_major) {
            fused_gemm_128x256_16x16_kernel<true><<<num_ctas, kThreads, kBigSmemBytes>>>(
                d_A, d_B, full_M, full_N, row_batch_count, grid_n256, jp);
        } else {
            fused_gemm_128x256_16x16_kernel<false><<<num_ctas, kThreads, kBigSmemBytes>>>(
                d_A, d_B, full_M, full_N, row_batch_count, grid_n256, jp);
        }
    } else {
        const int num_ctas = row_batch_count * col_batch_count;
        if (step_major) {
            fused_gemm_16x16_kernel<true><<<num_ctas, kThreads, kSmemBytes>>>(
                d_A, d_B, full_M, full_N, row_batch_count, col_batch_count, jp);
        } else {
            fused_gemm_16x16_kernel<false><<<num_ctas, kThreads, kSmemBytes>>>(
                d_A, d_B, full_M, full_N, row_batch_count, col_batch_count, jp);
        }
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "[sm80-fused] kernel launch failed: %s\n",
                cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

} // namespace cp_sm80
