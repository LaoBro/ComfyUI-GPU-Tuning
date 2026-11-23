// gfx906 fused Sol-Attn: token-exact routed key blocks plus one pooled term
// per unrouted block, in a single online softmax. Derived from hip_attn.cu;
// the K tile is now a routed 64-key block and the tail is merged after the
// routed loop, so the work is proportional to the number of routed blocks.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#define NQ 128
#define NK 64
#define NT 256
#define TQ 4
#define TK 8
#define LOG2E 1.4426950408889634f
#define NEG_BIG (-1e30f)

using u4 = uint4;

__device__ __forceinline__ float dot2(uint32_t a, uint32_t b, float c) {
    float d;
    asm volatile("v_dot2_f32_f16 %0, %1, %2, %3" : "=v"(d) : "v"(a), "v"(b), "v"(c));
    return d;
}
__device__ __forceinline__ int imin(int a, int b) { return a < b ? a : b; }

template <int HDT>
__global__ void __launch_bounds__(NT, 1)
sol_attn_kernel(const __half* __restrict__ q, const __half* __restrict__ k,
                const __half* __restrict__ v, __half* __restrict__ out,
                const int* __restrict__ idx, const int* __restrict__ counts,
                const float* __restrict__ pool_m, const float* __restrict__ pool_l,
                const float* __restrict__ pool_num, const float* __restrict__ lengths,
                const int* __restrict__ aug_idx, const int* __restrict__ aug_counts,
                const __half* __restrict__ kc_pool, const float* __restrict__ vc_pool,
                const int8_t* __restrict__ exact_map64,
                int SQ, int SK, int H, int N, int NQB, int AUG, int EXACT_TAIL, float sm_scale, int tail) {
    constexpr int CPT = HDT / 8;
    constexpr int DPT = HDT / 8;
    constexpr int KCH = CPT / 2;
    constexpr int QCH = CPT / 2;
    constexpr int VSEG = HDT / 8;
    constexpr int VWPT = 32 * VSEG / NT;

    __shared__ __align__(16) __half Qs[NQ * HDT];
    __shared__ __align__(16) __half Ks[NK * HDT];
    __shared__ __align__(16) uint32_t Vt[NK / 2][HDT];

    const int bh = blockIdx.y;
    const int b = bh / H, h = bh - b * H;
    const int sq0 = blockIdx.x * NQ;
    const int qb = blockIdx.x;
    const int warp = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const int r = lane & 7, j = lane >> 3;
    const int row[TQ] = {warp * 32 + r, warp * 32 + 8 + r, warp * 32 + 16 + r, warp * 32 + 24 + r};
    const int key0 = 8 * j;

    {
        const int qrow = threadIdx.x >> 1, halfsel = threadIdx.x & 1;
        const int gr = imin(sq0 + qrow, SQ - 1);
        const __half* p = q + ((int64_t)(b * SQ + gr) * H + h) * HDT + halfsel * (HDT / 2);
        const u4* src = (const u4*)p;
#pragma unroll
        for (int i = 0; i < QCH; ++i) {
            const int chunk = halfsel * (CPT / 2) + i;
            *(u4*)(Qs + qrow * HDT + ((chunk ^ (qrow & 7)) * 8)) = src[i];
        }
    }

    // K has 64 rows x 2 half-segments: only the first 128 threads stage it.
    const int ktid = threadIdx.x & 127;
    const int krow = ktid >> 1, kseg = ktid & 1;
    const bool kload = threadIdx.x < 128;
    const int vseg = threadIdx.x & (VSEG - 1);
    const int vw0 = threadIdx.x >> (VSEG == 16 ? 4 : 3);
    u4 kreg[KCH];
    u4 va[VWPT], vb[VWPT];
    auto load_k = [&](int block) {
        const int base = block * NK;
        const float len = lengths[block];
        const int gr = imin(base + krow, SK - 1);
        const bool live = (base + krow < SK) && ((krow & 63) < (int)len);
        const __half* p = k + ((int64_t)(b * SK + gr) * H + h) * HDT + kseg * (KCH * 8);
        if (kload) {
            if (live) {
                const u4* src = (const u4*)p;
#pragma unroll
                for (int i = 0; i < KCH; ++i) kreg[i] = src[i];
            } else {
#pragma unroll
                for (int i = 0; i < KCH; ++i) kreg[i] = make_uint4(0, 0, 0, 0);
            }
        }
    };
    auto load_v = [&](int block) {
        const int base = block * NK;
        const float len = lengths[block];
#pragma unroll
        for (int t = 0; t < VWPT; ++t) {
            const int w = vw0 + (NT / VSEG) * t;
            const int g0i = 2 * w, g1i = 2 * w + 1;
            const bool live0 = (base + g0i < SK) && (g0i < (int)len);
            const bool live1 = (base + g1i < SK) && (g1i < (int)len);
            const int g0 = imin(base + g0i, SK - 1), g1 = imin(base + g1i, SK - 1);
            va[t] = live0 ? *(const u4*)(v + ((int64_t)(b * SK + g0) * H + h) * HDT + vseg * 8)
                          : make_uint4(0, 0, 0, 0);
            vb[t] = live1 ? *(const u4*)(v + ((int64_t)(b * SK + g1) * H + h) * HDT + vseg * 8)
                          : make_uint4(0, 0, 0, 0);
        }
    };

    float accq[TQ][TK];
#pragma unroll
    for (int t = 0; t < TQ; ++t)
#pragma unroll
        for (int c = 0; c < TK; ++c) accq[t][c] = 0.f;
    float accp[TQ][DPT];
#pragma unroll
    for (int t = 0; t < TQ; ++t)
#pragma unroll
        for (int d = 0; d < DPT; ++d) accp[t][d] = 0.f;
    float m_run[TQ], l_run[TQ];
#pragma unroll
    for (int t = 0; t < TQ; ++t) { m_run[t] = NEG_BIG; l_run[t] = 0.f; }

    // Four warps cover two former 64-token query blocks. Routing still belongs
    // to each half, so mask scores against that half's exact map.
    const int qb64 = 2 * qb + (warp >> 1);
    const int8_t* routed = exact_map64 + (bh * N + qb64) * N;
    const int row_base = (bh * NQB + qb) * N;
    const int count = counts[bh * NQB + qb];
    __syncthreads();

    for (int s = 0; s < count; ++s) {
        const int block = idx[row_base + s];
        const float len = lengths[block];
        __syncthreads();
        load_v(block);
        load_k(block);
        if (kload) {
#pragma unroll
            for (int i = 0; i < KCH; ++i) {
                const int chunk = kseg * KCH + i;
                *(u4*)(Ks + krow * HDT + ((chunk ^ (krow & 7)) * 8)) = kreg[i];
            }
        }
        {
#pragma unroll
            for (int t = 0; t < VWPT; ++t) {
                const int w = vw0 + (NT / VSEG) * t;
                uint32_t o[8];
                const uint32_t* A = (const uint32_t*)&va[t];
                const uint32_t* B = (const uint32_t*)&vb[t];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    o[2 * c] = __byte_perm(A[c], B[c], 0x5410);
                    o[2 * c + 1] = __byte_perm(A[c], B[c], 0x7632);
                }
                *(u4*)&Vt[w][vseg * 8] = *(const u4*)o;
                *(u4*)&Vt[w][vseg * 8 + 4] = *(const u4*)(o + 4);
            }
        }
        __syncthreads();

        {
#pragma unroll
            for (int t = 0; t < TQ; ++t)
#pragma unroll
                for (int c = 0; c < TK; ++c) accq[t][c] = 0.f;
#pragma unroll 2
            for (int dstep = 0; dstep < CPT; ++dstep) {
                u4 qw[TQ], kw[TK];
#pragma unroll
                for (int t = 0; t < TQ; ++t)
                    qw[t] = *(const u4*)(Qs + row[t] * HDT + ((dstep ^ (row[t] & 7)) * 8));
#pragma unroll
                for (int c = 0; c < TK; ++c)
                    kw[c] = *(const u4*)(Ks + (key0 + c) * HDT + ((dstep ^ c) * 8));
#pragma unroll
                for (int t = 0; t < TQ; ++t)
#pragma unroll
                    for (int c = 0; c < TK; ++c) {
                        accq[t][c] = dot2(qw[t].x, kw[c].x, accq[t][c]);
                        accq[t][c] = dot2(qw[t].y, kw[c].y, accq[t][c]);
                        accq[t][c] = dot2(qw[t].z, kw[c].z, accq[t][c]);
                        accq[t][c] = dot2(qw[t].w, kw[c].w, accq[t][c]);
                    }
            }
        }

        __syncthreads();
        const int kpos = block * NK + key0;
        float mt[TQ];
#pragma unroll
        for (int t = 0; t < TQ; ++t) {
#pragma unroll
            for (int c = 0; c < TK; ++c) {
                accq[t][c] *= sm_scale;
                if (key0 + c >= (int)len || kpos + c >= SK || !routed[block]) accq[t][c] = NEG_BIG;
            }
            float m = accq[t][0];
#pragma unroll
            for (int c = 1; c < TK; ++c) m = __builtin_fmaxf(m, accq[t][c]);
            m = __builtin_fmaxf(m, __shfl_xor(m, 8, 64));
            m = __builtin_fmaxf(m, __shfl_xor(m, 16, 64));
            m = __builtin_fmaxf(m, __shfl_xor(m, 32, 64));
            mt[t] = m;
        }
#pragma unroll
        for (int t = 0; t < TQ; ++t) {
            const float m = mt[t];
            const float m_new = __builtin_fmaxf(m_run[t], m);
            const float a = __builtin_amdgcn_exp2f((m_run[t] - m_new) * LOG2E);
            const float beta = __builtin_amdgcn_exp2f((m - m_new) * LOG2E);
            m_run[t] = m_new;
            float ps = 0.f;
            uint32_t ph[4];
#pragma unroll
            for (int c = 0; c < TK; c += 2) {
                const bool live0 = key0 + c < (int)len && kpos + c < SK;
                const bool live1 = key0 + c + 1 < (int)len && kpos + c + 1 < SK;
                float p0 = live0 ? __builtin_amdgcn_exp2f((accq[t][c] - m) * LOG2E) * beta : 0.f;
                float p1 = live1 ? __builtin_amdgcn_exp2f((accq[t][c + 1] - m) * LOG2E) * beta : 0.f;
                ph[c / 2] = (__half_as_ushort(__float2half(p0))
                             | ((uint32_t)__half_as_ushort(__float2half(p1)) << 16));
                ps += p0 + p1;
            }
            ps += __shfl_xor(ps, 8, 64);
            ps += __shfl_xor(ps, 16, 64);
            ps += __shfl_xor(ps, 32, 64);
            l_run[t] = l_run[t] * a + ps;
#pragma unroll
            for (int d = 0; d < DPT; ++d) accp[t][d] *= a;
            __half* prow = Ks + row[t] * NK;
            *(u4*)(prow + ((j ^ (row[t] & 7)) * 8)) = *(const u4*)ph;
        }
        __syncthreads();

        {
            const int dbase = DPT * j;
#pragma unroll 2
            for (int k4 = 0; k4 < NK / 8; ++k4) {
                uint32_t p[TQ][4];
#pragma unroll
                for (int t = 0; t < TQ; ++t) {
                    const uint4 v4 = *(const uint4*)(Ks + row[t] * NK + ((k4 ^ (row[t] & 7)) * 8));
                    p[t][0] = v4.x; p[t][1] = v4.y; p[t][2] = v4.z; p[t][3] = v4.w;
                }
#pragma unroll
                for (int q4 = 0; q4 < 4; ++q4) {
                    const int q = k4 * 4 + q4;
                    uint4 w[DPT / 4];
#pragma unroll
                    for (int i = 0; i < DPT / 4; ++i) w[i] = *(const uint4*)&Vt[q][dbase + 4 * i];
#pragma unroll
                    for (int t = 0; t < TQ; ++t) {
                        const uint32_t pd = p[t][q4];
                        const uint32_t* wd = (const uint32_t*)w;
#pragma unroll
                        for (int d = 0; d < DPT; ++d) accp[t][d] = dot2(pd, wd[d], accp[t][d]);
                    }
                }
            }
        }
    }

    // Extra individually routed tokens: these sit outside the exact blocks and
    // break up the 64-token seams without paying for a whole routed block.
    if (AUG || EXACT_TAIL) {
        const int pool_row = bh * NQB + qb;
        float st[TQ], tvreg[DPT];
        for (int s = 0; s < (AUG ? aug_counts[pool_row] : 0); ++s) {
            const int tok = aug_idx[pool_row * AUG + s];
            const int64_t off = ((int64_t)(b * SK + tok) * H + h) * HDT;
#pragma unroll
            for (int t = 0; t < TQ; ++t) st[t] = 0.f;
#pragma unroll
            for (int dstep = 0; dstep < CPT; ++dstep) {
                const u4 kw = *(const u4*)(k + off + dstep * 8);
#pragma unroll
                for (int t = 0; t < TQ; ++t) {
                    const u4 qw = *(const u4*)(Qs + row[t] * HDT + ((dstep ^ (row[t] & 7)) * 8));
                    st[t] = dot2(qw.x, kw.x, st[t]);
                    st[t] = dot2(qw.y, kw.y, st[t]);
                    st[t] = dot2(qw.z, kw.z, st[t]);
                    st[t] = dot2(qw.w, kw.w, st[t]);
                }
            }
#pragma unroll
            for (int d = 0; d < DPT; ++d) tvreg[d] = __half2float(v[off + DPT * j + d]);
#pragma unroll
            for (int t = 0; t < TQ; ++t) {
                st[t] *= sm_scale;
                const float m_new = __builtin_fmaxf(m_run[t], st[t]);
                const float a = __builtin_amdgcn_exp2f((m_run[t] - m_new) * LOG2E);
                const float p = __builtin_amdgcn_exp2f((st[t] - m_new) * LOG2E);
                m_run[t] = m_new;
                l_run[t] = l_run[t] * a + p;
#pragma unroll
                for (int d = 0; d < DPT; ++d) accp[t][d] = accp[t][d] * a + p * tvreg[d];
            }
        }
        // Upstream's token_aug mode attends the unrouted tail exactly against
        // the block centroids instead of using the per-block pooled terms.
        //
        // Lane j already owns this row's DPT output dims (see cvreg below), so
        // it takes the matching 8-dim chunks of the centroid dot and the eight
        // j-lanes fold with three shuffles. Every lane needs the whole score:
        // the running max and denominator are per-lane, and the pooled output
        // value is already sliced by j. Recomputing all 128 dims in every lane,
        // as the single-token loop above does, repeats the same dot 8x.
        float cvreg[DPT];
        for (int blk = 0; blk < N; ++blk) {
            if (routed[blk]) continue;
            const int64_t coff = (int64_t)(bh * N + blk) * HDT;
#pragma unroll
            for (int t = 0; t < TQ; ++t) st[t] = 0.f;
#pragma unroll
            for (int u = 0; u < DPT / 8; ++u) {
                const int chunk = j * (DPT / 8) + u;
                const u4 kw = *(const u4*)(kc_pool + coff + chunk * 8);
#pragma unroll
                for (int t = 0; t < TQ; ++t) {
                    const u4 qw = *(const u4*)(Qs + row[t] * HDT + ((chunk ^ (row[t] & 7)) * 8));
                    st[t] = dot2(qw.x, kw.x, st[t]);
                    st[t] = dot2(qw.y, kw.y, st[t]);
                    st[t] = dot2(qw.z, kw.z, st[t]);
                    st[t] = dot2(qw.w, kw.w, st[t]);
                }
            }
#pragma unroll
            for (int t = 0; t < TQ; ++t) {
                st[t] += __shfl_xor(st[t], 8, 64);
                st[t] += __shfl_xor(st[t], 16, 64);
                st[t] += __shfl_xor(st[t], 32, 64);
            }
#pragma unroll
            for (int d = 0; d < DPT; ++d) cvreg[d] = vc_pool[coff + DPT * j + d];
            const float lj = lengths[blk];
#pragma unroll
            for (int t = 0; t < TQ; ++t) {
                st[t] *= sm_scale;
                const float m_new = __builtin_fmaxf(m_run[t], st[t]);
                const float a = __builtin_amdgcn_exp2f((m_run[t] - m_new) * LOG2E);
                const float p = __builtin_amdgcn_exp2f((st[t] - m_new) * LOG2E);
                m_run[t] = m_new;
                l_run[t] = l_run[t] * a + p * lj;
#pragma unroll
                for (int d = 0; d < DPT; ++d) accp[t][d] = accp[t][d] * a + p * cvreg[d];
            }
        }
    }

    if (tail && !AUG && !EXACT_TAIL) {
        const int pool_row = (bh * NQB + qb) * 2 + (warp >> 1);
        const float pm = pool_m[pool_row];
        const float pl = pool_l[pool_row];
        const float* pn = pool_num + (int64_t)pool_row * HDT;
        const int dbase = DPT * j;
#pragma unroll
        for (int t = 0; t < TQ; ++t) {
            const float m_new = __builtin_fmaxf(m_run[t], pm);
            const float a = __builtin_amdgcn_exp2f((m_run[t] - m_new) * LOG2E);
            const float beta = __builtin_amdgcn_exp2f((pm - m_new) * LOG2E);
            l_run[t] = l_run[t] * a + pl * beta;
#pragma unroll
            for (int d = 0; d < DPT; ++d) accp[t][d] = accp[t][d] * a + pn[dbase + d] * beta;
        }
    }

#pragma unroll
    for (int t = 0; t < TQ; ++t) {
        const int gq = sq0 + row[t];
        if (gq >= SQ) continue;
        const float rcp = 1.f / l_run[t];
        __half hout[DPT];
#pragma unroll
        for (int d = 0; d < DPT; ++d) hout[d] = __float2half(accp[t][d] * rcp);
        const int64_t off = (((int64_t)(b * SQ + gq) * H + h) * HDT) + DPT * j;
#pragma unroll
        for (int i = 0; i < DPT / 8; ++i) *(u4*)(out + off + 8 * i) = *(const u4*)(hout + 8 * i);
    }
}

extern "C" int gfx906_sol_attn_fwd(const void* q, const void* k, const void* v, void* out,
                                   const void* idx, const void* counts, const void* pool_m,
                                   const void* pool_l, const void* pool_num, const void* lengths,
                                   const void* aug_idx, const void* aug_counts,
                                   const void* kc_pool, const void* vc_pool,
                                   const void* exact_map64,
                                   int B, int SQ, int SK, int H, int N, int NQB, int D, int AUG,
                                   int exact_tail, float scale, int tail, void* stream) {
    if (SQ <= 0 || SK <= 0 || H <= 0 || B <= 0 || N <= 0 || NQB <= 0) return -2;
    const dim3 grid((SQ + NQ - 1) / NQ, B * H);
    hipStream_t st = (hipStream_t)stream;
    if (D == 128) {
        sol_attn_kernel<128><<<grid, NT, 0, st>>>(
            (const __half*)q, (const __half*)k, (const __half*)v, (__half*)out,
            (const int*)idx, (const int*)counts, (const float*)pool_m, (const float*)pool_l,
            (const float*)pool_num, (const float*)lengths, (const int*)aug_idx,
            (const int*)aug_counts, (const __half*)kc_pool, (const float*)vc_pool,
            (const int8_t*)exact_map64, SQ, SK, H, N, NQB, AUG, exact_tail, scale, tail);
    } else if (D == 64) {
        sol_attn_kernel<64><<<grid, NT, 0, st>>>(
            (const __half*)q, (const __half*)k, (const __half*)v, (__half*)out,
            (const int*)idx, (const int*)counts, (const float*)pool_m, (const float*)pool_l,
            (const float*)pool_num, (const float*)lengths, (const int*)aug_idx,
            (const int*)aug_counts, (const __half*)kc_pool, (const float*)vc_pool,
            (const int8_t*)exact_map64, SQ, SK, H, N, NQB, AUG, exact_tail, scale, tail);
    } else {
        return -2;
    }
    hipError_t e = hipGetLastError();
    return e == hipSuccess ? 0 : (int)e;
}
