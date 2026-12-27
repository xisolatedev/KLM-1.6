/*
 * klm_cuda_kernels.cu - Self-contained CUDA C kernels for KLM-1.6-Chat inference.
 *
 * Zero external header dependencies: compiles cleanly with both LLVM Clang
 * (`clang -x cuda --cuda-device-only --cuda-gpu-arch=sm_61 -S`) and NVRTC
 * (`nvrtcCompileProgram`) for forward-compatible PTX execution across all
 * NVIDIA GPUs (Pascal sm_61 through Hopper/Blackwell).
 *
 * Designed for 1-launch-per-token CUDA Graph execution: per-step scalars live in
 * a tiny 32-byte device struct (`klm_step_params_t`) so the entire 24-layer pass
 * is captured once and replayed with zero WDDM/driver kernel-launch overhead.
 *
 * Supports all KLM quantization dtypes identically to klm_ops.c / klm_model.c:
 *   0=F32, 1=F16, 2=Q8_0, 3=Q5_0, 4=Q4_0, 5=I32, 6=I64, 7=BF16
 */

typedef unsigned char      u8;
typedef signed char        i8;
typedef unsigned short     u16;
typedef unsigned int       u32;
typedef int                i32;
typedef unsigned long long u64;
typedef long long          i64;

#define DT_F32   0u
#define DT_F16   1u
#define DT_Q8_0  2u
#define DT_Q5_0  3u
#define DT_Q4_0  4u
#define DT_I32   5u
#define DT_I64   6u
#define DT_BF16  7u

typedef struct {
    i32 token_id;
    i32 prev1;
    i32 prev2;
    u32 pos;
    u32 doc_pos;
    u32 t_start;
    i32 starts;
    i32 _pad;
} klm_step_params_t;

__device__ __forceinline__ float f16_to_f32(u16 h) {
    float res;
    asm("cvt.f32.f16 %0, %1;" : "=f"(res) : "h"(h));
    return res;
}

__device__ __forceinline__ u16 f32_to_f16(float f) {
    u16 res;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(res) : "f"(f));
    return res;
}

__device__ __forceinline__ float bf16_to_f32(u16 b) {
    return __uint_as_float(((u32)b) << 16);
}

__device__ __forceinline__ u16 load_u16_ro(const u8 *p) {
    /* All tensor data_offsets are 64-byte aligned and block strides (18, 22, 34) are even */
    return __ldg((const u16 *)p);
}

__device__ __forceinline__ float siluf_dev(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoidf_dev(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, 16));
    v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, 8));
    v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, 1));
    return v;
}

/* Warp-cooperative dot product of row `row` of quantized matrix W[rows, cols] with shared/global x[cols]. */
__device__ __forceinline__ float warp_dot_row(const u8 *W, u32 dtype, u32 row, u32 cols,
                                              const float *x, u32 lane) {
    float acc = 0.0f;
    if (dtype == DT_Q4_0) {
        u32 nblk = cols >> 5;
        const u8 *rp = W + ((u64)row * nblk) * 18ULL;
        u32 is_hi = lane >> 4;
        u32 sub   = lane & 15u;
        for (u32 b = 0; b < nblk; b++) {
            const u8 *bp = rp + (u64)b * 18ULL;
            float d = f16_to_f32(load_u16_ro(bp));
            u8 byte_v = bp[2u + sub];
            int q = is_hi ? ((int)(byte_v >> 4) - 8) : ((int)(byte_v & 0x0Fu) - 8);
            acc += (d * (float)q) * x[(b << 5) + lane];
        }
    } else if (dtype == DT_Q5_0) {
        u32 nblk = cols >> 5;
        const u8 *rp = W + ((u64)row * nblk) * 22ULL;
        u32 is_hi  = lane >> 4;
        u32 sub    = lane & 15u;
        u32 qh_idx = 2u + (lane >> 3);
        u32 qh_sh  = lane & 7u;
        for (u32 b = 0; b < nblk; b++) {
            const u8 *bp = rp + (u64)b * 22ULL;
            float d = f16_to_f32(load_u16_ro(bp));
            int hbit = ((int)((bp[qh_idx] >> qh_sh) & 1u)) << 4;
            u8 byte_v = bp[6u + sub];
            int q = (is_hi ? (int)(byte_v >> 4) : (int)(byte_v & 0x0Fu)) | hbit;
            acc += (d * (float)(q - 16)) * x[(b << 5) + lane];
        }
    } else if (dtype == DT_Q8_0) {
        u32 nblk = cols >> 5;
        const u8 *rp = W + ((u64)row * nblk) * 34ULL;
        for (u32 b = 0; b < nblk; b++) {
            const u8 *bp = rp + (u64)b * 34ULL;
            float d = f16_to_f32(load_u16_ro(bp));
            int q = (int)(i8)bp[2u + lane];
            acc += (d * (float)q) * x[(b << 5) + lane];
        }
    } else if (dtype == DT_F16) {
        const u16 *rp = ((const u16 *)W) + (u64)row * cols;
        for (u32 j = lane; j < cols; j += 32u) {
            acc += f16_to_f32(rp[j]) * x[j];
        }
    } else if (dtype == DT_BF16) {
        const u16 *rp = ((const u16 *)W) + (u64)row * cols;
        for (u32 j = lane; j < cols; j += 32u) {
            acc += bf16_to_f32(rp[j]) * x[j];
        }
    } else if (dtype == DT_F32) {
        const float *rp = ((const float *)W) + (u64)row * cols;
        for (u32 j = lane; j < cols; j += 32u) {
            acc += rp[j] * x[j];
        }
    }
    return warp_sum(acc);
}

__device__ __forceinline__ float dequant_elem(const u8 *W, u32 dtype, u32 row, u32 cols, u32 col) {
    if (dtype == DT_F32) {
        return ((const float *)W)[(u64)row * cols + col];
    } else if (dtype == DT_F16) {
        return f16_to_f32(((const u16 *)W)[(u64)row * cols + col]);
    } else if (dtype == DT_BF16) {
        return bf16_to_f32(((const u16 *)W)[(u64)row * cols + col]);
    } else if (dtype == DT_Q8_0) {
        u32 nblk = cols >> 5;
        u32 b = col >> 5, j = col & 31u;
        const u8 *bp = W + ((u64)row * nblk + b) * 34ULL;
        return f16_to_f32(load_u16_ro(bp)) * (float)(i8)bp[2u + j];
    } else if (dtype == DT_Q4_0) {
        u32 nblk = cols >> 5;
        u32 b = col >> 5, j = col & 31u;
        const u8 *bp = W + ((u64)row * nblk + b) * 18ULL;
        float d = f16_to_f32(load_u16_ro(bp));
        u8 v = bp[2u + (j & 15u)];
        int q = (j < 16u) ? ((int)(v & 0x0Fu) - 8) : ((int)(v >> 4) - 8);
        return d * (float)q;
    } else if (dtype == DT_Q5_0) {
        u32 nblk = cols >> 5;
        u32 b = col >> 5, j = col & 31u;
        const u8 *bp = W + ((u64)row * nblk + b) * 22ULL;
        float d = f16_to_f32(load_u16_ro(bp));
        int hbit = ((int)((bp[2u + (j >> 3)] >> (j & 7u)) & 1u)) << 4;
        u8 v = bp[6u + (j & 15u)];
        int q = ((j < 16u) ? (int)(v & 0x0Fu) : (int)(v >> 4)) | hbit;
        return d * (float)(q - 16);
    }
    return 0.0f;
}

/* ------------------------------------------------------------------ 1. General MatVec (shared x cache) */
/* Launch: blockDim=128 (4 warps = 4 rows/block), gridDim=(rows+3)/4 */
extern "C" __global__ void klm_matvec_k(
    float *y, const u8 *W, u32 dtype, const float *x, u32 rows, u32 cols)
{
    __shared__ float sh_x[1536];
    const float *xp = x;
    if (cols <= 1536u) {
        for (u32 j = threadIdx.x; j < cols; j += blockDim.x) sh_x[j] = x[j];
        __syncthreads();
        xp = sh_x;
    }
    u32 warp_id = threadIdx.x >> 5;
    u32 lane    = threadIdx.x & 31u;
    u32 row     = blockIdx.x * 4u + warp_id;
    if (row >= rows) return;
    float sum = warp_dot_row(W, dtype, row, cols, xp, lane);
    if (lane == 0u) y[row] = sum;
}

/* MatVec + bias add (for GDN-2 g_proj_1) */
extern "C" __global__ void klm_matvec_bias_k(
    float *y, const u8 *W, u32 dtype, const float *x,
    const u8 *bias, u32 b_dtype, u32 rows, u32 cols)
{
    __shared__ float sh_x[512];
    const float *xp = x;
    if (cols <= 512u) {
        for (u32 j = threadIdx.x; j < cols; j += blockDim.x) sh_x[j] = x[j];
        __syncthreads();
        xp = sh_x;
    }
    u32 warp_id = threadIdx.x >> 5;
    u32 lane    = threadIdx.x & 31u;
    u32 row     = blockIdx.x * 4u + warp_id;
    if (row >= rows) return;
    float sum = warp_dot_row(W, dtype, row, cols, xp, lane);
    if (lane == 0u) {
        float bv = 0.0f;
        if (b_dtype == DT_F32)       bv = ((const float *)bias)[row];
        else if (b_dtype == DT_BF16) bv = bf16_to_f32(((const u16 *)bias)[row]);
        else                         bv = f16_to_f32(((const u16 *)bias)[row]);
        y[row] = sum + bv;
    }
}

/* Fused 3x MatVec sharing input x (e.g. GDN-2 q/k/v_proj in 1 launch!) */
/* Launch: gridDim=( (r0+r1+r2 + 3)/4 ), blockDim=128 */
extern "C" __global__ void klm_matvec_3x_k(
    const float *x, u32 cols,
    float *y0, const u8 *W0, u32 dt0, u32 r0,
    float *y1, const u8 *W1, u32 dt1, u32 r1,
    float *y2, const u8 *W2, u32 dt2, u32 r2)
{
    __shared__ float sh_x[512];
    const float *xp = x;
    if (cols <= 512u) {
        for (u32 j = threadIdx.x; j < cols; j += blockDim.x) sh_x[j] = x[j];
        __syncthreads();
        xp = sh_x;
    }
    u32 warp_id = threadIdx.x >> 5;
    u32 lane    = threadIdx.x & 31u;
    u32 gid     = blockIdx.x * 4u + warp_id;
    if (gid < r0) {
        float s = warp_dot_row(W0, dt0, gid, cols, xp, lane);
        if (lane == 0u) y0[gid] = s;
    } else if (gid < r0 + r1) {
        u32 row = gid - r0;
        float s = warp_dot_row(W1, dt1, row, cols, xp, lane);
        if (lane == 0u) y1[row] = s;
    } else if (gid < r0 + r1 + r2) {
        u32 row = gid - r0 - r1;
        float s = warp_dot_row(W2, dt2, row, cols, xp, lane);
        if (lane == 0u) y2[row] = s;
    }
}

/* Fused 4x MatVec sharing input x (Attn q/k/v/gate OR GDN-2 f0/b/w/g0 in 1 launch!) */
extern "C" __global__ void klm_matvec_4x_k(
    const float *x, u32 cols,
    float *y0, const u8 *W0, u32 dt0, u32 r0,
    float *y1, const u8 *W1, u32 dt1, u32 r1,
    float *y2, const u8 *W2, u32 dt2, u32 r2,
    float *y3, const u8 *W3, u32 dt3, u32 r3)
{
    __shared__ float sh_x[512];
    const float *xp = x;
    if (cols <= 512u) {
        for (u32 j = threadIdx.x; j < cols; j += blockDim.x) sh_x[j] = x[j];
        __syncthreads();
        xp = sh_x;
    }
    u32 warp_id = threadIdx.x >> 5;
    u32 lane    = threadIdx.x & 31u;
    u32 gid     = blockIdx.x * 4u + warp_id;
    u32 b1 = r0;
    u32 b2 = b1 + r1;
    u32 b3 = b2 + r2;
    u32 b4 = b3 + r3;
    if (gid < b1) {
        float s = warp_dot_row(W0, dt0, gid, cols, xp, lane);
        if (lane == 0u) y0[gid] = s;
    } else if (gid < b2) {
        u32 row = gid - b1;
        float s = warp_dot_row(W1, dt1, row, cols, xp, lane);
        if (lane == 0u) y1[row] = s;
    } else if (gid < b3) {
        u32 row = gid - b2;
        float s = warp_dot_row(W2, dt2, row, cols, xp, lane);
        if (lane == 0u) y2[row] = s;
    } else if (gid < b4) {
        u32 row = gid - b3;
        float s = warp_dot_row(W3, dt3, row, cols, xp, lane);
        if (lane == 0u) y3[row] = s;
    }
}

/* Fused SwiGLU Gate + Up: out[r] = silu(W_gate[r] @ x) * (W_up[r] @ x) */
extern "C" __global__ void klm_matvec_swiglu_k(
    float *out, const u8 *W_gate, u32 dt_gate, const u8 *W_up, u32 dt_up,
    const float *x, u32 rows, u32 cols)
{
    __shared__ float sh_x[512];
    const float *xp = x;
    if (cols <= 512u) {
        for (u32 j = threadIdx.x; j < cols; j += blockDim.x) sh_x[j] = x[j];
        __syncthreads();
        xp = sh_x;
    }
    u32 warp_id = threadIdx.x >> 5;
    u32 lane    = threadIdx.x & 31u;
    u32 row     = blockIdx.x * 4u + warp_id;
    if (row >= rows) return;
    float g = warp_dot_row(W_gate, dt_gate, row, cols, xp, lane);
    float u = warp_dot_row(W_up,   dt_up,   row, cols, xp, lane);
    if (lane == 0u) out[row] = siluf_dev(g) * u;
}

/* ------------------------------------------------------------------ 2. Fused Embed + Exact N-Gram + ar_add(0, 1) */
extern "C" __global__ void klm_embed_ngram_k(
    const klm_step_params_t *params, i32 eos_id, u32 vocab_size, u32 D, float rms_eps,
    const u8 *embed_w, u32 embed_dt,
    const i32 *bigram_keys, u32 n_bigrams,
    const i64 *trigram_keys, u32 n_trigrams,
    const u8 *bigram_emb, u32 bemb_dt,
    const u8 *trigram_emb, u32 temb_dt,
    const u8 *bigram_proj, u32 bproj_dt,
    const u8 *trigram_proj, u32 tproj_dt,
    u32 ngram_dim,
    float *ar_values, float *ar_normed)
{
    __shared__ u32 sh_brow;
    __shared__ u32 sh_trow;
    __shared__ float sh_bemb[64];
    __shared__ float sh_temb[64];
    __shared__ float sh_red[8];

    i32 token_id = params->token_id;
    i32 prev1    = params->prev1;
    i32 prev2    = params->prev2;

    u32 tid = threadIdx.x;
    if (tid == 0u) {
        i32 p1 = prev1, p2 = prev2;
        if (p1 == eos_id) { p1 = 0; p2 = 0; }
        else if (p2 == eos_id) { p2 = 0; }
        i32 bkey = (i32)((i64)p1 * (i64)vocab_size + (i64)token_id);
        u32 lo = 0u, hi = n_bigrams;
        while (lo < hi) {
            u32 mid = lo + ((hi - lo) >> 1);
            if (bigram_keys[mid] < bkey) lo = mid + 1u;
            else hi = mid;
        }
        sh_brow = (lo < n_bigrams && bigram_keys[lo] == bkey) ? (lo + 1u) : 0u;
    } else if (tid == 1u) {
        i32 p1 = prev1, p2 = prev2;
        if (p1 == eos_id) { p1 = 0; p2 = 0; }
        else if (p2 == eos_id) { p2 = 0; }
        i64 V = (i64)vocab_size;
        i64 tkey = ((i64)p2 * V + (i64)p1) * V + (i64)token_id;
        u32 lo = 0u, hi = n_trigrams;
        while (lo < hi) {
            u32 mid = lo + ((hi - lo) >> 1);
            if (trigram_keys[mid] < tkey) lo = mid + 1u;
            else hi = mid;
        }
        sh_trow = (lo < n_trigrams && trigram_keys[lo] == tkey) ? (lo + 1u) : 0u;
    }
    __syncthreads();

    if (tid < ngram_dim) {
        sh_bemb[tid] = dequant_elem(bigram_emb,  bemb_dt, sh_brow, ngram_dim, tid);
        sh_temb[tid] = dequant_elem(trigram_emb, temb_dt, sh_trow, ngram_dim, tid);
    }
    __syncthreads();

    float e0 = (tid < D) ? dequant_elem(embed_w, embed_dt, (u32)token_id, D, tid) : 0.0f;
    float e1 = (tid + 256u < D) ? dequant_elem(embed_w, embed_dt, (u32)token_id, D, tid + 256u) : 0.0f;
    if (tid < D) ar_values[tid] = e0;
    if (tid + 256u < D) ar_values[tid + 256u] = e1;

    float ss = warp_sum(e0 * e0 + e1 * e1);
    if ((tid & 31u) == 0u) sh_red[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (int w = 0; w < 8; w++) tot += sh_red[w];
        sh_red[0] = rsqrtf(tot / (float)D + rms_eps);
    }
    __syncthreads();
    float inv0 = sh_red[0];
    __syncthreads();
    if (tid < D) ar_normed[tid] = e0 * inv0;
    if (tid + 256u < D) ar_normed[tid + 256u] = e1 * inv0;

    float ng0 = 0.0f, ng1 = 0.0f;
    if (tid < D) {
        for (u32 k = 0; k < ngram_dim; k++) {
            ng0 += dequant_elem(bigram_proj,  bproj_dt, tid, ngram_dim, k) * sh_bemb[k]
                 + dequant_elem(trigram_proj, tproj_dt, tid, ngram_dim, k) * sh_temb[k];
        }
        ar_values[D + tid] = ng0;
    }
    if (tid + 256u < D) {
        u32 r = tid + 256u;
        for (u32 k = 0; k < ngram_dim; k++) {
            ng1 += dequant_elem(bigram_proj,  bproj_dt, r, ngram_dim, k) * sh_bemb[k]
                 + dequant_elem(trigram_proj, tproj_dt, r, ngram_dim, k) * sh_temb[k];
        }
        ar_values[D + r] = ng1;
    }
    float ss1 = warp_sum(ng0 * ng0 + ng1 * ng1);
    if ((tid & 31u) == 0u) sh_red[tid >> 5] = ss1;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (int w = 0; w < 8; w++) tot += sh_red[w];
        sh_red[0] = rsqrtf(tot / (float)D + rms_eps);
    }
    __syncthreads();
    float inv1 = sh_red[0];
    if (tid < D) ar_normed[D + tid] = ng0 * inv1;
    if (tid + 256u < D) ar_normed[D + tid + 256u] = ng1 * inv1;
}

/* ------------------------------------------------------------------ 3. Fused AttnRes Mix + RMSNorm */
extern "C" __global__ void klm_ar_mix_rmsnorm_k(
    const float *ar_values, const float *ar_normed, const float *ar_queries,
    u32 n_sources, u32 consumer_idx, const float *partial,
    const float *norm_w, float *h_out, u32 D, float rms_eps)
{
    __shared__ float sh_q[512];
    __shared__ float sh_red[8];
    __shared__ float sh_logits[64];

    u32 tid  = threadIdx.x;
    u32 wid  = tid >> 5;
    u32 lane = tid & 31u;
    u32 d0   = tid;
    u32 d1   = tid + 256u;

    const float *q = ar_queries + (u64)consumer_idx * D;
    if (d0 < D) sh_q[d0] = q[d0];
    if (d1 < D) sh_q[d1] = q[d1];
    __syncthreads();

    /* Each of the 8 warps computes independent source dot products in parallel (zero inner barriers!) */
    for (u32 j = wid; j < n_sources; j += 8u) {
        const float *an = ar_normed + (u64)j * D;
        float acc = 0.0f;
        for (u32 k = lane; k < D; k += 32u) acc += an[k] * sh_q[k];
        float dot = warp_sum(acc);
        if (lane == 0u) sh_logits[j] = dot;
    }

    u32 total = n_sources;
    float p0 = 0.0f, p1 = 0.0f;
    if (partial != 0) {
        p0 = (d0 < D) ? partial[d0] : 0.0f;
        p1 = (d1 < D) ? partial[d1] : 0.0f;
        float pss = warp_sum(p0 * p0 + p1 * p1);
        if (lane == 0u) sh_red[wid] = pss;
        __syncthreads();
        if (tid == 0u) {
            float tot = 0.0f;
            for (int w = 0; w < 8; w++) tot += sh_red[w];
            sh_red[0] = rsqrtf(tot / (float)D + rms_eps);
        }
        __syncthreads();
        float pinv = sh_red[0];
        __syncthreads();
        float pdot = warp_sum((p0 * pinv) * ((d0 < D) ? sh_q[d0] : 0.0f) +
                              (p1 * pinv) * ((d1 < D) ? sh_q[d1] : 0.0f));
        if (lane == 0u) sh_red[wid] = pdot;
        __syncthreads();
        if (tid == 0u) {
            float tot = 0.0f;
            for (int w = 0; w < 8; w++) tot += sh_red[w];
            sh_logits[n_sources] = tot;
        }
        total = n_sources + 1u;
    }
    __syncthreads();

    if (tid == 0u) {
        float max_l = sh_logits[0];
        for (u32 j = 1; j < total; j++) max_l = fmaxf(max_l, sh_logits[j]);
        float sum_e = 0.0f;
        for (u32 j = 0; j < total; j++) {
            sh_logits[j] = expf(sh_logits[j] - max_l);
            sum_e += sh_logits[j];
        }
        float inv_e = 1.0f / sum_e;
        for (u32 j = 0; j < total; j++) sh_logits[j] *= inv_e;
    }
    __syncthreads();

    float x0 = 0.0f, x1 = 0.0f;
    for (u32 j = 0; j < n_sources; j++) {
        float w = sh_logits[j];
        const float *av = ar_values + (u64)j * D;
        if (d0 < D) x0 += w * av[d0];
        if (d1 < D) x1 += w * av[d1];
    }
    if (partial != 0) {
        float w = sh_logits[n_sources];
        x0 += w * p0;
        x1 += w * p1;
    }

    float xss = warp_sum(x0 * x0 + x1 * x1);
    if (lane == 0u) sh_red[wid] = xss;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (int w = 0; w < 8; w++) tot += sh_red[w];
        sh_red[0] = rsqrtf(tot / (float)D + rms_eps);
    }
    __syncthreads();
    float xinv = sh_red[0];
    if (d0 < D) h_out[d0] = x0 * xinv * norm_w[d0];
    if (d1 < D) h_out[d1] = x1 * xinv * norm_w[d1];
}

/* ------------------------------------------------------------------ 4. Fused Residual Add + ar_add */
extern "C" __global__ void klm_res_add_ar_k(
    float *out_buf, const float *ffn_out, float *ar_values, float *ar_normed,
    u32 slot, u32 D, float rms_eps)
{
    __shared__ float sh_red[8];
    u32 tid = threadIdx.x;
    u32 d0 = tid, d1 = tid + 256u;
    float v0 = (d0 < D) ? (out_buf[d0] + ffn_out[d0]) : 0.0f;
    float v1 = (d1 < D) ? (out_buf[d1] + ffn_out[d1]) : 0.0f;
    if (d0 < D) ar_values[(u64)slot * D + d0] = v0;
    if (d1 < D) ar_values[(u64)slot * D + d1] = v1;

    float ss = warp_sum(v0 * v0 + v1 * v1);
    if ((tid & 31u) == 0u) sh_red[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (int w = 0; w < 8; w++) tot += sh_red[w];
        sh_red[0] = rsqrtf(tot / (float)D + rms_eps);
    }
    __syncthreads();
    float inv = sh_red[0];
    if (d0 < D) ar_normed[(u64)slot * D + d0] = v0 * inv;
    if (d1 < D) ar_normed[(u64)slot * D + d1] = v1 * inv;
}

/* ------------------------------------------------------------------ 5. GDN-2 Short Causal Conv1d + SiLU (3x fused) */
extern "C" __global__ void klm_short_conv_3x_k(
    const klm_step_params_t *params,
    const float *q_in, const u8 *q_cw, u32 q_dt, float *q_out,
    const float *k_in, const u8 *k_cw, u32 k_dt, float *k_out,
    const float *v_in, const u8 *v_cw, u32 v_dt, float *v_out,
    float *conv_base, u32 inner)
{
    u32 doc_pos = params->doc_pos;
    u32 which = blockIdx.x;
    const float *in_vec = (which == 0u) ? q_in : ((which == 1u) ? k_in : v_in);
    const u8    *cw     = (which == 0u) ? q_cw : ((which == 1u) ? k_cw : v_cw);
    u32          dt     = (which == 0u) ? q_dt : ((which == 1u) ? k_dt : v_dt);
    float       *out_v  = (which == 0u) ? q_out: ((which == 1u) ? k_out: v_out);
    float       *win    = conv_base + (u64)which * 3u * inner;

    float *w0 = win;
    float *w1 = win + inner;
    float *w2 = win + 2u * inner;

    int v1 = (doc_pos >= 1u);
    int v2 = (doc_pos >= 2u);
    int v3 = (doc_pos >= 3u);

    for (u32 c = threadIdx.x; c < inner; c += blockDim.x) {
        float x = in_vec[c];
        float k0, k1, k2, k3;
        if (dt == DT_F32) {
            const float *kp = ((const float *)cw) + (u64)c * 4u;
            k0 = kp[0]; k1 = kp[1]; k2 = kp[2]; k3 = kp[3];
        } else if (dt == DT_BF16) {
            const u16 *kp = ((const u16 *)cw) + (u64)c * 4u;
            k0 = bf16_to_f32(kp[0]); k1 = bf16_to_f32(kp[1]);
            k2 = bf16_to_f32(kp[2]); k3 = bf16_to_f32(kp[3]);
        } else {
            const u16 *kp = ((const u16 *)cw) + (u64)c * 4u;
            k0 = f16_to_f32(kp[0]); k1 = f16_to_f32(kp[1]);
            k2 = f16_to_f32(kp[2]); k3 = f16_to_f32(kp[3]);
        }
        float acc = x * k3;
        if (v1) acc += w2[c] * k2;
        if (v2) acc += w1[c] * k1;
        if (v3) acc += w0[c] * k0;
        w0[c] = w1[c];
        w1[c] = w2[c];
        w2[c] = x;
        out_v[c] = siluf_dev(acc);
    }
}

/* ------------------------------------------------------------------ 6. GDN-2 Per-Head Recurrence (100% Coalesced) */
extern "C" __global__ void klm_gdn2_recurrence_k(
    const klm_step_params_t *params,
    const float *q_buf, const float *k_buf, const float *v_buf,
    const float *b_buf, const float *w_buf, const float *f_out, const float *g_out,
    const float *a_log, const float *dt_bias, const float *o_norm_w,
    float *state_base, float *x_out,
    u32 gK, float dfloor, float gdn_norm_eps)
{
    __shared__ float sh_q[128];
    __shared__ float sh_k[128];
    __shared__ float sh_df[128];
    __shared__ float sh_bk[128];
    __shared__ float sh_oh[128];
    __shared__ float sh_red[4];

    i32 starts = params->starts;
    u32 h = blockIdx.x;
    u32 c = threadIdx.x;
    u32 off = h * gK + c;

    float qv = q_buf[off];
    float kv = k_buf[off];
    float vv = v_buf[off];
    float bv = b_buf[off];
    float wv = w_buf[off];
    float fv = f_out[off];
    float gv = g_out[off];
    float db = dt_bias[off];

    float qss = warp_sum(qv * qv);
    float kss = warp_sum(kv * kv);
    if ((c & 31u) == 0u) sh_red[c >> 5] = qss;
    __syncthreads();
    if (c == 0u) sh_red[0] = rsqrtf((sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3]) + 1e-6f) * rsqrtf((float)gK);
    __syncthreads();
    qv *= sh_red[0];
    __syncthreads();

    if ((c & 31u) == 0u) sh_red[c >> 5] = kss;
    __syncthreads();
    if (c == 0u) sh_red[0] = rsqrtf((sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3]) + 1e-6f);
    __syncthreads();
    kv *= sh_red[0];
    __syncthreads();

    sh_q[c] = qv;
    sh_k[c] = kv;

    float df = 0.0f;
    if (!starts) {
        float al = a_log[h];
        float ceiling = logf(-dfloor);
        float s = fv + db;
        float log_act;
        if (s < -20.0f) {
            log_act = s;
        } else {
            float sp = (s > 20.0f) ? s : log1pf(expf(s));
            log_act = logf(sp);
        }
        float log_mag = al + log_act;
        float g = (log_mag >= ceiling) ? dfloor : -expf(log_mag);
        df = expf(g);
    }
    sh_df[c] = df;
    sh_bk[c] = sigmoidf_dev(bv) * kv;
    __syncthreads();

    float *S = state_base + (u64)h * gK * gK;

    float erase_c = 0.0f;
    for (u32 r = 0; r < gK; r++) {
        u32 idx = r * gK + c;
        float sv = S[idx] * sh_df[r];
        S[idx] = sv;
        erase_c += sh_bk[r] * sv;
    }

    float delta_c = sigmoidf_dev(wv) * vv - erase_c;

    float oh_c = 0.0f;
    for (u32 r = 0; r < gK; r++) {
        u32 idx = r * gK + c;
        float sv = S[idx] + sh_k[r] * delta_c;
        S[idx] = sv;
        oh_c += sh_q[r] * sv;
    }

    sh_oh[c] = oh_c;
    float oss = warp_sum(oh_c * oh_c);
    if ((c & 31u) == 0u) sh_red[c >> 5] = oss;
    __syncthreads();
    if (c == 0u) sh_red[0] = rsqrtf((sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3]) / (float)gK + gdn_norm_eps);
    __syncthreads();

    float o_normed = sh_oh[c] * sh_red[0] * o_norm_w[c];
    x_out[off] = o_normed * sigmoidf_dev(gv);
}

/* ------------------------------------------------------------------ 7. Attention Prep (value_mix, QK-Norm, RoPE, KV Write) */
extern "C" __global__ void klm_attn_prep_kv_k(
    const klm_step_params_t *params,
    float *q_buf, float *k_buf, float *v_buf, float *v_first, i32 is_first_attn,
    const u8 *value_mix, u32 vmix_dt,
    const float *q_norm_w, const float *k_norm_w,
    const float *rope_inv_freq, float rope_mscale,
    u32 nH, u32 nKV, u32 hd, float rms_eps,
    u8 *k_layer, u8 *v_layer, u64 kv_row_bytes, i32 kv_f32)
{
    __shared__ float sh_vmix[2];
    __shared__ float sh_qnorm[16];
    __shared__ float sh_knorm[8];

    u32 pos = params->pos;
    u32 tid = threadIdx.x;
    u32 kv_dim = nKV * hd;

    if (tid == 0u) {
        sh_vmix[0] = dequant_elem(value_mix, vmix_dt, 0u, 2u, 0u);
        sh_vmix[1] = dequant_elem(value_mix, vmix_dt, 0u, 2u, 1u);
    }
    __syncthreads();

    if (tid < kv_dim) {
        float vv = v_buf[tid];
        if (is_first_attn) v_first[tid] = vv;
        v_buf[tid] = sh_vmix[0] * vv + sh_vmix[1] * v_first[tid];
    }
    __syncthreads();

    for (u32 pass = 0; pass < 2u; pass++) {
        u32 h = pass * 4u + (tid / hd);
        u32 d = tid % hd;
        float qv = (h < nH) ? q_buf[h * hd + d] : 0.0f;
        float ws = warp_sum(qv * qv);
        u32 widx = (tid >> 5);
        if ((tid & 31u) == 0u) sh_qnorm[widx] = ws;
        __syncthreads();
        if (h < nH) {
            u32 h_base_w = (tid / hd) * (hd / 32u);
            float tot = sh_qnorm[h_base_w] + sh_qnorm[h_base_w + 1u];
            float inv = rsqrtf(tot / (float)hd + rms_eps);
            q_buf[h * hd + d] = qv * inv * q_norm_w[d];
        }
        __syncthreads();
    }

    u32 half = hd >> 1;
    if (tid < nH * half) {
        u32 h = tid / half;
        u32 d = tid % half;
        float ang = (float)pos * rope_inv_freq[d];
        float c = cosf(ang) * rope_mscale;
        float s = sinf(ang) * rope_mscale;
        float x1 = q_buf[h * hd + d];
        float x2 = q_buf[h * hd + d + half];
        q_buf[h * hd + d]        = x1 * c - x2 * s;
        q_buf[h * hd + d + half] = x2 * c + x1 * s;
    }

    {
        u32 h = tid / hd;
        u32 d = tid % hd;
        float kv = (tid < kv_dim) ? k_buf[h * hd + d] : 0.0f;
        float ws = warp_sum(kv * kv);
        if ((tid & 31u) == 0u) sh_knorm[tid >> 5] = ws;
        __syncthreads();
        if (tid < kv_dim) {
            u32 h_base_w = h * (hd / 32u);
            float tot = sh_knorm[h_base_w] + sh_knorm[h_base_w + 1u];
            float inv = rsqrtf(tot / (float)hd + rms_eps);
            k_buf[h * hd + d] = kv * inv * k_norm_w[d];
        }
    }
    __syncthreads();

    if (tid < nKV * half) {
        u32 h = tid / half;
        u32 d = tid % half;
        float ang = (float)pos * rope_inv_freq[d];
        float c = cosf(ang) * rope_mscale;
        float s = sinf(ang) * rope_mscale;
        float x1 = k_buf[h * hd + d];
        float x2 = k_buf[h * hd + d + half];
        k_buf[h * hd + d]        = x1 * c - x2 * s;
        k_buf[h * hd + d + half] = x2 * c + x1 * s;
    }
    __syncthreads();

    u8 *k_slot = k_layer + (u64)pos * kv_row_bytes;
    u8 *v_slot = v_layer + (u64)pos * kv_row_bytes;
    if (kv_f32) {
        if (tid < kv_dim) {
            ((float *)k_slot)[tid] = k_buf[tid];
            ((float *)v_slot)[tid] = v_buf[tid];
        }
    } else {
        u32 blk  = tid >> 5;
        u32 lane = tid & 31u;
        if (blk < (kv_dim >> 5)) {
            float kv = k_buf[tid];
            float ka = warp_max(fabsf(kv));
            ka = __shfl_sync(0xFFFFFFFFu, ka, 0);
            u16 kd_h = f32_to_f16(ka / 127.0f);
            float kd_r = f16_to_f32(kd_h);
            float kinv = (kd_r != 0.0f) ? (1.0f / kd_r) : 0.0f;
            int kq = __float2int_rn(kv * kinv);
            if (kq > 127) kq = 127;
            if (kq < -127) kq = -127;
            u8 *kb = k_slot + (u64)blk * 34ULL;
            if (lane == 0u) { kb[0] = (u8)(kd_h & 0xFFu); kb[1] = (u8)(kd_h >> 8); }
            kb[2u + lane] = (u8)(i8)kq;

            float vv = v_buf[tid];
            float va = warp_max(fabsf(vv));
            va = __shfl_sync(0xFFFFFFFFu, va, 0);
            u16 vd_h = f32_to_f16(va / 127.0f);
            float vd_r = f16_to_f32(vd_h);
            float vinv = (vd_r != 0.0f) ? (1.0f / vd_r) : 0.0f;
            int vq = __float2int_rn(vv * vinv);
            if (vq > 127) vq = 127;
            if (vq < -127) vq = -127;
            u8 *vb = v_slot + (u64)blk * 34ULL;
            if (lane == 0u) { vb[0] = (u8)(vd_h & 0xFFu); vb[1] = (u8)(vd_h >> 8); }
            vb[2u + lane] = (u8)(i8)vq;
        }
    }
}

/* ------------------------------------------------------------------ 8. GQA Online Flash-SDPA + Output Gate */
extern "C" __global__ void klm_gqa_sdpa_gate_k(
    const klm_step_params_t *params,
    const float *q_buf, const float *g_out, float *x_out,
    const u8 *k_layer, const u8 *v_layer, u64 kv_row_bytes, u64 head_kv_bytes,
    u32 nH, u32 nKV, u32 hd, i32 kv_f32)
{
    __shared__ float sh_w[2];
    __shared__ float sh_score;

    u32 t_start = params->t_start;
    u32 pos     = params->pos;

    u32 h = blockIdx.x;
    u32 d = threadIdx.x;
    u32 gqa_ratio = nH / nKV;
    u32 kvh = h / gqa_ratio;
    float inv_sqrt_hd = rsqrtf((float)hd);

    float qd = q_buf[h * hd + d];
    float acc_d = 0.0f;
    float max_s = -3.402823466e+38f;
    float sum_e = 0.0f;

    u32 blk_in_head = d >> 5;
    u32 lane_in_blk = d & 31u;

    for (u32 t = t_start; t <= pos; t++) {
        const u8 *kt = k_layer + (u64)t * kv_row_bytes + (u64)kvh * head_kv_bytes;
        float kd;
        if (kv_f32) {
            kd = ((const float *)kt)[d];
        } else {
            const u8 *kb = kt + (u64)blk_in_head * 34ULL;
            kd = f16_to_f32(load_u16_ro(kb)) * (float)(i8)kb[2u + lane_in_blk];
        }

        float ws = warp_sum(qd * kd);
        if (lane_in_blk == 0u) sh_w[blk_in_head] = ws;
        __syncthreads();
        if (d == 0u) sh_score = (sh_w[0] + sh_w[1]) * inv_sqrt_hd;
        __syncthreads();
        float s = sh_score;

        float new_max = fmaxf(max_s, s);
        float scale_old = (t == t_start) ? 0.0f : expf(max_s - new_max);
        float p = expf(s - new_max);
        sum_e = sum_e * scale_old + p;
        max_s = new_max;

        const u8 *vt = v_layer + (u64)t * kv_row_bytes + (u64)kvh * head_kv_bytes;
        float vd;
        if (kv_f32) {
            vd = ((const float *)vt)[d];
        } else {
            const u8 *vb = vt + (u64)blk_in_head * 34ULL;
            vd = f16_to_f32(load_u16_ro(vb)) * (float)(i8)vb[2u + lane_in_blk];
        }
        acc_d = acc_d * scale_old + p * vd;
    }

    float oh = acc_d / sum_e;
    x_out[h * hd + d] = oh * sigmoidf_dev(g_out[h * hd + d]);
}
