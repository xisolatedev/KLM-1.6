/*
 * klm_cuda.c - Dynamic Pure-C11 CUDA Driver API Backend with CUDA Graphs for KLM-1.6-Chat.
 *
 * Dynamically loads nvcuda.dll (Windows) / libcuda.so.1 (Linux/WSL) ONLY when
 * -cuda / --cuda is requested. Compiles cleanly as strict ISO C11 (-Wall -Wextra -Werror)
 * with zero CUDA SDK link-time dependency.
 *
 * Key optimizations:
 *   - Contiguous GPU weight slab + GPU-resident KV/GDN/AttnRes/scratch buffers (~87 MB Q4)
 *   - Fused 3x/4x projections + fused SwiGLU + fused AttnRes+RMSNorm + shared-memory x cache
 *   - 1-launch-per-token CUDA Graph capture (graph_prefill + graph_decode) eliminating
 *     Windows WDDM / driver per-kernel launch overhead (graceful fallback on older drivers)
 */
#include "klm_cuda.h"
#include "klm_cuda_ptx.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define CUDA_CALL  __stdcall
#define NVRTC_CALL __cdecl
typedef HMODULE dyn_lib_t;
static dyn_lib_t dyn_open(const char *name) { return LoadLibraryA(name); }
static void *dyn_sym(dyn_lib_t lib, const char *sym) {
    FARPROC p = GetProcAddress(lib, sym);
    void *out = NULL;
    memcpy(&out, &p, sizeof(out));
    return out;
}
static void dyn_close(dyn_lib_t lib) { if (lib) FreeLibrary(lib); }
#else
#include <dlfcn.h>
#define CUDA_CALL
#define NVRTC_CALL
typedef void *dyn_lib_t;
static dyn_lib_t dyn_open(const char *name) { return dlopen(name, RTLD_LAZY); }
static void *dyn_sym(dyn_lib_t lib, const char *sym) { return dlsym(lib, sym); }
static void dyn_close(dyn_lib_t lib) { if (lib) dlclose(lib); }
#endif

typedef int                CUresult;
typedef int                CUdevice;
typedef void              *CUcontext;
typedef void              *CUmodule;
typedef void              *CUfunction;
typedef void              *CUstream;
typedef void              *CUgraph;
typedef void              *CUgraphExec;
typedef void              *CUgraphNode;
typedef unsigned long long CUdeviceptr;

#define CUDA_SUCCESS 0
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR 75
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR 76
#define CU_STREAM_NON_BLOCKING 1u
#define CU_STREAM_CAPTURE_MODE_THREAD_LOCAL 1

typedef struct {
    int32_t  token_id;
    int32_t  prev1;
    int32_t  prev2;
    uint32_t pos;
    uint32_t doc_pos;
    uint32_t t_start;
    int32_t  starts;
    int32_t  _pad;
} klm_step_params_t;

typedef CUresult (CUDA_CALL *fn_cuInit)(unsigned int);
typedef CUresult (CUDA_CALL *fn_cuDeviceGetCount)(int *);
typedef CUresult (CUDA_CALL *fn_cuDeviceGet)(CUdevice *, int);
typedef CUresult (CUDA_CALL *fn_cuDeviceGetName)(char *, int, CUdevice);
typedef CUresult (CUDA_CALL *fn_cuDeviceTotalMem)(size_t *, CUdevice);
typedef CUresult (CUDA_CALL *fn_cuDeviceGetAttribute)(int *, int, CUdevice);
typedef CUresult (CUDA_CALL *fn_cuCtxCreate)(CUcontext *, unsigned int, CUdevice);
typedef CUresult (CUDA_CALL *fn_cuCtxDestroy)(CUcontext);
typedef CUresult (CUDA_CALL *fn_cuStreamCreate)(CUstream *, unsigned int);
typedef CUresult (CUDA_CALL *fn_cuStreamDestroy)(CUstream);
typedef CUresult (CUDA_CALL *fn_cuStreamSynchronize)(CUstream);
typedef CUresult (CUDA_CALL *fn_cuModuleLoadDataEx)(CUmodule *, const void *, unsigned int, void *, void **);
typedef CUresult (CUDA_CALL *fn_cuModuleUnload)(CUmodule);
typedef CUresult (CUDA_CALL *fn_cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
typedef CUresult (CUDA_CALL *fn_cuMemAlloc)(CUdeviceptr *, size_t);
typedef CUresult (CUDA_CALL *fn_cuMemFree)(CUdeviceptr);
typedef CUresult (CUDA_CALL *fn_cuMemAllocHost)(void **, size_t);
typedef CUresult (CUDA_CALL *fn_cuMemFreeHost)(void *);
typedef CUresult (CUDA_CALL *fn_cuMemsetD8Async)(CUdeviceptr, unsigned char, size_t, CUstream);
typedef CUresult (CUDA_CALL *fn_cuMemcpyHtoD)(CUdeviceptr, const void *, size_t);
typedef CUresult (CUDA_CALL *fn_cuMemcpyHtoDAsync)(CUdeviceptr, const void *, size_t, CUstream);
typedef CUresult (CUDA_CALL *fn_cuMemcpyDtoHAsync)(void *, CUdeviceptr, size_t, CUstream);
typedef CUresult (CUDA_CALL *fn_cuLaunchKernel)(
    CUfunction, unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, CUstream, void **, void **);
typedef CUresult (CUDA_CALL *fn_cuStreamBeginCapture)(CUstream, int);
typedef CUresult (CUDA_CALL *fn_cuStreamEndCapture)(CUstream, CUgraph *);
typedef CUresult (CUDA_CALL *fn_cuGraphInstantiateFlags)(CUgraphExec *, CUgraph, unsigned long long);
typedef CUresult (CUDA_CALL *fn_cuGraphInstantiateV2)(CUgraphExec *, CUgraph, CUgraphNode *, char *, size_t);
typedef CUresult (CUDA_CALL *fn_cuGraphLaunch)(CUgraphExec, CUstream);
typedef CUresult (CUDA_CALL *fn_cuGraphDestroy)(CUgraph);
typedef CUresult (CUDA_CALL *fn_cuGraphExecDestroy)(CUgraphExec);

typedef struct {
    dyn_lib_t lib;
    fn_cuInit                 cuInit;
    fn_cuDeviceGetCount       cuDeviceGetCount;
    fn_cuDeviceGet            cuDeviceGet;
    fn_cuDeviceGetName        cuDeviceGetName;
    fn_cuDeviceTotalMem       cuDeviceTotalMem;
    fn_cuDeviceGetAttribute   cuDeviceGetAttribute;
    fn_cuCtxCreate            cuCtxCreate;
    fn_cuCtxDestroy           cuCtxDestroy;
    fn_cuStreamCreate         cuStreamCreate;
    fn_cuStreamDestroy        cuStreamDestroy;
    fn_cuStreamSynchronize    cuStreamSynchronize;
    fn_cuModuleLoadDataEx     cuModuleLoadDataEx;
    fn_cuModuleUnload         cuModuleUnload;
    fn_cuModuleGetFunction    cuModuleGetFunction;
    fn_cuMemAlloc             cuMemAlloc;
    fn_cuMemFree              cuMemFree;
    fn_cuMemAllocHost         cuMemAllocHost;
    fn_cuMemFreeHost          cuMemFreeHost;
    fn_cuMemsetD8Async        cuMemsetD8Async;
    fn_cuMemcpyHtoD           cuMemcpyHtoD;
    fn_cuMemcpyHtoDAsync      cuMemcpyHtoDAsync;
    fn_cuMemcpyDtoHAsync      cuMemcpyDtoHAsync;
    fn_cuLaunchKernel         cuLaunchKernel;
    /* Optional CUDA Graph entry points */
    fn_cuStreamBeginCapture   cuStreamBeginCapture;
    fn_cuStreamEndCapture     cuStreamEndCapture;
    fn_cuGraphInstantiateFlags cuGraphInstantiateFlags;
    fn_cuGraphInstantiateV2   cuGraphInstantiateV2;
    fn_cuGraphLaunch          cuGraphLaunch;
    fn_cuGraphDestroy         cuGraphDestroy;
    fn_cuGraphExecDestroy     cuGraphExecDestroy;
} cuda_api_t;

#define KLM_PARAMS_RING_SZ 256u

struct klm_cuda_ctx_s {
    cuda_api_t          api;
    const klm_model_t  *model;
    CUdevice            dev;
    CUcontext           cu_ctx;
    CUstream            stream;
    CUmodule            mod;

    /* Kernel entry points */
    CUfunction k_matvec;
    CUfunction k_matvec_bias;
    CUfunction k_matvec_3x;
    CUfunction k_matvec_4x;
    CUfunction k_matvec_swiglu;
    CUfunction k_embed_ngram;
    CUfunction k_ar_mix_rmsnorm;
    CUfunction k_res_add_ar;
    CUfunction k_short_conv_3x;
    CUfunction k_gdn2_rec;
    CUfunction k_attn_prep_kv;
    CUfunction k_gqa_sdpa_gate;

    /* Captured CUDA Graphs (prefill + decode) */
    bool        use_graphs;
    CUgraphExec graph_prefill;
    CUgraphExec graph_decode;

    /* Pinned host buffers */
    klm_step_params_t *h_params_ring;
    uint32_t           ring_idx;
    float             *h_logits;

    /* Device identity & telemetry */
    char     dev_name[128];
    int      cc_major;
    int      cc_minor;
    size_t   total_vram_bytes;
    size_t   weights_vram_bytes;
    size_t   state_vram_bytes;

    /* GPU weight slab */
    uintptr_t   weights_host_base;
    CUdeviceptr d_weights;
    CUdeviceptr d_ar_queries;
    CUdeviceptr d_rope_inv_freq;

    /* GPU execution state slab */
    uint32_t    max_ctx;
    bool        kv_f32;
    size_t      kv_row_bytes;
    size_t      kv_layer_bytes;
    size_t      gdn_state_bytes;
    size_t      gdn_conv_bytes;
    uint32_t    doc_start_pos;

    CUdeviceptr d_state_base;
    CUdeviceptr d_params;
    CUdeviceptr d_gdn_states;
    CUdeviceptr d_gdn_conv_win;
    CUdeviceptr d_kv_cache;
    CUdeviceptr d_ar_values;
    CUdeviceptr d_ar_normed;
    CUdeviceptr d_v_first;
    CUdeviceptr d_h_buf;
    CUdeviceptr d_q_raw;
    CUdeviceptr d_k_raw;
    CUdeviceptr d_v_raw;
    CUdeviceptr d_q_buf;
    CUdeviceptr d_k_buf;
    CUdeviceptr d_v_buf;
    CUdeviceptr d_b_buf;
    CUdeviceptr d_w_buf;
    CUdeviceptr d_f_mid;
    CUdeviceptr d_f_out;
    CUdeviceptr d_g_mid;
    CUdeviceptr d_g_out;
    CUdeviceptr d_x_buf;
    CUdeviceptr d_out_buf;
    CUdeviceptr d_ffn_gate;
    CUdeviceptr d_ffn_out;
    CUdeviceptr d_logits;
};

static inline size_t align256(size_t x) { return (x + 255u) & ~(size_t)255u; }

static inline CUdeviceptr d_tensor_ptr(const klm_cuda_ctx_t *ctx, const klm_tensor_t *t) {
    uintptr_t p = (uintptr_t)t->data;
    return ctx->d_weights + (CUdeviceptr)(p - ctx->weights_host_base);
}

static int load_cuda_api(cuda_api_t *a) {
    memset(a, 0, sizeof(*a));
#ifdef _WIN32
    a->lib = dyn_open("nvcuda.dll");
#else
    a->lib = dyn_open("libcuda.so.1");
    if (!a->lib) a->lib = dyn_open("libcuda.so");
#endif
    if (!a->lib) {
        fprintf(stderr, "[CUDA] NVIDIA driver library not found (nvcuda.dll / libcuda.so.1)\n");
        return -1;
    }

#define LOAD_SYM(field, name) do { \
    void *_p = dyn_sym(a->lib, name); \
    if (!_p) { fprintf(stderr, "[CUDA] missing symbol '%s'\n", name); dyn_close(a->lib); a->lib = NULL; return -1; } \
    memcpy(&a->field, &_p, sizeof(_p)); \
} while (0)

#define LOAD_OPT(field, name) do { \
    void *_p = dyn_sym(a->lib, name); \
    if (_p) memcpy(&a->field, &_p, sizeof(_p)); \
} while (0)

    LOAD_SYM(cuInit,               "cuInit");
    LOAD_SYM(cuDeviceGetCount,     "cuDeviceGetCount");
    LOAD_SYM(cuDeviceGet,          "cuDeviceGet");
    LOAD_SYM(cuDeviceGetName,      "cuDeviceGetName");
    LOAD_SYM(cuDeviceTotalMem,     "cuDeviceTotalMem_v2");
    LOAD_SYM(cuDeviceGetAttribute, "cuDeviceGetAttribute");
    LOAD_SYM(cuCtxCreate,          "cuCtxCreate_v2");
    LOAD_SYM(cuCtxDestroy,         "cuCtxDestroy_v2");
    LOAD_SYM(cuStreamCreate,       "cuStreamCreate");
    LOAD_SYM(cuStreamDestroy,      "cuStreamDestroy_v2");
    LOAD_SYM(cuStreamSynchronize,  "cuStreamSynchronize");
    LOAD_SYM(cuModuleLoadDataEx,   "cuModuleLoadDataEx");
    LOAD_SYM(cuModuleUnload,       "cuModuleUnload");
    LOAD_SYM(cuModuleGetFunction,  "cuModuleGetFunction");
    LOAD_SYM(cuMemAlloc,           "cuMemAlloc_v2");
    LOAD_SYM(cuMemFree,            "cuMemFree_v2");
    LOAD_SYM(cuMemAllocHost,       "cuMemAllocHost_v2");
    LOAD_SYM(cuMemFreeHost,        "cuMemFreeHost");
    LOAD_SYM(cuMemsetD8Async,      "cuMemsetD8Async");
    LOAD_SYM(cuMemcpyHtoD,         "cuMemcpyHtoD_v2");
    LOAD_SYM(cuMemcpyHtoDAsync,    "cuMemcpyHtoDAsync_v2");
    LOAD_SYM(cuMemcpyDtoHAsync,    "cuMemcpyDtoHAsync_v2");
    LOAD_SYM(cuLaunchKernel,       "cuLaunchKernel");

    LOAD_OPT(cuStreamBeginCapture,    "cuStreamBeginCapture_v2");
    LOAD_OPT(cuStreamEndCapture,      "cuStreamEndCapture");
    LOAD_OPT(cuGraphInstantiateFlags, "cuGraphInstantiateWithFlags");
    LOAD_OPT(cuGraphInstantiateV2,    "cuGraphInstantiate_v2");
    LOAD_OPT(cuGraphLaunch,           "cuGraphLaunch");
    LOAD_OPT(cuGraphDestroy,          "cuGraphDestroy");
    LOAD_OPT(cuGraphExecDestroy,      "cuGraphExecDestroy");
#undef LOAD_SYM
#undef LOAD_OPT
    return 0;
}

static char *compile_with_nvrtc(int cc_major, int cc_minor) {
    typedef void *nvrtcProgram;
    typedef int (NVRTC_CALL *fn_create)(nvrtcProgram *, const char *, const char *, int, const char *const *, const char *const *);
    typedef int (NVRTC_CALL *fn_compile)(nvrtcProgram, int, const char *const *);
    typedef int (NVRTC_CALL *fn_get_sz)(nvrtcProgram, size_t *);
    typedef int (NVRTC_CALL *fn_get_ptx)(nvrtcProgram, char *);
    typedef int (NVRTC_CALL *fn_destroy)(nvrtcProgram *);

    const char *candidates[] = {
#ifdef _WIN32
        "nvrtc64_120_0.dll", "nvrtc64_112_0.dll", "nvrtc64_118_0.dll",
        "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.4\\bin\\nvrtc64_120_0.dll",
        "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.6\\bin\\nvrtc64_120_0.dll",
        "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.8\\bin\\nvrtc64_120_0.dll",
#else
        "libnvrtc.so", "libnvrtc.so.12", "libnvrtc.so.11.2",
#endif
        NULL
    };
    dyn_lib_t lib = NULL;
    for (int i = 0; candidates[i]; i++) {
        lib = dyn_open(candidates[i]);
        if (lib) break;
    }
    if (!lib) return NULL;

    fn_create  p_create  = NULL;
    fn_compile p_compile = NULL;
    fn_get_sz  p_get_sz  = NULL;
    fn_get_ptx p_get_ptx = NULL;
    fn_destroy p_destroy = NULL;
    void *s0 = dyn_sym(lib, "nvrtcCreateProgram");
    void *s1 = dyn_sym(lib, "nvrtcCompileProgram");
    void *s2 = dyn_sym(lib, "nvrtcGetPTXSize");
    void *s3 = dyn_sym(lib, "nvrtcGetPTX");
    void *s4 = dyn_sym(lib, "nvrtcDestroyProgram");
    if (!s0 || !s1 || !s2 || !s3 || !s4) { dyn_close(lib); return NULL; }
    memcpy(&p_create,  &s0, sizeof(s0));
    memcpy(&p_compile, &s1, sizeof(s1));
    memcpy(&p_get_sz,  &s2, sizeof(s2));
    memcpy(&p_get_ptx, &s3, sizeof(s3));
    memcpy(&p_destroy, &s4, sizeof(s4));

    nvrtcProgram prog = NULL;
    if (p_create(&prog, KLM_CUDA_KERNELS_SRC, "klm_cuda_kernels.cu", 0, NULL, NULL) != 0) {
        dyn_close(lib);
        return NULL;
    }
    char arch_opt[64];
    snprintf(arch_opt, sizeof(arch_opt), "--gpu-architecture=compute_%d%d", cc_major, cc_minor);
    const char *opts[] = { arch_opt };
    int rc = p_compile(prog, 1, opts);
    char *ptx = NULL;
    if (rc == 0) {
        size_t sz = 0;
        if (p_get_sz(prog, &sz) == 0 && sz > 0) {
            ptx = (char *)malloc(sz + 1);
            if (ptx) {
                if (p_get_ptx(prog, ptx) == 0) ptx[sz] = '\0';
                else { free(ptx); ptx = NULL; }
            }
        }
    }
    p_destroy(&prog);
    dyn_close(lib);
    return ptx;
}

/* Kernel dispatch helpers */
static inline void launch_matvec(klm_cuda_ctx_t *ctx, CUdeviceptr d_y,
                                 const klm_tensor_t *W, CUdeviceptr d_x) {
    CUdeviceptr d_W = d_tensor_ptr(ctx, W);
    uint32_t dt   = W->dtype;
    uint32_t rows = W->shape[0];
    uint32_t cols = W->shape[1];
    unsigned int grid = (rows + 3u) / 4u;
    void *args[] = { &d_y, &d_W, &dt, &d_x, &rows, &cols };
    ctx->api.cuLaunchKernel(ctx->k_matvec, grid, 1, 1, 128, 1, 1, 0, ctx->stream, args, NULL);
}

static inline void launch_matvec_3x(klm_cuda_ctx_t *ctx, CUdeviceptr d_x, uint32_t cols,
                                    CUdeviceptr y0, const klm_tensor_t *W0,
                                    CUdeviceptr y1, const klm_tensor_t *W1,
                                    CUdeviceptr y2, const klm_tensor_t *W2) {
    CUdeviceptr d0 = d_tensor_ptr(ctx, W0), d1 = d_tensor_ptr(ctx, W1), d2 = d_tensor_ptr(ctx, W2);
    uint32_t dt0 = W0->dtype, dt1 = W1->dtype, dt2 = W2->dtype;
    uint32_t r0  = W0->shape[0], r1 = W1->shape[0], r2 = W2->shape[0];
    unsigned int grid = (r0 + r1 + r2 + 3u) / 4u;
    void *args[] = { &d_x, &cols, &y0, &d0, &dt0, &r0, &y1, &d1, &dt1, &r1, &y2, &d2, &dt2, &r2 };
    ctx->api.cuLaunchKernel(ctx->k_matvec_3x, grid, 1, 1, 128, 1, 1, 0, ctx->stream, args, NULL);
}

static inline void launch_matvec_4x(klm_cuda_ctx_t *ctx, CUdeviceptr d_x, uint32_t cols,
                                    CUdeviceptr y0, const klm_tensor_t *W0,
                                    CUdeviceptr y1, const klm_tensor_t *W1,
                                    CUdeviceptr y2, const klm_tensor_t *W2,
                                    CUdeviceptr y3, const klm_tensor_t *W3) {
    CUdeviceptr d0 = d_tensor_ptr(ctx, W0), d1 = d_tensor_ptr(ctx, W1);
    CUdeviceptr d2 = d_tensor_ptr(ctx, W2), d3 = d_tensor_ptr(ctx, W3);
    uint32_t dt0 = W0->dtype, dt1 = W1->dtype, dt2 = W2->dtype, dt3 = W3->dtype;
    uint32_t r0  = W0->shape[0], r1 = W1->shape[0], r2 = W2->shape[0], r3 = W3->shape[0];
    unsigned int grid = (r0 + r1 + r2 + r3 + 3u) / 4u;
    void *args[] = {
        &d_x, &cols,
        &y0, &d0, &dt0, &r0, &y1, &d1, &dt1, &r1,
        &y2, &d2, &dt2, &r2, &y3, &d3, &dt3, &r3
    };
    ctx->api.cuLaunchKernel(ctx->k_matvec_4x, grid, 1, 1, 128, 1, 1, 0, ctx->stream, args, NULL);
}

static inline void launch_ar_mix_rmsnorm(klm_cuda_ctx_t *ctx, uint32_t n_sources,
                                         uint32_t consumer_idx, CUdeviceptr d_partial,
                                         const klm_tensor_t *norm_w, CUdeviceptr d_out) {
    CUdeviceptr d_nw = d_tensor_ptr(ctx, norm_w);
    uint32_t D = ctx->model->hdr.hidden_size;
    float eps  = ctx->model->hdr.rms_eps;
    void *args[] = {
        &ctx->d_ar_values, &ctx->d_ar_normed, &ctx->d_ar_queries,
        &n_sources, &consumer_idx, &d_partial, &d_nw, &d_out, &D, &eps
    };
    ctx->api.cuLaunchKernel(ctx->k_ar_mix_rmsnorm, 1, 1, 1, 256, 1, 1, 0, ctx->stream, args, NULL);
}

/* Record or execute the complete 24-layer forward pass onto ctx->stream. */
static void enqueue_forward_pass(klm_cuda_ctx_t *ctx, bool compute_logits) {
    const klm_model_t *m = ctx->model;
    const klm_header_t *hdr = &m->hdr;
    uint32_t D = hdr->hidden_size;
    uint32_t L = hdr->num_layers;
    uint32_t I = hdr->intermediate_size;
    uint32_t gH = hdr->gdn_heads;
    uint32_t gK = hdr->gdn_head_dim;
    uint32_t inner = gH * gK;

    /* 1. Fused Embed + Exact N-gram memory + ar_add(0, 1) */
    {
        int32_t eos  = (int32_t)hdr->eos_token_id;
        uint32_t V   = hdr->vocab_size;
        float eps    = hdr->rms_eps;
        CUdeviceptr d_emb  = d_tensor_ptr(ctx, &m->embed);        uint32_t dt_emb = m->embed.dtype;
        CUdeviceptr d_bk   = d_tensor_ptr(ctx, &m->bigram_keys);  uint32_t nb     = hdr->n_bigrams;
        CUdeviceptr d_tk   = d_tensor_ptr(ctx, &m->trigram_keys); uint32_t nt     = hdr->n_trigrams;
        CUdeviceptr d_be   = d_tensor_ptr(ctx, &m->bigram_emb);   uint32_t dt_be  = m->bigram_emb.dtype;
        CUdeviceptr d_te   = d_tensor_ptr(ctx, &m->trigram_emb);  uint32_t dt_te  = m->trigram_emb.dtype;
        CUdeviceptr d_bp   = d_tensor_ptr(ctx, &m->bigram_proj);  uint32_t dt_bp  = m->bigram_proj.dtype;
        CUdeviceptr d_tp   = d_tensor_ptr(ctx, &m->trigram_proj); uint32_t dt_tp  = m->trigram_proj.dtype;
        uint32_t ngd       = hdr->ngram_dim;
        void *args[] = {
            &ctx->d_params, &eos, &V, &D, &eps,
            &d_emb, &dt_emb, &d_bk, &nb, &d_tk, &nt,
            &d_be, &dt_be, &d_te, &dt_te, &d_bp, &dt_bp, &d_tp, &dt_tp, &ngd,
            &ctx->d_ar_values, &ctx->d_ar_normed
        };
        ctx->api.cuLaunchKernel(ctx->k_embed_ngram, 1, 1, 1, 256, 1, 1, 0, ctx->stream, args, NULL);
    }

    uint32_t n_sources = 2;
    bool v_first_set = false;

    for (uint32_t i = 0; i < L; i++) {
        const klm_block_weights_t *bw = &m->blocks[i];

        launch_ar_mix_rmsnorm(ctx, n_sources, 2u * i, 0, &bw->mixer_norm, ctx->d_h_buf);

        if (bw->is_attention) {
            int32_t aid = m->attn_layer_id[i];
            int32_t is_first = (!v_first_set) ? 1 : 0;
            v_first_set = true;

            /* Fused Q + K + V + Gate projection in 1 kernel launch */
            launch_matvec_4x(ctx, ctx->d_h_buf, D,
                             ctx->d_q_buf, &bw->q_proj,
                             ctx->d_k_buf, &bw->k_proj,
                             ctx->d_v_buf, &bw->v_proj,
                             ctx->d_g_out, &bw->gate_proj);

            CUdeviceptr d_k_layer = ctx->d_kv_cache + (CUdeviceptr)((size_t)(2 * aid)     * ctx->kv_layer_bytes);
            CUdeviceptr d_v_layer = ctx->d_kv_cache + (CUdeviceptr)((size_t)(2 * aid + 1) * ctx->kv_layer_bytes);

            {
                CUdeviceptr d_vm = d_tensor_ptr(ctx, &bw->value_mix);
                uint32_t dt_vm   = bw->value_mix.dtype;
                CUdeviceptr d_qn = d_tensor_ptr(ctx, &bw->q_norm);
                CUdeviceptr d_kn = d_tensor_ptr(ctx, &bw->k_norm);
                float mscale     = m->rope_mscale;
                uint32_t nH      = hdr->num_heads;
                uint32_t nKV     = hdr->num_kv_heads;
                uint32_t hd      = hdr->head_dim;
                float eps        = hdr->rms_eps;
                uint64_t kv_rb   = (uint64_t)ctx->kv_row_bytes;
                int32_t kv_f32_i = ctx->kv_f32 ? 1 : 0;
                void *args[] = {
                    &ctx->d_params,
                    &ctx->d_q_buf, &ctx->d_k_buf, &ctx->d_v_buf, &ctx->d_v_first, &is_first,
                    &d_vm, &dt_vm, &d_qn, &d_kn, &ctx->d_rope_inv_freq, &mscale,
                    &nH, &nKV, &hd, &eps, &d_k_layer, &d_v_layer, &kv_rb, &kv_f32_i
                };
                ctx->api.cuLaunchKernel(ctx->k_attn_prep_kv, 1, 1, 1, 256, 1, 1, 0, ctx->stream, args, NULL);
            }

            {
                uint32_t nH      = hdr->num_heads;
                uint32_t nKV     = hdr->num_kv_heads;
                uint32_t hd      = hdr->head_dim;
                uint64_t kv_rb   = (uint64_t)ctx->kv_row_bytes;
                uint64_t hkv_b   = ctx->kv_f32 ? ((uint64_t)hd * sizeof(float))
                                               : ((uint64_t)(hd / 32u) * sizeof(klm_q8_0_t));
                int32_t kv_f32_i = ctx->kv_f32 ? 1 : 0;
                void *args[] = {
                    &ctx->d_params,
                    &ctx->d_q_buf, &ctx->d_g_out, &ctx->d_x_buf,
                    &d_k_layer, &d_v_layer, &kv_rb, &hkv_b,
                    &nH, &nKV, &hd, &kv_f32_i
                };
                ctx->api.cuLaunchKernel(ctx->k_gqa_sdpa_gate, nH, 1, 1, hd, 1, 1, 0, ctx->stream, args, NULL);
            }

            launch_matvec(ctx, ctx->d_out_buf, &bw->o_proj, ctx->d_x_buf);
        } else {
            int32_t gid = m->gdn_layer_id[i];

            /* Fused Q + K + V projection in 1 launch */
            launch_matvec_3x(ctx, ctx->d_h_buf, D,
                             ctx->d_q_raw, &bw->q_proj,
                             ctx->d_k_raw, &bw->k_proj,
                             ctx->d_v_raw, &bw->v_proj);

            {
                CUdeviceptr d_qcw = d_tensor_ptr(ctx, &bw->q_conv1d); uint32_t dt_q = bw->q_conv1d.dtype;
                CUdeviceptr d_kcw = d_tensor_ptr(ctx, &bw->k_conv1d); uint32_t dt_k = bw->k_conv1d.dtype;
                CUdeviceptr d_vcw = d_tensor_ptr(ctx, &bw->v_conv1d); uint32_t dt_v = bw->v_conv1d.dtype;
                CUdeviceptr d_cbase = ctx->d_gdn_conv_win + (CUdeviceptr)((size_t)gid * 3u * (hdr->conv_kernel - 1u) * inner * sizeof(float));
                void *args[] = {
                    &ctx->d_params,
                    &ctx->d_q_raw, &d_qcw, &dt_q, &ctx->d_q_buf,
                    &ctx->d_k_raw, &d_kcw, &dt_k, &ctx->d_k_buf,
                    &ctx->d_v_raw, &d_vcw, &dt_v, &ctx->d_v_buf,
                    &d_cbase, &inner
                };
                ctx->api.cuLaunchKernel(ctx->k_short_conv_3x, 3, 1, 1, 256, 1, 1, 0, ctx->stream, args, NULL);
            }

            /* Fused f_proj_0 + b_proj + w_proj + g_proj_0 in 1 launch */
            launch_matvec_4x(ctx, ctx->d_h_buf, D,
                             ctx->d_f_mid, &bw->f_proj_0,
                             ctx->d_b_buf, &bw->b_proj,
                             ctx->d_w_buf, &bw->w_proj,
                             ctx->d_g_mid, &bw->g_proj_0);

            launch_matvec(ctx, ctx->d_f_out, &bw->f_proj_1, ctx->d_f_mid);
            {
                CUdeviceptr d_gw = d_tensor_ptr(ctx, &bw->g_proj_1_w);
                uint32_t dt_gw   = bw->g_proj_1_w.dtype;
                CUdeviceptr d_gb = d_tensor_ptr(ctx, &bw->g_proj_1_b);
                uint32_t dt_gb   = bw->g_proj_1_b.dtype;
                uint32_t rows    = bw->g_proj_1_w.shape[0];
                uint32_t cols    = bw->g_proj_1_w.shape[1];
                unsigned int grid = (rows + 3u) / 4u;
                void *args[] = { &ctx->d_g_out, &d_gw, &dt_gw, &ctx->d_g_mid, &d_gb, &dt_gb, &rows, &cols };
                ctx->api.cuLaunchKernel(ctx->k_matvec_bias, grid, 1, 1, 128, 1, 1, 0, ctx->stream, args, NULL);
            }

            {
                CUdeviceptr d_al  = d_tensor_ptr(ctx, &bw->A_log);
                CUdeviceptr d_dtb = d_tensor_ptr(ctx, &bw->dt_bias);
                CUdeviceptr d_on  = d_tensor_ptr(ctx, &bw->o_norm);
                CUdeviceptr d_sb  = ctx->d_gdn_states + (CUdeviceptr)((size_t)gid * gH * gK * gK * sizeof(float));
                float dfloor      = hdr->decay_floor;
                float gdn_eps     = hdr->gdn_norm_eps;
                void *args[] = {
                    &ctx->d_params,
                    &ctx->d_q_buf, &ctx->d_k_buf, &ctx->d_v_buf,
                    &ctx->d_b_buf, &ctx->d_w_buf, &ctx->d_f_out, &ctx->d_g_out,
                    &d_al, &d_dtb, &d_on, &d_sb, &ctx->d_x_buf,
                    &gK, &dfloor, &gdn_eps
                };
                ctx->api.cuLaunchKernel(ctx->k_gdn2_rec, gH, 1, 1, gK, 1, 1, 0, ctx->stream, args, NULL);
            }

            launch_matvec(ctx, ctx->d_out_buf, &bw->o_proj, ctx->d_x_buf);
        }

        launch_ar_mix_rmsnorm(ctx, n_sources, 2u * i + 1u, ctx->d_out_buf, &bw->ffn_norm, ctx->d_h_buf);

        {
            CUdeviceptr d_wg = d_tensor_ptr(ctx, &bw->ffn_gate); uint32_t dt_wg = bw->ffn_gate.dtype;
            CUdeviceptr d_wu = d_tensor_ptr(ctx, &bw->ffn_up);   uint32_t dt_wu = bw->ffn_up.dtype;
            unsigned int grid = (I + 3u) / 4u;
            void *args[] = { &ctx->d_ffn_gate, &d_wg, &dt_wg, &d_wu, &dt_wu, &ctx->d_h_buf, &I, &D };
            ctx->api.cuLaunchKernel(ctx->k_matvec_swiglu, grid, 1, 1, 128, 1, 1, 0, ctx->stream, args, NULL);
        }
        launch_matvec(ctx, ctx->d_ffn_out, &bw->ffn_down, ctx->d_ffn_gate);

        {
            uint32_t slot = n_sources++;
            float eps = hdr->rms_eps;
            void *args[] = {
                &ctx->d_out_buf, &ctx->d_ffn_out, &ctx->d_ar_values, &ctx->d_ar_normed,
                &slot, &D, &eps
            };
            ctx->api.cuLaunchKernel(ctx->k_res_add_ar, 1, 1, 1, 256, 1, 1, 0, ctx->stream, args, NULL);
        }
    }

    if (compute_logits) {
        launch_ar_mix_rmsnorm(ctx, n_sources, 2u * L, 0, &m->norm, ctx->d_h_buf);
        launch_matvec(ctx, ctx->d_logits, &m->embed, ctx->d_h_buf);
        ctx->api.cuMemcpyDtoHAsync(ctx->h_logits, ctx->d_logits,
                                   (size_t)hdr->vocab_size * sizeof(float), ctx->stream);
    }
}

static CUgraphExec capture_forward_graph(klm_cuda_ctx_t *ctx, bool compute_logits) {
    cuda_api_t *a = &ctx->api;
    if (!a->cuStreamBeginCapture || !a->cuStreamEndCapture || !a->cuGraphLaunch ||
        (!a->cuGraphInstantiateFlags && !a->cuGraphInstantiateV2)) {
        return NULL;
    }
    if (a->cuStreamBeginCapture(ctx->stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) != CUDA_SUCCESS) {
        return NULL;
    }
    enqueue_forward_pass(ctx, compute_logits);
    CUgraph graph = NULL;
    if (a->cuStreamEndCapture(ctx->stream, &graph) != CUDA_SUCCESS || !graph) {
        return NULL;
    }
    CUgraphExec exec = NULL;
    CUresult ir = CUDA_SUCCESS;
    if (a->cuGraphInstantiateFlags) {
        ir = a->cuGraphInstantiateFlags(&exec, graph, 0ULL);
    } else {
        ir = a->cuGraphInstantiateV2(&exec, graph, NULL, NULL, 0);
    }
    if (a->cuGraphDestroy) a->cuGraphDestroy(graph);
    if (ir != CUDA_SUCCESS) return NULL;
    return exec;
}

klm_cuda_ctx_t *klm_cuda_create(const klm_model_t *m, uint32_t max_ctx, bool kv_f32, int device_id) {
    if (!m || !m->mmap_base) return NULL;
    klm_cuda_ctx_t *ctx = (klm_cuda_ctx_t *)calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;
    ctx->model   = m;
    ctx->max_ctx = max_ctx;
    ctx->kv_f32  = kv_f32;

    if (load_cuda_api(&ctx->api) != 0) {
        free(ctx);
        return NULL;
    }

    cuda_api_t *a = &ctx->api;
    if (a->cuInit(0) != CUDA_SUCCESS) {
        fprintf(stderr, "[CUDA] cuInit failed\n");
        klm_cuda_free(ctx);
        return NULL;
    }
    int count = 0;
    if (a->cuDeviceGetCount(&count) != CUDA_SUCCESS || count <= 0) {
        fprintf(stderr, "[CUDA] no CUDA-capable NVIDIA GPUs detected\n");
        klm_cuda_free(ctx);
        return NULL;
    }
    if (device_id < 0 || device_id >= count) device_id = 0;
    if (a->cuDeviceGet(&ctx->dev, device_id) != CUDA_SUCCESS) {
        fprintf(stderr, "[CUDA] cuDeviceGet(%d) failed\n", device_id);
        klm_cuda_free(ctx);
        return NULL;
    }
    a->cuDeviceGetName(ctx->dev_name, (int)sizeof(ctx->dev_name), ctx->dev);
    a->cuDeviceTotalMem(&ctx->total_vram_bytes, ctx->dev);
    a->cuDeviceGetAttribute(&ctx->cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, ctx->dev);
    a->cuDeviceGetAttribute(&ctx->cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, ctx->dev);

    if (a->cuCtxCreate(&ctx->cu_ctx, 1u, ctx->dev) != CUDA_SUCCESS) { /* CU_CTX_SCHED_SPIN */
        if (a->cuCtxCreate(&ctx->cu_ctx, 0u, ctx->dev) != CUDA_SUCCESS) {
            fprintf(stderr, "[CUDA] cuCtxCreate failed on %s\n", ctx->dev_name);
            klm_cuda_free(ctx);
            return NULL;
        }
    }
    if (a->cuStreamCreate(&ctx->stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) {
        fprintf(stderr, "[CUDA] cuStreamCreate failed\n");
        klm_cuda_free(ctx);
        return NULL;
    }

    CUresult mr = a->cuModuleLoadDataEx(&ctx->mod, KLM_CUDA_KERNELS_PTX, 0, NULL, NULL);
    if (mr != CUDA_SUCCESS) {
        char *jit_ptx = compile_with_nvrtc(ctx->cc_major, ctx->cc_minor);
        if (jit_ptx) {
            mr = a->cuModuleLoadDataEx(&ctx->mod, jit_ptx, 0, NULL, NULL);
            free(jit_ptx);
        }
        if (mr != CUDA_SUCCESS) {
            fprintf(stderr, "[CUDA] failed to load PTX kernels (err=%d); update NVIDIA driver or install CUDA NVRTC\n", mr);
            klm_cuda_free(ctx);
            return NULL;
        }
    }

#define GET_FN(field, name) do { \
    if (a->cuModuleGetFunction(&ctx->field, ctx->mod, name) != CUDA_SUCCESS) { \
        fprintf(stderr, "[CUDA] failed to locate kernel '%s'\n", name); \
        klm_cuda_free(ctx); return NULL; \
    } \
} while (0)

    GET_FN(k_matvec,         "klm_matvec_k");
    GET_FN(k_matvec_bias,    "klm_matvec_bias_k");
    GET_FN(k_matvec_3x,      "klm_matvec_3x_k");
    GET_FN(k_matvec_4x,      "klm_matvec_4x_k");
    GET_FN(k_matvec_swiglu,  "klm_matvec_swiglu_k");
    GET_FN(k_embed_ngram,    "klm_embed_ngram_k");
    GET_FN(k_ar_mix_rmsnorm, "klm_ar_mix_rmsnorm_k");
    GET_FN(k_res_add_ar,     "klm_res_add_ar_k");
    GET_FN(k_short_conv_3x,  "klm_short_conv_3x_k");
    GET_FN(k_gdn2_rec,       "klm_gdn2_recurrence_k");
    GET_FN(k_attn_prep_kv,   "klm_attn_prep_kv_k");
    GET_FN(k_gqa_sdpa_gate,  "klm_gqa_sdpa_gate_k");
#undef GET_FN

    /* Upload model mmap payload as one contiguous VRAM slab */
    ctx->weights_host_base  = (uintptr_t)m->mmap_base;
    ctx->weights_vram_bytes = m->mmap_size;
    if (a->cuMemAlloc(&ctx->d_weights, m->mmap_size) != CUDA_SUCCESS ||
        a->cuMemcpyHtoD(ctx->d_weights, m->mmap_base, m->mmap_size) != CUDA_SUCCESS) {
        fprintf(stderr, "[CUDA] failed to upload %.2f MB weights to GPU VRAM\n", (double)m->mmap_size / 1e6);
        klm_cuda_free(ctx);
        return NULL;
    }

    const klm_header_t *h = &m->hdr;
    size_t arq_bytes  = (size_t)(2u * h->num_layers + 1u) * h->hidden_size * sizeof(float);
    size_t rope_bytes = (size_t)(h->head_dim / 2u) * sizeof(float);
    if (a->cuMemAlloc(&ctx->d_ar_queries, arq_bytes) != CUDA_SUCCESS ||
        a->cuMemcpyHtoD(ctx->d_ar_queries, m->ar_queries, arq_bytes) != CUDA_SUCCESS ||
        a->cuMemAlloc(&ctx->d_rope_inv_freq, rope_bytes) != CUDA_SUCCESS ||
        a->cuMemcpyHtoD(ctx->d_rope_inv_freq, m->rope_inv_freq, rope_bytes) != CUDA_SUCCESS) {
        fprintf(stderr, "[CUDA] failed to upload AttnRes/RoPE tables to GPU\n");
        klm_cuda_free(ctx);
        return NULL;
    }
    ctx->weights_vram_bytes += arq_bytes + rope_bytes;

    /* Allocate pinned host ring buffer for step params & logits */
    if (a->cuMemAllocHost((void **)&ctx->h_params_ring, KLM_PARAMS_RING_SZ * sizeof(klm_step_params_t)) != CUDA_SUCCESS ||
        a->cuMemAllocHost((void **)&ctx->h_logits, (size_t)h->vocab_size * sizeof(float)) != CUDA_SUCCESS) {
        fprintf(stderr, "[CUDA] failed to allocate pinned host transfer buffers\n");
        klm_cuda_free(ctx);
        return NULL;
    }

    /* Allocate single contiguous GPU execution state slab */
    uint32_t D      = h->hidden_size;
    uint32_t L      = h->num_layers;
    uint32_t I      = h->intermediate_size;
    uint32_t gH     = h->gdn_heads;
    uint32_t gK     = h->gdn_head_dim;
    uint32_t inner  = gH * gK;
    uint32_t kv_dim = h->num_kv_heads * h->head_dim;

    size_t params_bytes  = align256(sizeof(klm_step_params_t));
    ctx->gdn_state_bytes = align256((size_t)m->num_gdn_layers * gH * gK * gK * sizeof(float));
    ctx->gdn_conv_bytes  = align256((size_t)m->num_gdn_layers * 3u * (h->conv_kernel - 1u) * inner * sizeof(float));
    ctx->kv_row_bytes    = kv_f32 ? ((size_t)kv_dim * sizeof(float))
                                  : ((size_t)(kv_dim / 32u) * sizeof(klm_q8_0_t));
    ctx->kv_layer_bytes  = (size_t)max_ctx * ctx->kv_row_bytes;
    size_t kv_total      = align256((size_t)m->num_attn_layers * 2u * ctx->kv_layer_bytes);
    size_t ar_bytes      = align256((size_t)(L + 2u) * D * sizeof(float));
    size_t vec_D         = align256((size_t)D * sizeof(float));
    size_t vec_kv        = align256((size_t)kv_dim * sizeof(float));
    size_t vec_gK        = align256((size_t)gK * sizeof(float));
    size_t vec_I         = align256((size_t)I * sizeof(float));
    size_t logits_bytes  = align256((size_t)h->vocab_size * sizeof(float));

    size_t total_st = params_bytes + ctx->gdn_state_bytes + ctx->gdn_conv_bytes + kv_total
                    + 2u * ar_bytes + vec_kv
                    + 14u * vec_D + 2u * vec_gK + vec_I + logits_bytes;
    ctx->state_vram_bytes = total_st;

    if (a->cuMemAlloc(&ctx->d_state_base, total_st) != CUDA_SUCCESS) {
        fprintf(stderr, "[CUDA] failed to allocate %.2f MB GPU state slab\n", (double)total_st / 1e6);
        klm_cuda_free(ctx);
        return NULL;
    }

    CUdeviceptr p = ctx->d_state_base;
    ctx->d_params       = p; p += params_bytes;
    ctx->d_gdn_states   = p; p += ctx->gdn_state_bytes;
    ctx->d_gdn_conv_win = p; p += ctx->gdn_conv_bytes;
    ctx->d_kv_cache     = p; p += kv_total;
    ctx->d_ar_values    = p; p += ar_bytes;
    ctx->d_ar_normed    = p; p += ar_bytes;
    ctx->d_v_first      = p; p += vec_kv;
    ctx->d_h_buf        = p; p += vec_D;
    ctx->d_q_raw        = p; p += vec_D;
    ctx->d_k_raw        = p; p += vec_D;
    ctx->d_v_raw        = p; p += vec_D;
    ctx->d_q_buf        = p; p += vec_D;
    ctx->d_k_buf        = p; p += vec_D;
    ctx->d_v_buf        = p; p += vec_D;
    ctx->d_b_buf        = p; p += vec_D;
    ctx->d_w_buf        = p; p += vec_D;
    ctx->d_f_out        = p; p += vec_D;
    ctx->d_g_out        = p; p += vec_D;
    ctx->d_x_buf        = p; p += vec_D;
    ctx->d_out_buf      = p; p += vec_D;
    ctx->d_ffn_out      = p; p += vec_D;
    ctx->d_f_mid        = p; p += vec_gK;
    ctx->d_g_mid        = p; p += vec_gK;
    ctx->d_ffn_gate     = p; p += vec_I;
    ctx->d_logits       = p; p += logits_bytes;

    /* Capture prefill & decode CUDA Graphs once (falls back gracefully if unavailable) */
    ctx->graph_prefill = capture_forward_graph(ctx, false);
    ctx->graph_decode  = capture_forward_graph(ctx, true);
    ctx->use_graphs    = (ctx->graph_prefill != NULL && ctx->graph_decode != NULL);

    klm_cuda_reset(ctx);
    return ctx;
}

void klm_cuda_info(const klm_cuda_ctx_t *ctx, char *buf, size_t cap) {
    if (!ctx || !buf || cap == 0) return;
    double used_mb = (double)(ctx->weights_vram_bytes + ctx->state_vram_bytes) / (1024.0 * 1024.0);
    double tot_mb  = (double)ctx->total_vram_bytes / (1024.0 * 1024.0);
    snprintf(buf, cap, "%s (sm_%d%d, %.1f/%.0f MB VRAM%s)",
             ctx->dev_name, ctx->cc_major, ctx->cc_minor, used_mb, tot_mb,
             ctx->use_graphs ? ", CUDA Graphs" : "");
}

void klm_cuda_reset(klm_cuda_ctx_t *ctx) {
    if (!ctx) return;
    ctx->doc_start_pos = 0;
    ctx->api.cuMemsetD8Async(ctx->d_gdn_states,   0, ctx->gdn_state_bytes, ctx->stream);
    ctx->api.cuMemsetD8Async(ctx->d_gdn_conv_win, 0, ctx->gdn_conv_bytes,  ctx->stream);
}

void klm_cuda_free(klm_cuda_ctx_t *ctx) {
    if (!ctx) return;
    cuda_api_t *a = &ctx->api;
    if (a->lib) {
        if (ctx->graph_decode  && a->cuGraphExecDestroy) a->cuGraphExecDestroy(ctx->graph_decode);
        if (ctx->graph_prefill && a->cuGraphExecDestroy) a->cuGraphExecDestroy(ctx->graph_prefill);
        if (ctx->h_logits)        a->cuMemFreeHost(ctx->h_logits);
        if (ctx->h_params_ring)   a->cuMemFreeHost(ctx->h_params_ring);
        if (ctx->d_state_base)    a->cuMemFree(ctx->d_state_base);
        if (ctx->d_rope_inv_freq) a->cuMemFree(ctx->d_rope_inv_freq);
        if (ctx->d_ar_queries)    a->cuMemFree(ctx->d_ar_queries);
        if (ctx->d_weights)       a->cuMemFree(ctx->d_weights);
        if (ctx->mod)             a->cuModuleUnload(ctx->mod);
        if (ctx->stream)          a->cuStreamDestroy(ctx->stream);
        if (ctx->cu_ctx)          a->cuCtxDestroy(ctx->cu_ctx);
        dyn_close(a->lib);
    }
    free(ctx);
}

int klm_cuda_forward_token(klm_cuda_ctx_t *ctx, klm_state_t *st, int32_t token_id, bool compute_logits) {
    const klm_model_t *m = ctx->model;
    const klm_header_t *hdr = &m->hdr;
    if (st->pos >= st->max_ctx) return -1;
    if (token_id < 0 || (uint32_t)token_id >= hdr->vocab_size) token_id = (int32_t)hdr->pad_token_id;

    bool starts = (st->pos == 0) || (st->hist[1] == (int32_t)hdr->eos_token_id);
    if (starts) {
        st->doc_id++;
        st->doc_pos = 0;
        ctx->doc_start_pos = st->pos;
    } else {
        st->doc_pos++;
    }
    st->doc_ids[st->pos] = st->doc_id;

    uint32_t slot = (ctx->ring_idx++) & (KLM_PARAMS_RING_SZ - 1u);
    klm_step_params_t *hp = &ctx->h_params_ring[slot];
    hp->token_id = token_id;
    hp->prev1    = st->hist[1];
    hp->prev2    = st->hist[0];
    hp->pos      = st->pos;
    hp->doc_pos  = st->doc_pos;
    hp->t_start  = ctx->doc_start_pos;
    hp->starts   = starts ? 1 : 0;
    hp->_pad     = 0;

    st->hist[0] = st->hist[1];
    st->hist[1] = token_id;
    st->pos++;

    ctx->api.cuMemcpyHtoDAsync(ctx->d_params, hp, sizeof(*hp), ctx->stream);

    if (ctx->use_graphs) {
        CUgraphExec g = compute_logits ? ctx->graph_decode : ctx->graph_prefill;
        if (ctx->api.cuGraphLaunch(g, ctx->stream) != CUDA_SUCCESS) return -2;
    } else {
        enqueue_forward_pass(ctx, compute_logits);
    }

    if (compute_logits) {
        if (ctx->api.cuStreamSynchronize(ctx->stream) != CUDA_SUCCESS) return -2;
        memcpy(st->logits, ctx->h_logits, (size_t)hdr->vocab_size * sizeof(float));
    }
    return 0;
}
