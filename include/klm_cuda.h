/*
 * klm_cuda.h - Dynamic Pure-C11 CUDA Driver API Backend for KLM-1.6-Chat.
 *
 * Loads nvcuda.dll (Windows) or libcuda.so.1 (Linux) dynamically at runtime ONLY
 * when -cuda / --cuda is passed. Zero CUDA SDK runtime DLL dependency on CPU-only
 * machines, zero VRAM allocated when inactive, and full GPU-resident forward pass
 * for Q4_0 / Q5_0 / Q8_0 / F16 / BF16 / F32 weights with exact numerical parity.
 */
#ifndef KLM_CUDA_H
#define KLM_CUDA_H

#include "klm_runtime.h"
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct klm_cuda_ctx_s klm_cuda_ctx_t;

/* Initialize CUDA on `device_id` (default 0), load PTX kernels, upload model weights
 * and allocate GPU KV/GDN/scratch buffers. Returns NULL on failure (prints reason to stderr). */
klm_cuda_ctx_t *klm_cuda_create(const klm_model_t *m, uint32_t max_ctx, bool kv_f32, int device_id);

/* Reset GDN-2 recurrent states & conv windows on GPU (mirrors klm_state_reset). */
void klm_cuda_reset(klm_cuda_ctx_t *ctx);

/* Execute one full KLM-1.6 forward token pass on GPU.
 * Writes st->logits when compute_logits == true (zero D2H copy during prefill!). */
int  klm_cuda_forward_token(klm_cuda_ctx_t *ctx, klm_state_t *st, int32_t token_id, bool compute_logits);

/* Print short human-readable GPU info string into buf (e.g. "Quadro P3200 (sm_61, 88.4 MB VRAM)"). */
void klm_cuda_info(const klm_cuda_ctx_t *ctx, char *buf, size_t cap);

/* Free all GPU memory and destroy CUDA context. */
void klm_cuda_free(klm_cuda_ctx_t *ctx);

#ifdef __cplusplus
}
#endif

#endif /* KLM_CUDA_H */
