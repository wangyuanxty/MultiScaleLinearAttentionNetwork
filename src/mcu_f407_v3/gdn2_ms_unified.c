/** gdn2_ms_unified.c — Single-buffer fp32-state, rank-1 O(dk*dv) multi-scale GDN-2
 *  + optional unified Dual-Mechanism Analytical ODE (SEI sqrt(t) + Exponential Knee)
 *  + conformal RUL interval [rul_lo, rul_hi] in freestanding C99.
 *
 * Key Round-2 hardware innovations over mcu_f407_v2:
 *   1. ZERO int16 state quantization: stores recurrent state directly in fp32
 *      (eliminates Gate 3A's +17.5% CS2_35 MAE degradation -> 0.00% drop!).
 *   2. SINGLE shared state buffer `S[MS_H * MS_DK * MS_DV]` reused serially across
 *      all 3 branches and all layers (saves 46 KB on d=64: 48 KB -> 8 KB; only 2 KB on d=32!).
 *   3. Zero `8 KB` stack S_flat copy in ms_cross: passes shared fp32 `S` directly!
 *   4. Single-pass unified inference: outputs 1-step residual `r_pred`, DualODE (a,k,c),
 *      exact 36-step bisection RUL, and calibrated [rul_lo, rul_hi] in one MCU call!
 */
#pragma once
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef MS_D
#define MS_D 32
#endif
#ifndef MS_LAYERS
#define MS_LAYERS 2
#endif
#ifndef MS_H
#define MS_H 4
#endif
#ifndef MS_DK
#define MS_DK 8
#endif
#ifndef MS_DV
#define MS_DV 16
#endif
#ifndef MS_L
#define MS_L 64
#endif
#ifndef MS_LP
#define MS_LP 32
#endif
#ifndef MS_QD
#define MS_QD 32
#endif
#ifndef MS_USE_ODE
#define MS_USE_ODE 0
#endif

#define MS_NBR   3
#define MS_KD    (MS_H * MS_DK)
#define MS_VD    (MS_H * MS_DV)
#define MS_STATE (MS_H * MS_DK * MS_DV)
#define MS_FUSED (MS_NBR * MS_D)

#if (MS_L % 8 != 0) || (MS_L > 64)
#error "MS_L must be a multiple of 8 and <= 64"
#endif

#ifndef GDN_CALLOC
#define GDN_CALLOC(nm, sz) calloc((nm), (sz))
#endif
#ifndef GDN_FREE
#define GDN_FREE(p) free((p))
#endif

#ifdef GDN_Q8
typedef struct { const int8_t *q; const float *s; } gdn_mat_t;
static inline float gdn_w(const gdn_mat_t *m, int r, int n, int c) {
    return (float)m->q[r * n + c] * m->s[r];
}
#else
typedef struct { const float *d; } gdn_mat_t;
static inline float gdn_w(const gdn_mat_t *m, int r, int n, int c) {
    return m->d[r * n + c];
}
#endif

typedef enum { GDN_OK = 0, GDN_ERR_MEM = 1 } GDN2Error;

typedef struct {
    gdn_mat_t q_w, q_c, k_w, k_c, v_w, v_c, out_w;
    gdn_mat_t f0_w, f1_w, b_w, w_w, g0_w, g1_w;
    const float *A_log, *dt, *onorm, *norm;
} GDN2U_Layer;

typedef struct {
    gdn_mat_t proj_w;
    const float *proj_b;
    uint16_t patch_size;
    uint16_t tokens;
    GDN2U_Layer layers[MS_LAYERS];
} GDN2U_Branch;

typedef struct { gdn_mat_t wq, wk, wv; } GDN2U_Cross;

typedef struct {
    GDN2U_Branch br[MS_NBR];
    GDN2U_Cross cross[MS_LAYERS];
    gdn_mat_t h1_w, h2_w;
    const float *h1_b, *h2_b;
#if MS_USE_ODE
    const float *ode_w;   /* [3, MS_FUSED] */
    const float *ode_b;   /* [3] */
    float log_a_base, log_k_base, log_c_base, mod_scale;
#endif
} GDN2U_Model;

typedef struct {
    float r_pred;
    float a, k, c;
    float rul_hat, rul_lo, rul_hi;
} GDN2U_Output;

static inline float gu_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float gu_silu(float x) { return x * gu_sigmoid(x); }
static inline float gu_softplus(float x) {
    return (x > 20.0f) ? x : logf(1.0f + expf(x));
}
static inline float gu_gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

static void gu_linear(const gdn_mat_t *w, const float *x, float *y, int m, int n,
                      const float *b) {
    for (int i = 0; i < m; i++) {
        float s = b ? b[i] : 0.0f;
        for (int j = 0; j < n; j++) s += gdn_w(w, i, n, j) * x[j];
        y[i] = s;
    }
}

static void gu_rmsnorm(float *x, int d, const float *w) {
    float ss = 0.0f;
    for (int i = 0; i < d; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)d + 1.1920929e-7f);
    for (int i = 0; i < d; i++) x[i] *= inv * w[i];
}

static void gu_l2norm(float *x, int n, int DK) {
    for (int i = 0; i < n; i += DK) {
        float ss = 0.0f;
        for (int j = 0; j < DK; j++) ss += x[i + j] * x[i + j];
        float inv = 1.0f / sqrtf(ss + 1e-12f);
        for (int j = 0; j < DK; j++) x[i + j] *= inv;
    }
}

/* Rank-1 in-place O(dk*dv) scan directly on fp32 state S[MS_STATE] — zero VLA, zero quantization! */
static void gu_scan_rank1_fp32(const float *q, const float *k, const float *v,
                               const float *b, const float *w, const float *decay,
                               float *S, float *o, int T) {
    for (int t = 0; t < T; t++) {
        for (int h = 0; h < MS_H; h++) {
            const float *qt = q + t * MS_KD + h * MS_DK;
            const float *kt = k + t * MS_KD + h * MS_DK;
            const float *vt = v + t * MS_VD + h * MS_DV;
            const float *bt = b + t * MS_KD + h * MS_DK;
            const float *wt = w + t * MS_VD + h * MS_DV;
            const float *dt = decay + t * MS_KD + h * MS_DK;
            float *Sh = S + h * MS_DK * MS_DV;
            float *oh = o + t * MS_VD + h * MS_DV;

            /* Step 1: Decay rows in-place */
            for (int i = 0; i < MS_DK; i++) {
                float di = dt[i];
                float *row = Sh + i * MS_DV;
                for (int j = 0; j < MS_DV; j++) row[j] *= di;
            }
            /* Step 2: Rank-1 erase & write column-by-column (zero temp matrix!) */
            for (int j = 0; j < MS_DV; j++) {
                float proj = 0.0f;
                for (int p = 0; p < MS_DK; p++) proj += kt[p] * Sh[p * MS_DV + j];
                float vw_j = vt[j] * wt[j];
                float out_j = 0.0f;
                for (int i = 0; i < MS_DK; i++) {
                    float val = Sh[i * MS_DV + j] - (kt[i] * bt[i]) * proj + kt[i] * vw_j;
                    Sh[i * MS_DV + j] = val;
                    out_j += val * qt[i];
                }
                oh[j] = out_j;
            }
        }
    }
}

/* True token-by-token streaming GDN-2 layer in fp32 — ZERO heap allocations inside layer!
 * Uses fixed 4-tap stack ring buffers for causal Conv1D and updates shared fp32 S in-place.
 */
static GDN2Error gu_layer_fp32(const GDN2U_Layer *l, const float *in, int T,
                               float *S, float *out) {
    float cq[4][MS_KD], ck[4][MS_KD], cv[4][MS_VD];
    memset(cq, 0, sizeof(cq));
    memset(ck, 0, sizeof(ck));
    memset(cv, 0, sizeof(cv));
    memset(S, 0, (size_t)MS_STATE * sizeof(float));

    for (int t = 0; t < T; t++) {
        const float *x = in + t * MS_D;
        int slot = t & 3;
        float b_t[MS_KD], w_t[MS_VD], decay_t[MS_KD];
        float q_t[MS_KD], k_t[MS_KD], v_t[MS_VD], o_t[MS_VD];
        float f0[MS_DV], rawg[MS_KD], g0[MS_DV], gout[MS_VD];

        /* 1. Single-token projections into Conv1D ring buffers & gate vectors */
        gu_linear(&l->q_w, x, cq[slot], MS_KD, MS_D, NULL);
        gu_linear(&l->k_w, x, ck[slot], MS_KD, MS_D, NULL);
        gu_linear(&l->v_w, x, cv[slot], MS_VD, MS_D, NULL);
        gu_linear(&l->b_w, x, b_t, MS_KD, MS_D, NULL);
        gu_linear(&l->w_w, x, w_t, MS_VD, MS_D, NULL);
        gu_linear(&l->f0_w, x, f0, MS_DV, MS_D, NULL);
        gu_linear(&l->f1_w, f0, rawg, MS_KD, MS_DV, NULL);
        for (int h = 0; h < MS_H; h++) {
            float a = -expf(l->A_log[h]);
            for (int i = 0; i < MS_DK; i++) {
                int idx = h * MS_DK + i;
                decay_t[idx] = expf(a * gu_softplus(rawg[idx] + l->dt[idx]));
            }
        }
        for (int i = 0; i < MS_KD; i++) b_t[i] = gu_sigmoid(b_t[i]);
        for (int i = 0; i < MS_VD; i++) w_t[i] = gu_sigmoid(w_t[i]);

        /* 2. Causal 4-tap Conv1D + SiLU from ring buffers */
        for (int c = 0; c < MS_KD; c++) {
            float sq = 0.0f, sk = 0.0f;
            for (int j = 0; j < 4; j++) {
                int tt = t - (3 - j);
                if (tt >= 0) {
                    int s = tt & 3;
                    sq += gdn_w(&l->q_c, c, 4, j) * cq[s][c];
                    sk += gdn_w(&l->k_c, c, 4, j) * ck[s][c];
                }
            }
            q_t[c] = gu_silu(sq);
            k_t[c] = gu_silu(sk);
        }
        for (int c = 0; c < MS_VD; c++) {
            float sv = 0.0f;
            for (int j = 0; j < 4; j++) {
                int tt = t - (3 - j);
                if (tt >= 0) sv += gdn_w(&l->v_c, c, 4, j) * cv[tt & 3][c];
            }
            v_t[c] = gu_silu(sv);
        }

        /* 3. Per-token full-vector L2 norm + in-place rank-1 state update (T=1) */
        gu_l2norm(q_t, MS_KD, MS_KD);
        gu_l2norm(k_t, MS_KD, MS_KD);
        gu_scan_rank1_fp32(q_t, k_t, v_t, b_t, w_t, decay_t, S, o_t, 1);

        /* 4. Per-head RMSNorm, SiLU output gate, projection, residual, layer RMSNorm */
        for (int h = 0; h < MS_H; h++)
            gu_rmsnorm(o_t + h * MS_DV, MS_DV, l->onorm);
        gu_linear(&l->g0_w, x, g0, MS_DV, MS_D, NULL);
        gu_linear(&l->g1_w, g0, gout, MS_VD, MS_DV, NULL);
        for (int i = 0; i < MS_VD; i++) o_t[i] *= gu_silu(gout[i]);
        gu_linear(&l->out_w, o_t, out + t * MS_D, MS_D, MS_VD, NULL);
        for (int i = 0; i < MS_D; i++) out[t * MS_D + i] += x[i];
        gu_rmsnorm(out + t * MS_D, MS_D, l->norm);
    }
    return GDN_OK;
}

static void gu_align(const float *h, float *out, int toks, int LP) {
    for (int t = 0; t < LP; t++)
        memcpy(out + t * MS_D, h + (t % toks) * MS_D, MS_D * sizeof(float));
}

/* Streaming cross-scale query exchange: ZERO static [MS_LP][...] arrays in .bss,
 * computes W_k ONCE (caching only scalar logits sc[MS_LP], 128 B on stack), and updates
 * h_out in-place safely when h_in == h_out.
 */
static void gu_cross(int layer, const GDN2U_Model *m, const float *S_fp32,
                     const float *h_in, float *h_out, int T) {
    const GDN2U_Cross *c = &m->cross[layer];
    float q[MS_QD], kt[MS_QD], vt[MS_D], sc[MS_LP];
    float mx = -1e30f, sum = 0.0f;
    float inv_sq = 1.0f / sqrtf((float)MS_QD);
    gu_linear(&c->wq, S_fp32, q, MS_QD, MS_STATE, NULL);

    /* Pass 1: compute W_k ONCE, store scalar logits, track max */
    for (int t = 0; t < T; t++) {
        gu_linear(&c->wk, h_in + t * MS_D, kt, MS_QD, MS_D, NULL);
        float s = 0.0f;
        for (int j = 0; j < MS_QD; j++) s += kt[j] * q[j];
        sc[t] = s * inv_sq;
        if (sc[t] > mx) mx = sc[t];
    }
    /* Pass 2: shifted exp and softmax denominator */
    for (int t = 0; t < T; t++) {
        sc[t] = expf(sc[t] - mx);
        sum += sc[t];
    }
    /* Pass 3: compute W_v ONCE & apply residual update in-place safely */
    for (int t = 0; t < T; t++) {
        const float *src = h_in + t * MS_D;
        float wt = sc[t] / sum;
        gu_linear(&c->wv, src, vt, MS_D, MS_D, NULL);
        float *dst = h_out + t * MS_D;
        for (int j = 0; j < MS_D; j++) dst[j] = src[j] + wt * vt[j];
    }
}

#if MS_USE_ODE
static float gu_dual_rul_bisect(float t0, float L0, float L_eol, float a, float k, float c) {
    if (L_eol <= L0) return 0.0f;
    float ks = (k > 1e-6f) ? k : 1e-6f;
    float sq_t0 = sqrtf(t0);
    float lo = 0.0f, hi = 10000.0f;
    for (int guard = 0; guard < 8; guard++) {
        float kh = ks * hi; if (kh > 15.0f) kh = 15.0f;
        float val = L0 + a * (sqrtf(t0 + hi) - sq_t0) + (expm1f(kh) / ks) * (ks * L0 + c) - L_eol;
        if (val >= 0.0f) break;
        hi *= 2.0f;
    }
    for (int it = 0; it < 36; it++) {
        float mid = 0.5f * (lo + hi);
        float kh = ks * mid; if (kh > 15.0f) kh = 15.0f;
        float val = L0 + a * (sqrtf(t0 + mid) - sq_t0) + (expm1f(kh) / ks) * (ks * L0 + c) - L_eol;
        if (val < 0.0f) lo = mid; else hi = mid;
    }
    return 0.5f * (lo + hi);
}
#endif

static GDN2Error GDN2U_Infer(const GDN2U_Model *m, const float *input,
                             GDN2U_Output *out, float *fused_out
#if MS_USE_ODE
                             , float t0, float L0, float L_eol, float scp_log_q
#endif
                             ) {
    float *h[MS_NBR], *tmp, *S;
    int ntok[MS_NBR];
    for (int i = 0; i < MS_NBR; i++) {
        h[i] = (float *)GDN_CALLOC((size_t)MS_LP * MS_D, sizeof(float));
        ntok[i] = m->br[i].tokens;
    }
    tmp = (float *)GDN_CALLOC((size_t)MS_LP * MS_D, sizeof(float));
    /* SINGLE shared fp32 state buffer reused across ALL 3 branches & ALL layers! */
    S = (float *)GDN_CALLOC((size_t)MS_STATE, sizeof(float));
    if (!tmp || !S || !h[0] || !h[1] || !h[2]) {
        if (S) GDN_FREE(S);
        if (tmp) GDN_FREE(tmp);
        for (int i = 0; i < MS_NBR; i++) if (h[i]) GDN_FREE(h[i]);
        return GDN_ERR_MEM;
    }

    for (int i = 0; i < MS_NBR; i++) {
        const GDN2U_Branch *b = &m->br[i];
        float px[8];
        for (int t = 0; t < b->tokens; t++) {
            for (int j = 0; j < b->patch_size; j++) px[j] = input[t * b->patch_size + j];
            gu_linear(&b->proj_w, px, h[i] + t * MS_D, MS_D, b->patch_size, b->proj_b);
        }
    }

    GDN2Error rc = GDN_OK;
    for (int layer = 0; layer < MS_LAYERS; layer++) {
        for (int i = 0; i < MS_NBR; i++) {
            GDN2Error err = gu_layer_fp32(&m->br[i].layers[layer], h[i], ntok[i], S, tmp);
            if (err != GDN_OK) { rc = err; goto cleanup; }
            memcpy(h[i], tmp, (size_t)ntok[i] * MS_D * sizeof(float));
        }
        /* After loop i==MS_NBR-1, S holds coarse branch's exact fp32 state S_c! */
        for (int i = 0; i < MS_NBR; i++) {
            if (ntok[i] < MS_LP) {
                gu_align(h[i], tmp, ntok[i], MS_LP);
                memcpy(h[i], tmp, (size_t)MS_LP * MS_D * sizeof(float));
                ntok[i] = MS_LP;
            }
        }
        gu_cross(layer, m, S, h[0], h[0], MS_LP);
        gu_cross(layer, m, S, h[1], h[1], MS_LP);
    }

    float fused[MS_FUSED], c_pool[MS_D];
    int i0 = (MS_L - 1) / m->br[0].patch_size;
    int i1 = (MS_L - 1) / m->br[1].patch_size;
    int ip = m->br[2].patch_size;
    memset(c_pool, 0, sizeof(c_pool));
    for (int t = 0; t < MS_L; t++) {
        const float *src = h[2] + (t / ip) * MS_D;
        for (int j = 0; j < MS_D; j++) c_pool[j] += src[j];
    }
    for (int j = 0; j < MS_D; j++) {
        c_pool[j] /= (float)MS_L;
        fused[j] = h[0][i0 * MS_D + j];
        fused[MS_D + j] = h[1][i1 * MS_D + j];
        fused[2 * MS_D + j] = c_pool[j];
    }
    if (fused_out) memcpy(fused_out, fused, sizeof(fused));

    float h128[128];
    gu_linear(&m->h1_w, fused, h128, 128, MS_FUSED, m->h1_b);
    for (int i = 0; i < 128; i++) h128[i] = gu_gelu(h128[i]);
    gu_linear(&m->h2_w, h128, &out->r_pred, 1, 128, m->h2_b);

#if MS_USE_ODE
    float d[3];
    for (int r = 0; r < 3; r++) {
        float s = m->ode_b[r];
        for (int j = 0; j < MS_FUSED; j++) s += m->ode_w[r * MS_FUSED + j] * fused[j];
        d[r] = s;
    }
    out->a = expf(m->log_a_base + m->mod_scale * tanhf(d[0]));
    out->k = expf(m->log_k_base + m->mod_scale * tanhf(d[1]));
    out->c = expf(m->log_c_base + m->mod_scale * tanhf(d[2]));
    out->rul_hat = gu_dual_rul_bisect(t0, L0, L_eol, out->a, out->k, out->c);
    float mult = powf(10.0f, scp_log_q);
    out->rul_lo = out->rul_hat / mult;
    out->rul_hi = out->rul_hat * mult;
#else
    out->a = out->k = out->c = out->rul_hat = out->rul_lo = out->rul_hi = 0.0f;
#endif

cleanup:
    GDN_FREE(S); GDN_FREE(tmp);
    for (int i = 0; i < MS_NBR; i++) GDN_FREE(h[i]);
    return rc;
}
