/* Host C99 full-trajectory parity + exact ARM 32-bit CCM peak-heap measurement.
 * Usage: host_traj_v3 <wins.bin> <r_outs.bin> [single_out.txt]
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

/* Mirror model_main_v3.c 8-byte-aligned bump allocator with ARM 32-bit block_t header (8 B). */
typedef struct trk_blk { size_t arm_sz; size_t hdr_host; struct trk_blk *next; } trk_blk_t;
static size_t g_arm_off = 0, g_arm_peak = 0;
typedef struct trk_node { void *ptr; size_t arm_sz; struct trk_node *next; } trk_node_t;
static trk_node_t *g_live = NULL, *g_freelist = NULL;

static void *trk_calloc(size_t nm, size_t sz) {
    size_t n = (nm * sz + 7u) & ~7u;
    trk_node_t **pp = &g_freelist;
    while (*pp) {
        trk_node_t *b = *pp;
        if (b->arm_sz >= n) {
            *pp = b->next;
            b->next = g_live;
            g_live = b;
            memset(b->ptr, 0, n);
            return b->ptr;
        }
        pp = &b->next;
    }
    void *p = calloc(1, n ? n : 8u);
    if (!p) return NULL;
    g_arm_off += 8u + n;  /* ARM Cortex-M4 sizeof(block_t) == 8 */
    if (g_arm_off > g_arm_peak) g_arm_peak = g_arm_off;
    trk_node_t *node = (trk_node_t *)malloc(sizeof(trk_node_t));
    node->ptr = p;
    node->arm_sz = n;
    node->next = g_live;
    g_live = node;
    return p;
}

static void trk_free(void *p) {
    if (!p) return;
    trk_node_t **pp = &g_live;
    while (*pp) {
        if ((*pp)->ptr == p) {
            trk_node_t *b = *pp;
            *pp = b->next;
            b->next = g_freelist;
            g_freelist = b;
            return;
        }
        pp = &(*pp)->next;
    }
}

#define GDN_CALLOC(nm, sz) trk_calloc((nm), (sz))
#define GDN_FREE(p)        trk_free((p))

#include "gdn2_ms_unified.c"
#include MODEL_HDR

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s wins.bin r_outs.bin [single_out.txt]\n", argv[0]); return 2; }
    static GDN2U_Model m;
    model_init_v3(&m);

    /* Single reference call (for bit-parity, ODE, and exact CCM heap verification) */
    if (argc >= 4) {
        float ref_in[MS_L] = { MODEL_TEST_INPUT };
        GDN2U_Output o;
        g_arm_off = 0; g_arm_peak = 0;
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
#if MS_USE_ODE
        GDN2Error err = GDN2U_Infer(&m, ref_in, &o, NULL, MODEL_T0, MODEL_L0, MODEL_LEOL, MODEL_SCP_Q);
#else
        GDN2Error err = GDN2U_Infer(&m, ref_in, &o, NULL);
#endif
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) * 1e-6;
        size_t ccm_peak = g_arm_peak;
        FILE *fs = fopen(argv[3], "w");
        if (fs) {
            fprintf(fs, "{\"err\": %d, \"r_pred\": %.8g, \"a\": %.8g, \"k\": %.8g, \"c\": %.8g, \"rul_hat\": %.8g, \"rul_lo\": %.8g, \"rul_hi\": %.8g, \"host_ms\": %.3f, \"ccm_heap_peak_arm_bytes\": %zu}\n",
                    (int)err, o.r_pred, o.a, o.k, o.c, o.rul_hat, o.rul_lo, o.rul_hi, ms, ccm_peak);
            fclose(fs);
        }
    }

    FILE *fi = fopen(argv[1], "rb");
    if (!fi) { perror("wins.bin"); return 1; }
    fseek(fi, 0, SEEK_END);
    long nbytes = ftell(fi);
    fseek(fi, 0, SEEK_SET);
    int n_win = (int)(nbytes / (long)(MS_L * sizeof(float)));
    float *wins = (float *)malloc((size_t)nbytes);
    if (!wins || fread(wins, 1, (size_t)nbytes, fi) != (size_t)nbytes) { fclose(fi); return 1; }
    fclose(fi);

    float *outs = (float *)malloc((size_t)n_win * sizeof(float));
    GDN2U_Output o;
    for (int i = 0; i < n_win; i++) {
#if MS_USE_ODE
        GDN2U_Infer(&m, wins + i * MS_L, &o, NULL, MODEL_T0, MODEL_L0, MODEL_LEOL, MODEL_SCP_Q);
#else
        GDN2U_Infer(&m, wins + i * MS_L, &o, NULL);
#endif
        outs[i] = o.r_pred;
    }

    FILE *fo = fopen(argv[2], "wb");
    if (!fo) { perror("r_outs.bin"); return 1; }
    fwrite(outs, sizeof(float), (size_t)n_win, fo);
    fclose(fo);
    printf("host_traj_v3: ran %d windows cleanly (MS_D=%d MS_LAYERS=%d MS_USE_ODE=%d MS_STATE=%d ccm_arm_peak=%zu B)\n",
           n_win, MS_D, MS_LAYERS, MS_USE_ODE, MS_STATE, g_arm_peak);
    free(wins); free(outs);
    return 0;
}
