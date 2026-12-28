/* STM32F407ZGT6 Unified Single-Buffer fp32-State + DualODE + Conformal Benchmark.
 * Compile with -DMODEL_HDR=\"weights_xxx.h\" and -DMS_D=... -DMS_USE_ODE=...
 */
#include <stdint.h>
#include <stddef.h>

#define REG32(a) (*(volatile uint32_t *)(a))
#define RCC_CR      REG32(0x40023800u)
#define RCC_PLLCFGR REG32(0x40023804u)
#define RCC_CFGR    REG32(0x40023808u)
#define RCC_APB1ENR REG32(0x40023840u)
#define PWR_CR      REG32(0x40007000u)
#define FLASH_ACR   REG32(0x40023C00u)
#define DEMCR       (*(volatile uint32_t *)0xE000EDFCu)
#define DWT_CTRL    (*(volatile uint32_t *)0xE0001000u)
#define DWT_CYCCNT  (*(volatile uint32_t *)0xE0001004u)

typedef struct {
    volatile uint32_t magic;
    volatile uint32_t r_pred_bits;
    volatile uint32_t rul_bits;
    volatile uint32_t rul_lo_bits;
    volatile uint32_t rul_hi_bits;
    volatile uint32_t cycles_total;
    volatile uint32_t heap_peak;
    volatile uint32_t err_code;
    volatile uint32_t rcc_cfgr;
} bench_v3_t;

volatile bench_v3_t g_bench_v3 = {0};

static void clock_init(void) {
    RCC_APB1ENR |= (1u << 28);
    PWR_CR |= (1u << 14);
    FLASH_ACR = 0x705u;
    RCC_PLLCFGR = 8u | (168u << 6) | (7u << 24);
    RCC_CR |= (1u << 24);
    while (!(RCC_CR & (1u << 25))) { }
    RCC_CFGR = (5u << 10) | (4u << 13) | 2u;
    while ((RCC_CFGR & 0xCu) != 0x8u) { }
}

int *__errno(void) { static int e; return &e; }

#ifndef HEAP_SIZE
#define HEAP_SIZE (64u * 1024u)
#endif
static unsigned char heap_pool[HEAP_SIZE] __attribute__((section(".ccm"), aligned(8)));
static size_t heap_off = 0, heap_peak = 0;
static int heap_overflow = 0;
typedef struct block { size_t size; struct block *next; } block_t;
static block_t *free_list = 0;

void *malloc(size_t n) {
    n = (n + 7u) & ~7u;
    block_t **pp = &free_list;
    while (*pp) {
        block_t *b = *pp;
        if (b->size >= n) { *pp = b->next; return (void *)(b + 1); }
        pp = &b->next;
    }
    if (heap_off + sizeof(block_t) + n > HEAP_SIZE) { heap_overflow = 1; return 0; }
    block_t *b = (block_t *)(heap_pool + heap_off);
    heap_off += sizeof(block_t) + n;
    if (heap_off > heap_peak) heap_peak = heap_off;
    b->size = n; b->next = 0;
    return (void *)(b + 1);
}
void *memcpy(void *dst, const void *src, size_t n) {
    unsigned char *d = (unsigned char *)dst; const unsigned char *s = (const unsigned char *)src;
    while (n--) *d++ = *s++;
    return dst;
}
void *memset(void *dst, int c, size_t n) {
    unsigned char *d = (unsigned char *)dst; while (n--) *d++ = (unsigned char)c; return dst;
}
void *calloc(size_t nm, size_t sz) { size_t n = nm * sz; void *p = malloc(n); if (p) memset(p, 0, n); return p; }
void free(void *p) { if (!p) return; block_t *b = ((block_t *)p) - 1; b->next = free_list; free_list = b; }

#include "gdn2_ms_unified.c"
#include MODEL_HDR

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

int main(void) {
    static GDN2U_Model m;
    float input[MS_L] = { MODEL_TEST_INPUT };
    GDN2U_Output out;

    clock_init();
    model_init_v3(&m);

    DEMCR |= (1u << 24);
    DWT_CYCCNT = 0;
    DWT_CTRL |= 1u;
    g_bench_v3.rcc_cfgr = RCC_CFGR;

    uint32_t c0 = DWT_CYCCNT;
#if MS_USE_ODE
    GDN2Error e = GDN2U_Infer(&m, input, &out, NULL, MODEL_T0, MODEL_L0, MODEL_LEOL, MODEL_SCP_Q);
#else
    GDN2Error e = GDN2U_Infer(&m, input, &out, NULL);
#endif
    uint32_t c1 = DWT_CYCCNT;

    g_bench_v3.r_pred_bits = f2u(out.r_pred);
    g_bench_v3.rul_bits = f2u(out.rul_hat);
    g_bench_v3.rul_lo_bits = f2u(out.rul_lo);
    g_bench_v3.rul_hi_bits = f2u(out.rul_hi);
    g_bench_v3.cycles_total = c1 - c0;
    g_bench_v3.heap_peak = (uint32_t)heap_peak;
    g_bench_v3.err_code = heap_overflow ? 0xBAD00001u : (uint32_t)e;
    g_bench_v3.magic = 0xCAFEBEEFu;

    for (;;) { __asm volatile("wfi"); }
}
