/* INT8 multi-scale streaming model on STM32F407ZGT6.
 * Same test input and kernel as the QEMU runs; output is the raw float32
 * bits on USART1 (PA9), 115200 8N1.  Weights live in flash. */
#include <stdint.h>

#define REG32(a) (*(volatile uint32_t *)(a))
#define RCC_AHB1ENR REG32(0x40023830u)
#define RCC_APB2ENR REG32(0x40023844u)
#define GPIOA_MODER REG32(0x40020000u)
#define GPIOA_AFR1  REG32(0x40020024u)
#define USART1_SR   REG32(0x40011000u)
#define USART1_DR   REG32(0x40011004u)
#define USART1_BRR  REG32(0x40011008u)
#define USART1_CR1  REG32(0x4001100Cu)
#define RCC_CR      REG32(0x40023800u)
#define RCC_PLLCFGR REG32(0x40023804u)
#define RCC_CFGR    REG32(0x40023808u)
#define RCC_APB1ENR REG32(0x40023840u)
#define PWR_CR      REG32(0x40007000u)
#define FLASH_ACR   REG32(0x40023C00u)

static void clock_init(void)
{
    RCC_APB1ENR |= (1u << 28);      /* PWREN */
    PWR_CR |= (1u << 14);           /* VOS scale 1 */
    FLASH_ACR = 0x705u;             /* 5 WS, prefetch, icache, dcache */
    /* PLL: HSI/8 * 168 / 2 = 168 MHz; PLLSRC=0 selects HSI; Q=7. */
    RCC_PLLCFGR = 8u | (168u << 6) | (7u << 24);
    RCC_CR |= (1u << 24);           /* PLLON */
    while (!(RCC_CR & (1u << 25))) { }
    /* AHB /1, APB1 /4 (42 MHz), APB2 /2 (84 MHz), SYSCLK = PLL. */
    RCC_CFGR = (5u << 10) | (4u << 13) | 2u;
    while ((RCC_CFGR & 0xCu) != 0x8u) { }
}

static void uart_init(void)
{
    RCC_AHB1ENR |= (1u << 0);
    RCC_APB2ENR |= (1u << 4);
    GPIOA_MODER &= ~((3u << 18) | (3u << 20));
    GPIOA_MODER |= ((2u << 18) | (2u << 20));
    GPIOA_AFR1 &= ~((0xFu << 4) | (0xFu << 8));
    GPIOA_AFR1 |= ((7u << 4) | (7u << 8));
    USART1_BRR = 0x2D9u;            /* 84 MHz / 115200 = 45.5625 */
    USART1_CR1 = (1u << 13) | (1u << 3) | (1u << 2);
}

static void uart_putc(char c)
{
    while (!(USART1_SR & (1u << 7))) { }
    USART1_DR = (uint32_t)c;
}

static void uart_puts(const char *s)
{
    while (*s)
        uart_putc(*s++);
}

static void uart_putu(uint32_t v)
{
    char b[11];
    int i = 0;
    if (v == 0) { uart_putc('0'); return; }
    while (v) { b[i++] = (char)('0' + v % 10u); v /= 10u; }
    while (i) uart_putc(b[--i]);
}

/* DWT cycle counter (clock-independent instruction timing). */
#define DEMCR      (*(volatile uint32_t *)0xE000EDFCu)
#define DWT_CTRL   (*(volatile uint32_t *)0xE0001000u)
#define DWT_CYCCNT (*(volatile uint32_t *)0xE0001004u)

/* newlib's libm references __errno as a function with this toolchain. */
int *__errno(void)
{
    static int e;
    return &e;
}

#include "../gdn2_multiscale_stream.c"
#include "../gdn_ms_weights_q8.h"
#include "../ms_init_stream.h"
#include "../test_input_ms.h"

#ifndef HEAP_SIZE
#define HEAP_SIZE (64u * 1024u)
#endif
static unsigned char heap_pool[HEAP_SIZE]
    __attribute__((section(".ccm"), aligned(8)));
static size_t heap_off = 0;
static size_t heap_peak = 0;
static int heap_overflow = 0;

typedef struct block {
    size_t size;
    struct block *next;
} block_t;

static block_t *free_list = 0;

void *malloc(size_t n)
{
    n = (n + 7u) & ~7u;
    block_t **pp = &free_list;
    while (*pp) {
        block_t *b = *pp;
        if (b->size >= n) {
            *pp = b->next;
            return (void *)(b + 1);
        }
        pp = &b->next;
    }
    if (heap_off + sizeof(block_t) + n > HEAP_SIZE) {
        heap_overflow = 1;
        return 0;
    }
    block_t *b = (block_t *)(heap_pool + heap_off);
    heap_off += sizeof(block_t) + n;
    if (heap_off > heap_peak) heap_peak = heap_off;
    b->size = n;
    b->next = 0;
    return (void *)(b + 1);
}

void *calloc(size_t nmemb, size_t sz)
{
    size_t n = nmemb * sz;
    void *p = malloc(n);
    if (p) memset(p, 0, n);
    return p;
}

void free(void *p)
{
    if (!p) return;
    block_t *b = ((block_t *)p) - 1;
    b->next = free_list;
    free_list = b;
}

void *memcpy(void *dst, const void *src, size_t n)
{
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;
    while (n--) *d++ = *s++;
    return dst;
}

void *memset(void *dst, int c, size_t n)
{
    unsigned char *d = (unsigned char *)dst;
    while (n--) *d++ = (unsigned char)c;
    return dst;
}

int main(void)
{
    GDN2MS_Variables m;
    float input[MS_L] = { TEST_INPUT };
    float output = 0.0f;
    char msg[32];

    clock_init();
    uart_init();
    uart_puts("START\r\n");
    DEMCR |= (1u << 24);          /* TRCENA */
    DWT_CYCCNT = 0;
    DWT_CTRL |= 1u;               /* CYCCNTENA */
    uint32_t c0 = DWT_CYCCNT;
    ms_init(&m);
    uart_puts("INIT_DONE\r\n");
    GDN2Error e = GDN2MS_Infer(&m, input, &output);
    uint32_t c1 = DWT_CYCCNT;
    if (e != GDN2_OK || heap_overflow) {
        if (heap_overflow) {
            uart_puts("HEAP_OVERFLOW peak:");
            uart_putu((uint32_t)heap_peak);
            uart_puts("\r\n");
        } else {
            uart_puts("INFER_FAILED\r\n");
        }
        for (;;) { }
    }

    uint32_t u;
    memcpy(&u, &output, 4);
    char *p = msg;
    const char *tag = "F407_HEX:";
    while (*tag) *p++ = *tag++;
    for (int i = 0; i < 8; i++)
        *p++ = "0123456789ABCDEF"[(u >> (28 - 4 * i)) & 0xF];
    *p = 0;
    uart_puts(msg);
    uart_puts(" CYCLES:");
    uart_putu(c1 - c0);
    uart_puts(" HEAP:");
    uart_putu((uint32_t)heap_peak);
    uart_puts("\r\n");
    for (;;) { }
}