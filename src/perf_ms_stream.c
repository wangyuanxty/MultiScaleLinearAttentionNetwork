/* perf_ms_stream.c — cycle count of the streaming multi-scale inference, and how much it
 * varies with the input.
 *
 * The model's own control flow is data-independent (fixed unrolled loops, no
 * allocation, no recursion), but the libm routines it calls -- expf, logf,
 * sqrtf, erff -- branch on their arguments. So the honest statement is a
 * measured spread, not "constant WCET".
 *
 * Cycles come from SysTick's current-value register, which QEMU models. It
 * counts DOWN, so a reading before minus a reading after gives the delta.
 *
 * Build (verified with arm-none-eabi-gcc 15.2.rel1; -I. because the model is
 * pulled in with #include, and the libraries must come after the source):
 *
 *   arm-none-eabi-gcc -mcpu=cortex-m3 -mthumb -ffreestanding -O2 -I. \
 *     -T mps2_linker.ld -o perf_ms.elf perf_ms.c \
 *     -nostdlib -nostartfiles -lm -lc -lgcc
 *
 * Run (one executed instruction is one nanosecond of virtual time):
 *
 *   qemu-system-arm -M mps2-an385 -nographic -semihosting \
 *     -icount shift=0,sleep=off -kernel perf_ms.elf
 *
 * For the FPU comparison swap -mcpu=cortex-m3 for
 * "-mcpu=cortex-m7 -mfloat-abi=hard" (or -mfloat-abi=soft for the control)
 * and run on -M mps2-an500, the Cortex-M7 image.
 */
#include <stdint.h>
#include <string.h>
#include "gdn2_multiscale_stream.c"
#if defined(GDN_Q4)
#include "gdn_ms_weights_q4.h"
#elif defined(GDN_Q8)
#include "gdn_ms_weights_q8.h"
#else
#include "gdn_ms_weights.h"
#endif
#include "ms_init_stream.h"
#include "test_input_ms.h"

extern uint32_t _estack;
extern void _start(void);
extern unsigned char __bss_start__, __bss_end__;

static volatile uint32_t syst_wraps;

/* SysTick is level-asserted on COUNTFLAG, and COUNTFLAG is cleared only by
 * reading SYST_CSR -- without that read the handler re-enters forever and the
 * guest never gets back to main(). */
void systick_handler(void) {
    (void)*(volatile uint32_t *)0xE000E010; /* read CSR: clears COUNTFLAG */
    syst_wraps++;
}

/* SysTick is a 24-bit DOWN counter, so a span longer than RVR reads as a
 * wrapped value and the raw t0-t1 delta aliases modulo 2^24. Counting reloads
 * in the exception handler removes the ambiguity:
 *     elapsed = wraps * (RVR + 1) + (t0 - t1)
 * One of RVR+1 or 2^24 is wrong if the two disagree, which they cannot here
 * since RVR is 0xFFFFFF. Without this the harness cannot tell 15.09M from
 * 31.87M, and an inference that long will wrap. */
#define SYST_RVR_V 0x00FFFFFFu

/* A fault with a zero vector sends the PC to address 0, which faults again and
 * the core reports "can't escalate to HardFault" -- a lockup that says nothing
 * about the original cause. Parking every fault vector here makes the failure
 * land somewhere inspectable instead. */
void fault_hang(void) { for (;;) {} }

__attribute__((section(".vectors"), used))
const uint32_t vectors[16] = {
    (uint32_t)&_estack,             /*  0: initial stack pointer */
    (uint32_t)&_start,              /*  1: reset */
    (uint32_t)&fault_hang,          /*  2: NMI */
    (uint32_t)&fault_hang,          /*  3: HardFault */
    (uint32_t)&fault_hang,          /*  4: MemManage */
    (uint32_t)&fault_hang,          /*  5: BusFault */
    (uint32_t)&fault_hang,          /*  6: UsageFault */
    0, 0, 0, 0,                     /*  7-10: reserved */
    (uint32_t)&fault_hang,          /* 11: SVCall */
    0, 0,                           /* 12-13: reserved */
    (uint32_t)&fault_hang,          /* 14: PendSV */
    (uint32_t)&systick_handler,     /* 15: SysTick */
};

int main(void);   /* defined below; _start runs before it, C23 needs the decl */

__attribute__((noreturn, section(".text.start")))
void _start(void) {
    /* Enable the FPU before ANY compiled code runs. With -mfloat-abi=hard the
     * compiler may use VFP registers in any function prologue, including
     * main's, so enabling CP10/CP11 inside main() is already too late. */
    *(volatile uint32_t *)0xE000ED88 |= (0xFu << 20);
    __asm volatile("dsb" ::: "memory");
    __asm volatile("isb" ::: "memory");
    for (unsigned char *p = &__bss_start__; p < &__bss_end__; p++) *p = 0;
    main();
    for (;;) {}
}

#define HEAP_SIZE (128u * 1024u)
static unsigned char heap_pool[HEAP_SIZE];
static size_t heap_off = 0;
static int heap_overflow = 0;

static void sh_write0(const char *s) {
    register uint32_t r0 __asm("r0") = 0x04;
    register const char *r1 __asm("r1") = s;
    __asm volatile("bkpt 0xab" : : "r"(r0), "r"(r1));
}

/* Halt the emulator from inside the guest. Without it the trailing spin loop
 * keeps QEMU alive forever and a run can only be killed, never timed. */
static void __attribute__((noreturn)) sh_exit(void) {
    register uint32_t r0 __asm("r0") = 0x18;      /* SYS_EXIT */
    register uint32_t r1 __asm("r1") = 0x20026;   /* ADP_Stopped_ApplicationExit */
    __asm volatile("bkpt 0xab" : : "r"(r0), "r"(r1));
    for (;;) {}
}
void *malloc(size_t n) {
    n = (n + 7u) & ~7u;
    if (heap_off + n > HEAP_SIZE) { heap_overflow = 1; return 0; }
    void *p = heap_pool + heap_off;
    heap_off += n;
    return p;
}
void *calloc(size_t nmemb, size_t sz) {
    size_t n = nmemb * sz;
    void *p = malloc(n);
    if (p) memset(p, 0, n);
    return p;
}
void free(void *p) { (void)p; }
void *memcpy(void *dst, const void *src, size_t n) {
    unsigned char *d = dst; const unsigned char *s = src;
    while (n--) *d++ = *s++;
    return dst;
}
void *memset(void *dst, int c, size_t n) {
    unsigned char *d = dst;
    while (n--) *d++ = (unsigned char)c;
    return dst;
}
/* libm.a references __errno.  mcu_main_ms.c satisfies it with a plain data
 * definition (`int __errno;`), which linked under the 13.2.rel1 toolchain but
 * does not under binutils 2.4x: the reference there is an interworking call
 * into Thumb code, and a data symbol carries no ARM/Thumb state to resolve to
 * ("Unknown destination type (ARM/Thumb)").  A function definition -- which is
 * what newlib actually declares -- links on both. */
int *__errno(void) { static int e; return &e; }

/* SysTick lives in the core's private peripheral space and counts down. */
static uint32_t rd_syst(void) {
    return *(volatile uint32_t *)0xE000E018 & 0x00FFFFFF;
}

/* Monotonic tick count: epoch x (RVR+1) + ticks since the last reload.
 *
 * Reading epoch and the counter non-atomically can straddle a reload, which
 * would be off by a whole RVR period -- exactly the 16.78M ambiguity this is
 * meant to remove. Re-reading when the epoch moved between the two samples
 * closes that window (a seqlock, cheap because a reload is rare relative to
 * the read). */
static uint32_t now_ticks(void) {
    for (;;) {
        uint32_t e1 = syst_wraps;
        uint32_t c  = rd_syst();
        uint32_t e2 = syst_wraps;
        if (e1 == e2)
            return e1 * (SYST_RVR_V + 1u) + (SYST_RVR_V - c);
    }
}
static void put_uint(uint32_t x, char *b) {
    char tmp[11]; int i = 0;
    do { tmp[i++] = (char)('0' + x % 10); x /= 10; } while (x);
    while (i) *b++ = tmp[--i];
    *b = 0;
}

static const float base_in[MS_L] = { TEST_INPUT };

/* A fixed amount of work, used to test what the timer is actually counting:
 * if SysTick tracks executed instructions this is stable run to run, and if
 * it tracks the host's wall clock it is not. The store to a volatile keeps
 * the loop from being optimised away. */
static volatile uint32_t sink;
static void busy(uint32_t n) {
    uint32_t a = 1u;
    for (uint32_t i = 0; i < n; i++) a = a * 1103515245u + 12345u;
    sink = a;
}

int main(void) {
    volatile uint32_t *syst_csr = (volatile uint32_t *)0xE000E010;
    volatile uint32_t *syst_rvr = (volatile uint32_t *)0xE000E014;
    *syst_rvr = SYST_RVR_V;
    *syst_csr = 7; /* CLKSOURCE | TICKINT | ENABLE -- TICKINT counts reloads */
    __asm volatile("cpsie i" ::: "memory"); /* the handler must actually run */

    GDN2MS_Variables m;
    float in[MS_L];
    float out = 0.0f;
    ms_init(&m);

    /* three inputs: the reference window, then slightly rescaled copies --
     * different arguments reach different libm branches */
    static const float gain[3] = { 1.0f, 0.99f, 1.01f };
    char msg[96], nb[12];

    for (int k = 0; k < 2; k++) {
        uint32_t b0 = rd_syst();
        busy(500000u);
        uint32_t b1 = rd_syst();
        int p = 0;
        const char *s = "CAL t0=";
        while (*s) msg[p++] = *s++;
        put_uint(b0, nb); for (int i = 0; nb[i]; i++) msg[p++] = nb[i];
        s = " t1="; while (*s) msg[p++] = *s++;
        put_uint(b1, nb); for (int i = 0; nb[i]; i++) msg[p++] = nb[i];
        msg[p++] = '\n'; msg[p] = 0;
        sh_write0(msg);
    }

    for (int run = 0; run < 3; run++) {
        /* One inference per power cycle: the bump allocator never frees, and
         * an inference costs about 56 KB of scratch, so without this reset the
         * third run would walk past the pool. */
        heap_off = 0;
        for (int i = 0; i < MS_L; i++) in[i] = gain[run] * base_in[i];
        uint32_t w0 = syst_wraps;
        uint32_t t0 = now_ticks();
        GDN2MS_Infer(&m, in, &out);
        uint32_t t1 = now_ticks();
        uint32_t w1 = syst_wraps;
        uint32_t cyc = t1 - t0;      /* monotonic: no 2^24 aliasing */
        uint32_t wraps = w1 - w0;

        int p = 0;
        const char *s;
        s = "CYC wraps="; while (*s) msg[p++] = *s++;
        put_uint(wraps, nb); for (int i = 0; nb[i]; i++) msg[p++] = nb[i];
        s = " t0="; while (*s) msg[p++] = *s++;
        put_uint(t0, nb); for (int i = 0; nb[i]; i++) msg[p++] = nb[i];
        s = " t1="; while (*s) msg[p++] = *s++;
        put_uint(t1, nb); for (int i = 0; nb[i]; i++) msg[p++] = nb[i];
        s = " d="; while (*s) msg[p++] = *s++;
        put_uint(cyc, nb); for (int i = 0; nb[i]; i++) msg[p++] = nb[i];
        s = " gain="; while (*s) msg[p++] = *s++;
        put_uint((uint32_t)(gain[run] * 1000.0f), nb);
        for (int i = 0; nb[i]; i++) msg[p++] = nb[i];
        s = " out="; while (*s) msg[p++] = *s++;
        uint32_t u; memcpy(&u, &out, 4);
        for (int i = 0; i < 8; i++)
            msg[p++] = "0123456789ABCDEF"[(u >> (28 - 4 * i)) & 0xF];
        msg[p++] = '\n'; msg[p] = 0;
        sh_write0(msg);
    }
    if (heap_overflow) sh_write0("HEAP_OVERFLOW\n");
    sh_exit();
}
