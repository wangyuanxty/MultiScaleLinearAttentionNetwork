/* USART1 hello on STM32F407ZGT6, HSI 16 MHz.
 * PA9 = USART1_TX, PA10 = USART1_RX (AF7), 115200 8N1.
 * Bare metal: no libc, no clock tree setup beyond HSI. */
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

static void uart_init(void)
{
    RCC_AHB1ENR |= (1u << 0);   /* GPIOA clock */
    RCC_APB2ENR |= (1u << 4);   /* USART1 clock */

    /* PA9/PA10 alternate function mode. */
    GPIOA_MODER &= ~((3u << 18) | (3u << 20));
    GPIOA_MODER |= ((2u << 18) | (2u << 20));
    GPIOA_AFR1 &= ~((0xFu << 4) | (0xFu << 8));
    GPIOA_AFR1 |= ((7u << 4) | (7u << 8));   /* AF7 = USART1 */

    USART1_BRR = 0x8Bu;          /* 16 MHz / (16 * 115200) = 8.6875 */
    USART1_CR1 = (1u << 13) | (1u << 3) | (1u << 2);  /* UE | TE | RE */
}

static void uart_putc(char c)
{
    while (!(USART1_SR & (1u << 7))) { }   /* wait TXE */
    USART1_DR = (uint32_t)c;
}

static void uart_puts(const char *s)
{
    while (*s)
        uart_putc(*s++);
}

int main(void)
{
    uart_init();
    for (;;) {
        uart_puts("hello from STM32F407\r\n");
        for (volatile uint32_t i = 0; i < 2000000u; i++) { }
    }
}