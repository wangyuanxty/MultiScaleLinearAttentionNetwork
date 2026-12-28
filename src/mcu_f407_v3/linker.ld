/* STM32F407ZGT6 linker script: 1 MB flash, 128 KB main SRAM, 64 KB CCM.
 * Static .ccm heap_pool resides in the 64 KB CCM bank at 0x10000000;
 * main SRAM at 0x20000000 holds .bss and the call stack. */
ENTRY(Reset_Handler)

MEMORY
{
  FLASH (rx)  : ORIGIN = 0x08000000, LENGTH = 1024K
  RAM   (rwx) : ORIGIN = 0x20000000, LENGTH = 128K
  CCM   (rwx) : ORIGIN = 0x10000000, LENGTH = 64K
}

_estack = ORIGIN(RAM) + LENGTH(RAM);

SECTIONS
{
  .isr_vector : {
    KEEP(*(.vectors))
  } > FLASH

  .text : {
    *(.text*)
    *(.rodata*)
    . = ALIGN(4);
  } > FLASH

  .data : {
    _sdata = .;
    *(.data*)
    . = ALIGN(4);
    _edata = .;
  } > RAM AT > FLASH
  _sidata = LOADADDR(.data);

  .bss : {
    _sbss = .;
    *(.bss*)
    *(COMMON)
    . = ALIGN(4);
    _ebss = .;
  } > RAM

  .ccm (NOLOAD) : {
    *(.ccm)
    . = ALIGN(4);
  } > CCM

  ._user_heap_stack : {
    . = ALIGN(8);
  } > RAM
}