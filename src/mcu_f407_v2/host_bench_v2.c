#include <stdio.h>
#include <stdint.h>
#include <string.h>

#include "../gdn_ms_weights_q8.h"
#ifdef USE_RANK1_KERNEL
#include "ms_init_stream_v2.h"
#else
#include "../ms_init_stream.h"
#endif
#include "../test_input_ms.h"

int main(void) {
    GDN2MS_Variables m;
    float input[MS_L] = { TEST_INPUT };
    float output = 0.0f;
    ms_init(&m);
    GDN2Error e = GDN2MS_Infer(&m, input, &output);
    uint32_t u = 0;
    memcpy(&u, &output, 4);
    printf("ERR=%d HEX=0x%08X FLOAT=%.9f\n", (int)e, u, output);
    return (e == GDN2_OK) ? 0 : 1;
}
