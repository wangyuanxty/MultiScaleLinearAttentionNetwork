#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>

#include "../gdn_ms_weights_q8.h"
#include "ms_init_stream_v2.h"

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <windows_in.bin> <outputs_out.bin>\n", argv[0]);
        return 1;
    }
    FILE *fi = fopen(argv[1], "rb");
    if (!fi) { perror("open in"); return 2; }
    fseek(fi, 0, SEEK_END);
    long fsz = ftell(fi);
    fseek(fi, 0, SEEK_SET);
    int n_win = (int)(fsz / (long)(MS_L * sizeof(float)));
    float *buf = (float *)malloc((size_t)n_win * MS_L * sizeof(float));
    float *out = (float *)malloc((size_t)n_win * sizeof(float));
    if (!buf || !out) { fprintf(stderr, "OOM\n"); return 3; }
    if (fread(buf, sizeof(float), (size_t)n_win * MS_L, fi) != (size_t)n_win * MS_L) {
        fprintf(stderr, "short read\n");
        return 4;
    }
    fclose(fi);

    GDN2MS_Variables m;
    ms_init(&m);
    for (int i = 0; i < n_win; i++) {
        GDN2Error e = GDN2MS_Infer(&m, buf + (size_t)i * MS_L, out + i);
        if (e != GDN2_OK) {
            fprintf(stderr, "infer err %d at win %d\n", (int)e, i);
            return 5;
        }
    }

    FILE *fo = fopen(argv[2], "wb");
    if (!fo) { perror("open out"); return 6; }
    fwrite(out, sizeof(float), (size_t)n_win, fo);
    fclose(fo);
    printf("OK: %d windows evaluated (W8A32 + int16 state, rank-1 zero-VLA)\n", n_win);
    free(buf);
    free(out);
    return 0;
}
