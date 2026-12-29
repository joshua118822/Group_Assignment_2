#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <chrono>
#include "fft.h"

int main(int argc, char **argv) {
    const char *input_path = (argc > 1) ? argv[1] : "sine_wave_10MHz_128.dat";
    const int WARMUP_RUNS = 200;
    const int N_RUNS = 20000;

    DTYPE orig_R[SIZE], orig_I[SIZE];
    DTYPE In_R[SIZE], In_I[SIZE];
    DTYPE Out_R[SIZE], Out_I[SIZE];

    FILE *fp_in = fopen(input_path, "r");
    if (fp_in == NULL) {
        fprintf(stderr, "ERROR: Failed to open %s\n", input_path);
        return 1;
    }

    for (int i = 0; i < SIZE; i++) {
        if (fscanf(fp_in, "%f", &orig_R[i]) != 1) {
            fprintf(stderr, "ERROR: Failed to read sample %d from %s\n", i, input_path);
            fclose(fp_in);
            return 1;
        }
        orig_I[i] = 0.0f;
    }
    fclose(fp_in);

    for (int r = 0; r < WARMUP_RUNS; r++) {
        memcpy(In_R, orig_R, sizeof(orig_R));
        memcpy(In_I, orig_I, sizeof(orig_I));
        fft_streaming(In_R, In_I, Out_R, Out_I);
    }

    volatile float sink = 0.0f;
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < N_RUNS; r++) {
        memcpy(In_R, orig_R, sizeof(orig_R));
        memcpy(In_I, orig_I, sizeof(orig_I));
        fft_streaming(In_R, In_I, Out_R, Out_I);
        sink += Out_R[5] + Out_I[5];
    }
    auto t1 = std::chrono::steady_clock::now();

    double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double avg_ms = total_ms / (double)N_RUNS;
    double avg_us = avg_ms * 1000.0;

    float peak_mag = sqrtf(Out_R[5] * Out_R[5] + Out_I[5] * Out_I[5]);
    float mirror_mag = sqrtf(Out_R[123] * Out_R[123] + Out_I[123] * Out_I[123]);
    int peak_ok = (fabsf(peak_mag - 64.0f) < 1e-2f) && (fabsf(mirror_mag - 64.0f) < 1e-2f);

    printf("Input file          : %s\n", input_path);
    printf("Warmup runs         : %d\n", WARMUP_RUNS);
    printf("Timed runs          : %d\n", N_RUNS);
    printf("Total elapsed time  : %.3f ms\n", total_ms);
    printf("Average time / FFT  : %.6f ms (%.3f us)\n", avg_ms, avg_us);
    printf("Bin 5   (R, I, |X|) : %+.6f, %+.6f, %.6f\n", Out_R[5], Out_I[5], peak_mag);
    printf("Bin 123 |X|         : %.6f\n", mirror_mag);
    printf("Peak check (~64.0)  : %s\n", peak_ok ? "PASS" : "FAIL");
    printf("Checksum sink       : %.3f\n", sink);

    return peak_ok ? 0 : 1;
}
