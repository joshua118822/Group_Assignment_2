#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "fft.h"

struct Rmse {
    int num_sq;
    float sum_sq;
    float error;

    Rmse() {
        num_sq = 0;
        sum_sq = 0.0f;
        error = 0.0f;
    }

    float add_value(float d_n) {
        num_sq++;
        sum_sq += (d_n * d_n);
        error = sqrtf(sum_sq / num_sq);
        return error;
    }
};

Rmse rmse_R, rmse_I;

DTYPE In_R[SIZE], In_I[SIZE];
DTYPE Out_R[SIZE], Out_I[SIZE];

int main() {
    int index;
    DTYPE gold_R, gold_I;
    float max_err_R = 0.0f;
    float max_err_I = 0.0f;

    FILE *fp_in = fopen("sine_wave_10MHz_128.dat", "r");
    if (fp_in == NULL) {
        fprintf(stderr, "ERROR: Failed to open sine_wave_10MHz_128.dat\n");
        return 1;
    }

    for (int i = 0; i < SIZE; i++) {
        if (fscanf(fp_in, "%f", &In_R[i]) != 1) {
            fprintf(stderr, "ERROR: Failed to read sample %d from sine_wave_10MHz_128.dat\n", i);
            fclose(fp_in);
            return 1;
        }
        In_I[i] = 0.0f;
    }
    fclose(fp_in);

    printf("Running FFT...\n");
    clock_t tStart = clock();
    fft_streaming(In_R, In_I, Out_R, Out_I);
    double executionTime = (double)(clock() - tStart) / CLOCKS_PER_SEC;
    printf("Execution time: %f seconds (%.6f ms).\n", executionTime, executionTime * 1000.0);
    printf("Done\n");

    FILE *fp_out = fopen("out.vitis_N128.dat", "w");
    if (fp_out == NULL) {
        fprintf(stderr, "ERROR: Failed to open out.vitis_N128.dat for writing\n");
        return 1;
    }
    for (int i = 0; i < SIZE; i++) {
        float mag = sqrtf(Out_R[i] * Out_R[i] + Out_I[i] * Out_I[i]);
        fprintf(fp_out, "%d\t%.8f\t%.8f\t%.8f\n", i, Out_R[i], Out_I[i], mag);
    }
    fclose(fp_out);

    FILE *fp = fopen("out.gold_N128.dat", "r");
    if (fp == NULL) {
        fprintf(stderr, "ERROR: Failed to open out.gold_N128.dat\n");
        return 1;
    }

    printf("\nSample Output Comparison (bins 0..9 and spectral peak 123):\n");
    printf("Bin | Out_R          Out_I          | Gold_R         Gold_I         | |Out|\n");
    printf("----+-------------------------------+-------------------------------+-----------\n");

    for (int i = 0; i < SIZE; i++) {
        if (fscanf(fp, "%d %f %f", &index, &gold_R, &gold_I) != 3) {
            fprintf(stderr, "ERROR: Failed to read row %d from out.gold_N128.dat\n", i);
            fclose(fp);
            return 1;
        }
        float diff_R = (float)Out_R[i] - gold_R;
        float diff_I = (float)Out_I[i] - gold_I;
        rmse_R.add_value(diff_R);
        rmse_I.add_value(diff_I);
        if (fabsf(diff_R) > max_err_R) max_err_R = fabsf(diff_R);
        if (fabsf(diff_I) > max_err_I) max_err_I = fabsf(diff_I);

        if (i < 10 || i == 123) {
            float mag = sqrtf(Out_R[i] * Out_R[i] + Out_I[i] * Out_I[i]);
            printf("%3d | %+14.6f %+14.6f | %+14.6f %+14.6f | %9.6f\n",
                   i, Out_R[i], Out_I[i], gold_R, gold_I, mag);
        }
    }
    fclose(fp);

    printf("----------------------------------------------\n");
    printf("   RMSE(R)           RMSE(I)\n");
    printf("%0.15f %0.15f\n", rmse_R.error, rmse_I.error);
    printf("Max |err_R| = %0.9f, Max |err_I| = %0.9f\n", max_err_R, max_err_I);
    printf("----------------------------------------------\n");

    if (rmse_R.error > 0.1f || rmse_I.error > 0.1f) {
        fprintf(stdout, "*******************************************\n");
        fprintf(stdout, "FAIL: Output DOES NOT match the golden output\n");
        fprintf(stdout, "*******************************************\n");
        return 1;
    } else {
        fprintf(stdout, "*******************************************\n");
        fprintf(stdout, "PASS: The output matches the golden output!\n");
        fprintf(stdout, "*******************************************\n");
        return 0;
    }
}
