#include "fft.h"
#include "coefficients128.h"

void fft_stage(int stage, DTYPE X_R[SIZE], DTYPE X_I[SIZE],
               DTYPE Out_R[SIZE], DTYPE Out_I[SIZE]) {
#pragma HLS ARRAY_PARTITION variable=cos_table128 type=complete dim=1
#pragma HLS ARRAY_PARTITION variable=sin_table128 type=complete dim=1

    int DFTpts = 1 << stage;
    int numBF = DFTpts / 2;
    int step = SIZE >> stage;
    int k = 0;

    butterfly_loop:
    for (int j = 0; j < numBF; j++) {
        DTYPE c = cos_table128[k];
        DTYPE s = sin_table128[k];

        dft_loop:
        for (int i = j; i < SIZE; i += DFTpts) {
#pragma HLS PIPELINE
#pragma HLS UNROLL factor=2
            int i_lower = i + numBF;
            DTYPE temp_R = X_R[i_lower] * c - X_I[i_lower] * s;
            DTYPE temp_I = X_I[i_lower] * c + X_R[i_lower] * s;
            Out_R[i_lower] = X_R[i] - temp_R;
            Out_I[i_lower] = X_I[i] - temp_I;
            Out_R[i] = X_R[i] + temp_R;
            Out_I[i] = X_I[i] + temp_I;
        }
        k += step;
    }
}

unsigned int reverse_bits(unsigned int input) {
    int i;
    unsigned int rev = 0;
    for (i = 0; i < M; i++) {
#pragma HLS UNROLL
        rev = (rev << 1) | (input & 1);
        input = input >> 1;
    }
    return rev;
}

void bit_reverse(DTYPE X_R[SIZE], DTYPE X_I[SIZE]) {
    unsigned int reversed;
    unsigned int i;
    DTYPE temp;
    for (i = 0; i < SIZE; i++) {
#pragma HLS PIPELINE
        reversed = reverse_bits(i);
        if (i <= reversed) {

            temp = X_R[i];
            X_R[i] = X_R[reversed];
            X_R[reversed] = temp;

            temp = X_I[i];
            X_I[i] = X_I[reversed];
            X_I[reversed] = temp;
        }
    }
}

void fft_streaming(DTYPE X_R[SIZE], DTYPE X_I[SIZE],
                   DTYPE OUT_R[SIZE], DTYPE OUT_I[SIZE]) {
    DTYPE Stage_R[M][SIZE], Stage_I[M][SIZE];
#pragma HLS ARRAY_PARTITION variable=Stage_R type=complete dim=1
#pragma HLS ARRAY_PARTITION variable=Stage_I type=complete dim=1
#pragma HLS ARRAY_PARTITION variable=Stage_R type=cyclic factor=2 dim=2
#pragma HLS ARRAY_PARTITION variable=Stage_I type=cyclic factor=2 dim=2

    bit_reverse(X_R, X_I);

    fft_stage(1, X_R, X_I, Stage_R[1], Stage_I[1]);

    stage_loop:
    for (int stage = 2; stage < M; stage = stage + 1) {
#pragma HLS UNROLL
        fft_stage(stage, Stage_R[stage - 1], Stage_I[stage - 1],
                  Stage_R[stage], Stage_I[stage]);
    }

    fft_stage(M, Stage_R[M - 1], Stage_I[M - 1], OUT_R, OUT_I);
}
