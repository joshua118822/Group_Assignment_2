#include <math.h>
#include "fft.h"

void fft_stage(int stage, DTYPE X_R[SIZE], DTYPE X_I[SIZE],
               DTYPE Out_R[SIZE], DTYPE Out_I[SIZE]) {
    int DFTpts = 1 << stage;
    int numBF = DFTpts / 2;
    int step = SIZE >> stage;
    int k = 0;
    DTYPE e = -6.283185307178f / DFTpts;
    DTYPE a = 0.0f;

    butterfly_loop:
    for (int j = 0; j < numBF; j++) {
        DTYPE c = cos(a);
        DTYPE s = sin(a);
        a = a + e;

        dft_loop:
        for (int i = j; i < SIZE; i += DFTpts) {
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

    bit_reverse(X_R, X_I);

    fft_stage(1, X_R, X_I, Stage_R[1], Stage_I[1]);

    stage_loop:
    for (int stage = 2; stage < M; stage = stage + 1) {
        fft_stage(stage, Stage_R[stage - 1], Stage_I[stage - 1],
                  Stage_R[stage], Stage_I[stage]);
    }

    fft_stage(M, Stage_R[M - 1], Stage_I[M - 1], OUT_R, OUT_I);
}
