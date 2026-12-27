#ifndef FFT_H
#define FFT_H

typedef float DTYPE;
#define SIZE 128
#define M 7

void fft_stage(int stage, DTYPE X_R[SIZE], DTYPE X_I[SIZE], DTYPE Out_R[SIZE], DTYPE Out_I[SIZE]);
unsigned int reverse_bits(unsigned int input);
void bit_reverse(DTYPE X_R[SIZE], DTYPE X_I[SIZE]);
void fft_streaming(DTYPE X_R[SIZE], DTYPE X_I[SIZE], DTYPE OUT_R[SIZE], DTYPE OUT_I[SIZE]);

#endif
