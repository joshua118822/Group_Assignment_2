// OPT-B: Opt-a (lookup tables) + ARRAY_PARTITION + UNROLL + PIPELINE.
//
// The two nested butterfly loops are rewritten as ONE loop of 64 butterflies, because a
// single loop with a fixed length can be pipelined and unrolled. The wiring is also made the same
// in every stage ("constant geometry"): butterfly t reads 2t and 2t+1, and writes t and t+64.
// With a fixed pattern, 4 butterflies running together never fight over the same memory bank.
// It is the same FFT with the same twiddle factors, so the answers are the same.
#include "fft.h"
#include "coefficients128.h"

// factor=4 below means: 4 butterflies calculated in parallel, and 4 memory banks per array.

unsigned int reverse_bits(unsigned int input) {
#pragma HLS INLINE
	unsigned int rev = 0;
	rev_loop:
	for (int i = 0; i < M; i++) {
#pragma HLS UNROLL
		rev = (rev << 1) | (input & 1);
		input = input >> 1;
	}
	return rev;
}

void fft_stage(int stage, DTYPE X_R[SIZE], DTYPE X_I[SIZE], DTYPE Out_R[SIZE], DTYPE Out_I[SIZE]) {
#pragma HLS INLINE off
#pragma HLS ARRAY_PARTITION variable=X_R cyclic factor=4
#pragma HLS ARRAY_PARTITION variable=X_I cyclic factor=4
#pragma HLS ARRAY_PARTITION variable=Out_R cyclic factor=4
#pragma HLS ARRAY_PARTITION variable=Out_I cyclic factor=4
#pragma HLS ARRAY_PARTITION variable=cos_table128 complete
#pragma HLS ARRAY_PARTITION variable=sin_table128 complete
	// Stage 1 uses only entry 0 of the tables, stage 2 uses 0 and 32, ..., stage 7 uses all 64.
	const unsigned int mask = (0x7Fu << (M - stage)) & (SIZE / 2 - 1);

	butterfly_loop:
	for (int t = 0; t < SIZE / 2; t++) {
#pragma HLS PIPELINE II=1
#pragma HLS UNROLL factor=4
		DTYPE c = cos_table128[t & mask];
		DTYPE s = sin_table128[t & mask];
		DTYPE up_R = X_R[2 * t], up_I = X_I[2 * t];
		DTYPE lo_R = X_R[2 * t + 1], lo_I = X_I[2 * t + 1];
		DTYPE temp_R = lo_R * c - lo_I * s;
		DTYPE temp_I = lo_I * c + lo_R * s;
		Out_R[t] = up_R + temp_R;
		Out_I[t] = up_I + temp_I;
		Out_R[t + SIZE / 2] = up_R - temp_R;
		Out_I[t + SIZE / 2] = up_I - temp_I;
	}
}

void fft_streaming(DTYPE X_R[SIZE], DTYPE X_I[SIZE], DTYPE OUT_R[SIZE], DTYPE OUT_I[SIZE]) {
	// Two buffers used in turn: A -> B -> A -> B ... Each is split into 4 memory banks.
	DTYPE A_R[SIZE], A_I[SIZE], B_R[SIZE], B_I[SIZE];
#pragma HLS ARRAY_PARTITION variable=A_R cyclic factor=4
#pragma HLS ARRAY_PARTITION variable=A_I cyclic factor=4
#pragma HLS ARRAY_PARTITION variable=B_R cyclic factor=4
#pragma HLS ARRAY_PARTITION variable=B_I cyclic factor=4

	// Read the inputs in, already in bit-reversed order. A memory port pair gives 2 samples per clock.
	load_loop:
	for (int i = 0; i < SIZE; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS UNROLL factor=2
		unsigned int r = reverse_bits(i);
		A_R[r] = X_R[i];
		A_I[r] = X_I[i];
	}

	stage_loop:
	for (int stage = 1; stage < M; stage += 2) { // stages 1 to 6
		fft_stage(stage, A_R, A_I, B_R, B_I);
		fft_stage(stage + 1, B_R, B_I, A_R, A_I);
	}
	fft_stage(M, A_R, A_I, B_R, B_I); // stage 7

	store_loop:
	for (int i = 0; i < SIZE; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS UNROLL factor=2
		OUT_R[i] = B_R[i];
		OUT_I[i] = B_I[i];
	}
}
