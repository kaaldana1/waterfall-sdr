/*
 * c_reference: run the C version's DSP chain (c_version/src/main.c) on the
 * recorded samples in memory.hex and print |X[k]|^2 for every frame and bin.
 *
 * DSP_iq_to_complex, DSP_hann_window, DSP_FFT_in_place, DSP_reverse_bit and
 * DSP_calculate_power are copied from main.c unchanged (only made static and
 * stripped of the dongle/SDL code), so the numbers are exactly what the C
 * waterfall computes, in double precision, before the dB conversion.
 *
 * memory.hex holds {I, Q} as two's complement (raw ^ 0x80), so each byte is
 * XORed back to the dongle's offset-binary value before DSP_iq_to_complex,
 * the same as DSP() sees it.
 *
 * build: cc -O2 -o c_reference c_reference.c -lm
 * usage: c_reference <memory.hex> <fft_size> <frames>   (writes to stdout)
 * output: "frame bin power" per line
 */
#include <complex.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define DSP_SIZE_LE_ZERO -1

static int DSP_reverse_bit(int i, int bits)
{
	int reversed = 0;
	for (int j = 0; j < bits; j++) {
		reversed = (reversed << 1) | (i & 1);
		i >>= 1;
	}
	return reversed;
}

static double complex DSP_iq_to_complex(uint8_t I_sample, uint8_t Q_sample)
{
	double I0 = ((double)I_sample - 127.5);
	double Q0 = ((double)Q_sample - 127.5);
	return (I0 + I * Q0);
}

static int DSP_hann_window(double complex *x, int fft_size)
{
	for (int n = 0; n < fft_size; n++) {
		double window = 0.5 * (1.0 - cos((2.0 * M_PI * n) / (fft_size - 1)));
		x[n] *= window;
	}
	return 0;
}

static int DSP_FFT_in_place(double complex *x, int fft_size, int sign)
{
	if (fft_size <= 0) { return DSP_SIZE_LE_ZERO; }
	int num_bits = (int)log2((double)fft_size);

	for (int i = 0; i < fft_size; i++) {
		int j = DSP_reverse_bit(i, num_bits);
		if (j > i) {
			double complex tmp = x[i];
			x[i] = x[j];
			x[j] = tmp;
		}
	}

	for (int block_length = 2; block_length <= fft_size; block_length *= 2) {
		int half_length = block_length / 2;
		double complex twiddle_k = cexp((double)sign * 2.0 * M_PI * I / (double)block_length);
		for (int block_start = 0; block_start < fft_size; block_start += block_length) {
			double complex twiddle = 1.0 + 0.0 * I;
			for (int butterfly = 0; butterfly < half_length; butterfly++) {
				int top_index = block_start + butterfly;
				int bottom_index = top_index + half_length;
				double complex a = x[top_index];
				double complex b = x[bottom_index];
				double complex t = twiddle * b;
				x[top_index] = a + t;
				x[bottom_index] = a - t;
				twiddle *= twiddle_k;
			}
		}
	}

	if (sign == 1) {
		for (int i = 0; i < fft_size; i++)
			x[i] /= (double)fft_size;
	}
	return 0;
}

static double DSP_calculate_power(double complex dft_coeff)
{
	double re = creal(dft_coeff);
	double im = cimag(dft_coeff);
	return (re * re + im * im);
}

int main(int argc, char **argv)
{
	if (argc != 4) {
		fprintf(stderr, "usage: %s <memory.hex> <fft_size> <frames>\n", argv[0]);
		return 1;
	}
	int fft_size = atoi(argv[2]);
	int frames = atoi(argv[3]);
	if (fft_size <= 0 || (fft_size & (fft_size - 1)) != 0 || frames <= 0) {
		fprintf(stderr, "fft_size must be a power of 2 and frames > 0\n");
		return 1;
	}

	FILE *hex = fopen(argv[1], "r");
	if (hex == NULL) { perror(argv[1]); return 1; }

	double complex *x = malloc(sizeof(double complex) * fft_size);
	if (x == NULL) { perror("malloc"); return 1; }

	printf("# frame bin power   (C DSP chain on %s)\n", argv[1]);
	for (int f = 0; f < frames; f++) {
		for (int n = 0; n < fft_size; n++) {
			unsigned word;
			if (fscanf(hex, "%x", &word) != 1) {
				fprintf(stderr, "%s: ran out of samples at frame %d, n %d\n", argv[1], f, n);
				return 1;
			}
			uint8_t I_raw = (uint8_t)((word >> 8) ^ 0x80); /* back to the dongle's offset binary */
			uint8_t Q_raw = (uint8_t)((word & 0xFF) ^ 0x80);
			x[n] = DSP_iq_to_complex(I_raw, Q_raw);
		}
		DSP_hann_window(x, fft_size);
		DSP_FFT_in_place(x, fft_size, -1);
		for (int k = 0; k < fft_size; k++)
			printf("%d %d %.6f\n", f, k, DSP_calculate_power(x[k]));
	}

	fclose(hex);
	free(x);
	return 0;
}
