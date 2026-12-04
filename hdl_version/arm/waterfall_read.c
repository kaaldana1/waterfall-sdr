/*
==================================================
waterfall_read: runs on the DE1-SoC's ARM (Linux)

Copies the FPGA's power bram (rtl/power_bram.sv) into a file:
little-endian uint32 powers, one row of BINS per frame, frames in order.

build on the board:  gcc -O2 -o waterfall_read waterfall_read.c
run as root:         sudo ./waterfall_read waterfall.bin
copy to the laptop:  scp root@<board ip>:waterfall.bin .
==================================================
*/
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>

/*
==================================================
Address map
==================================================
*/
#ifndef MEM_PATH
#define MEM_PATH "/dev/mem"
#endif

/* HPS-to-FPGA lightweight bridge window, fixed on Cyclone V */
#ifndef LW_BRIDGE_BASE
#define LW_BRIDGE_BASE 0xFF200000
#endif
#define LW_BRIDGE_SPAN 0x00200000

/* base address of the waterfall bridge on h2f_lw_axi_master in Platform Designer */
#ifndef WATERFALL_OFFSET
#define WATERFALL_OFFSET 0x00100000
#endif

/* power_bram registers live at word address bit 17 (AvalonAddrW - 1) */
#define REGS_WORD (1u << 17)
#define REG_STATUS 0
#define REG_FRAMES 1
#define REG_BINS 2
#define REG_LANES 3
#define REG_ROWS_WRITTEN 4

#define DONE_TIMEOUT_MS 5000

int main(int argc, char **argv)
{
	const char *out_path = argc > 1 ? argv[1] : "waterfall.bin";
	int ret = 1;
	uint32_t *rows = NULL;

	int fd = open(MEM_PATH, O_RDONLY | O_SYNC);
	if (fd < 0) {
		perror("open " MEM_PATH " (needs root)");
		return 1;
	}

	void *lw = mmap(NULL, LW_BRIDGE_SPAN, PROT_READ, MAP_SHARED, fd, LW_BRIDGE_BASE);
	if (lw == MAP_FAILED) {
		perror("mmap");
		close(fd);
		return 1;
	}

	/* every access is a real bus read, so keep them volatile and 32 bits wide */
	volatile uint32_t *bram = (volatile uint32_t *)((volatile uint8_t *)lw + WATERFALL_OFFSET);
	volatile uint32_t *regs = bram + REGS_WORD;

	/* top sets STATUS once the last batch is flushed */
	for (int waited_ms = 0; !(regs[REG_STATUS] & 1); waited_ms++) {
		if (waited_ms >= DONE_TIMEOUT_MS) {
			fprintf(stderr, "FPGA never reported done (rows written so far: %u)\n",
				(unsigned)regs[REG_ROWS_WRITTEN]);
			goto cleanup;
		}
		usleep(1000);
	}

	uint32_t frames = regs[REG_FRAMES];
	uint32_t bins = regs[REG_BINS];
	uint32_t lanes = regs[REG_LANES];
	uint32_t batches = (frames + lanes - 1) / lanes;

	if (!frames || !bins || !lanes || (uint64_t)batches * bins * lanes > REGS_WORD) {
		fprintf(stderr, "registers look wrong: frames %u bins %u lanes %u (wrong WATERFALL_OFFSET?)\n",
			(unsigned)frames, (unsigned)bins, (unsigned)lanes);
		goto cleanup;
	}

	rows = malloc((size_t)frames * bins * sizeof(*rows));
	if (!rows) {
		perror("malloc");
		goto cleanup;
	}

	/*
	==================================================
	Undo the interleave
	The flush writes all lanes (frames of a batch) side by side:
	bram word = (batch * bins + bin) * lanes + lane
	==================================================
	*/
	for (uint32_t frame = 0; frame < frames; frame++) {
		uint32_t batch = frame / lanes;
		uint32_t lane = frame % lanes;
		for (uint32_t bin = 0; bin < bins; bin++)
			rows[frame * bins + bin] = bram[(batch * bins + bin) * lanes + lane];
	}

	FILE *out = fopen(out_path, "wb");
	if (!out) {
		perror(out_path);
		goto cleanup;
	}
	size_t written = fwrite(rows, sizeof(*rows), (size_t)frames * bins, out);
	fclose(out);
	if (written != (size_t)frames * bins) {
		fprintf(stderr, "short write to %s\n", out_path);
		goto cleanup;
	}

	printf("wrote %u frames x %u bins to %s\n", (unsigned)frames, (unsigned)bins, out_path);
	ret = 0;

cleanup:
	free(rows);
	munmap(lw, LW_BRIDGE_SPAN);
	close(fd);
	return ret;
}
