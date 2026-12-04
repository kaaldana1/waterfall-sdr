"""Turn tb_waterfall_read's bus reads (avalon.txt) into a fake /dev/mem for arm/waterfall_read.c (scripts/run_waterfall_read_test.sh).

The image is the 2 MB lightweight bridge window with power_bram at WATERFALL_OFFSET (0x100000),
so waterfall_read can run on the Mac with -DMEM_PATH='"fake_mem.bin"' -DLW_BRIDGE_BASE=0.
"""
import struct

WATERFALL_OFFSET = 0x100000
REGS_WORD = 1 << 17

img = bytearray(0x200000)
regs = {}
for l in open('avalon.txt'):
    a, v = l.split(); a, v = int(a), int(v, 16)
    struct.pack_into('<I', img, WATERFALL_OFFSET + 4 * a, v)
    if a >= REGS_WORD: regs[a - REGS_WORD] = v
open('fake_mem.bin', 'wb').write(img)
print('registers:   status %d frames %d bins %d lanes %d rows_written %d' % tuple(regs[i] for i in range(5)))
