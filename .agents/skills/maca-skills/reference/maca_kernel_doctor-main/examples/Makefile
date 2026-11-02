MXCC = /opt/maca/mxgpu_llvm/bin/mxcc
MXCC_FLAGS = -c --resource-usage
MXCC_LIBS = -I/opt/maca/include -L/opt/maca/lib -lmcruntime -Wl,-rpath,/opt/maca/lib

EXAMPLES = 01_register_spill \
           02_low_occupancy_smem \
           03_low_occupancy_regs \
           04_suboptimal_blocksize \
           05_tiny_kernel \
           07_registers_private \
           09_streg_pressure \
           11_asm_output \
           12_save_temps

SWEEP_SIZES = 1024 960 896 832 768 704 640 576 512 448 384 320 256 192 128 64

all: $(addsuffix .o,$(EXAMPLES)) 01_register_spill.out 06_executable_app.out

# Register sweep: compile 10_register_sweep with different BLOCK_SIZE
sweep: $(foreach bs,$(SWEEP_SIZES),10_register_sweep_$(bs).o)

10_register_sweep_%.o: 10_register_sweep.maca
	$(MXCC) $(MXCC_FLAGS) -DBLOCK_SIZE=$* $< -o $@

%.o: %.maca
	$(MXCC) $(MXCC_FLAGS) $< -o $@

# 汇编输出示例
11_asm_output.s: 11_asm_output.maca
	$(MXCC) -aop -S $< -o $@

# 中间文件示例
12_save_temps/12_save_temps.o: 12_save_temps.maca
	mkdir -p 12_save_temps
	$(MXCC) -aop -save-temps $< -o $@

01_register_spill.out: 01_register_spill.maca
	$(MXCC) $< -o $@ $(MXCC_LIBS)

06_executable_app.out: 06_executable_app.maca
	$(MXCC) $< -o $@ $(MXCC_LIBS)

clean:
	rm -f *.o *.out *.s
	rm -rf 12_save_temps

.PHONY: all clean