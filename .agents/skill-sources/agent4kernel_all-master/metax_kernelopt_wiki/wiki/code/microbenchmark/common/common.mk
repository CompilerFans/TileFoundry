VENDOR ?= NVIDIA
# VENDOR ?= METAX
BASE_DIR := $(shell pwd)
BIN_DIR := $(BASE_DIR)/../../../bin
COMMON_DIR := $(BASE_DIR)/../../../common
INCLUDE_DIR := $(COMMON_DIR)/include


ifeq ($(VENDOR),NVIDIA)
CC := nvcc
GENCODE_SM80 ?= -arch=sm_80 # A100
GENCODE_SM89 ?= -arch=sm_86 # 30x0
GENCODE_SM89 ?= -arch=sm_89 # 40x0
NVIDIA_ARCH ?=  $(GENCODE_SM80)
# metrics for roofline
metrics ?= gpc__cycles_elapsed.avg,sm__cycles_elapsed.sum,smsp__inst_executed.sum,sm__warps_active.avg.pct_of_peak_sustained_active,l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_st_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum,lts__t_sectors_srcunit_tex_op_read.sum,lts__t_sectors_srcunit_tex_op_write.sum,lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum,lts__t_sectors_srcunit_tex_op_write_lookup_hit.sum,lts__t_sector_op_read_hit_rate.pct,lts__t_sector_op_write_hit_rate.pct,lts__t_sectors_srcunit_tex_op_read.sum.per_second,dram__sectors_read.sum,dram__sectors_write.sum,dram__bytes_read.sum
# metrics for shader pipeline
# metrics := smsp__cycles_active.sum,smsp__pipe_alu_cycles_active.sum,smsp__pipe_fma_cycles_active.sum,smsp__pipe_fp64_cycles_active.sum,smsp__pipe_tensor_cycles_active.sum,smsp__pipe_tensor_op_dmma_cycles_active.sum,smsp__pipe_tensor_op_hmma_cycles_active.sum,smsp__pipe_tensor_op_imma_cycles_active.sum,smsp__pipe_shared_cycles_active.sum
sections ?= -o $(EXE).ncu-rep -f --section SpeedOfLight --section SpeedOfLight_HierarchicalTensorRooflineChart --section SpeedOfLight_RooflineChart --section Occupancy --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis_Chart --section ComputeWorkloadAnalysis --section WarpStateStats
VENDOR_FLAGS ?= -D_NVIDIA

else ifeq ($(VENDOR),METAX)

CC := cucc
VENDOR_FLAGS ?= -D_METAX -mllvm --metaxgpu-opt-private=memcpy2loadstore
endif

exe:
	$(CC) --resource-usage $(VENDOR_FLAGS) $(NVIDIA_ARCH) $(SRC) -o $(EXE) -I$(INCLUDE_DIR)
	if [ -d "$(BIN_DIR)" ]; then \
		cp $(EXE) $(BIN_DIR)/; \
	fi

clean:
	rm -f *.o; rm -f $(EXE);  rm -f *.txt; 

run:
	./$(EXE)

ifeq ($(VENDOR),NVIDIA)
ptx: exe
	cuobjdump -ptx ./$(EXE) |  tee ptx.txt

asm: exe 
	cuobjdump -sass ./$(EXE) | tee sass.txt

ncu:
	$(NCU)  --metrics $(metrics)  ./$(EXE)

ncu_section:
	$(NCU)  $(sections) ./$(EXE)

else ifeq ($(VENDOR),METAX)
asm: 
	$(CC) -aop -S $(VENDOR_FLAGS) $(SRC) -o $(EXE).s -I$(INCLUDE_DIR)
endif