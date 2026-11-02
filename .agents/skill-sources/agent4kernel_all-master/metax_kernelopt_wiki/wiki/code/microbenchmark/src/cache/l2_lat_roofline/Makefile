
SRC = l2_lat_roofline.cu

EXE = l2_lat_roofline

NVCC_FLGAS = -O0 -std=c++17 -Xptxas -dlcm=cv -Xptxas -dscm=wt

metrics_clock := gpc__cycles_active.avg,gpc__cycles_elapsed.avg.per_second
metrics_memory := dram__bytes_read.sum,dram__bytes_read.sum.per_second
metrics_lsu := l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum.per_second,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum.per_second

metrics := ${metrics_clock},${metrics_memory},${metrics_lsu}

include ../../../common/common.mk
