SRC = float_maxflops.cu
EXE = float_maxflops.x

CC := nvcc

GENCODE_SM80 ?= -arch=sm_80
# GENCODE_SM86 ?= -arch=sm_86
# GENCODE_SM89 ?= -arch=sm_89

NVCC_FLGAS ?=  $(GENCODE_SM80) $(GENCODE_SM86) $(GENCODE_SM89)

release:
	$(CC) --resource-usage $(NVCC_FLGAS) $(SRC) -o $(EXE) 

clean:
	rm -f *.o; rm -f $(EXE); rm -f *.txt ; rm -f *.csv 

run:
	./$(EXE)

ptx:
	cuobjdump -ptx ./$(EXE) |  tee ptx.txt

sass:
	cuobjdump -sass ./$(EXE) | tee sass.txt