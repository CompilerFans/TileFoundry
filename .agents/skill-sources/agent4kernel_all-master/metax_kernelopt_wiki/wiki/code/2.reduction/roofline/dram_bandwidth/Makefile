CC = nvcc

SRC = dram_bandwidth.cu

EXE = dram_bandwidth.x

GENCODE_SM80 ?= -arch=sm_80
# GENCODE_SM86 ?= -arch=sm_86
# GENCODE_SM89 ?= -arch=sm_89

CUOPTS ?=  $(GENCODE_SM80) $(GENCODE_SM86) $(GENCODE_SM89)

$(EXE): $(SRC)
	$(CC) --resource-usage $(NVCC_FLGAS) $(CUOPTS) $(SRC) -o $(EXE)

clean:
	rm -f *.o; rm -f $(EXE); rm -f *.txt ; rm -f *.csv 

run:
	./$(EXE)