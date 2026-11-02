MXCC = /opt/maca/mxgpu_llvm/bin/mxcc
MACA_INC = -I/opt/maca/include
MACA_LIB = -L/opt/maca/lib -lmcruntime -ldl

all: kernel_probe

kernel_probe: kernel_probe.maca
	$(MXCC) -o $@ $< $(MACA_INC) $(MACA_LIB)

clean:
	rm -f kernel_probe

.PHONY: all clean
