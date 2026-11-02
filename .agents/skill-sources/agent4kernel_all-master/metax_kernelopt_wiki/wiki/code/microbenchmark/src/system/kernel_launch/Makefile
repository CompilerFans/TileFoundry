SRC = kernel_launch.cu

EXE = kernel_launch.x



include  ../../../common/common.mk

plot: exe
	./$(EXE) > result.csv
	python plot.py
