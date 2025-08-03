# Makefile
DEBUG = 0

CCCL_INC = \
	-I~/cccl/cub \
	-I~/cccl/thrust \
	-I~/cccl/libcudacxx/include \
	-I/usr/local/cuda-12.9/include \
	# -I/usr/local/include/cuda 

LU_INC = -Ipreprocess -I../include -Inicslu/include ${CCCL_INC}

PREPROCESS_LIBS = preprocess/preprocess.o nicslu/lib/nicslu.a nicslu/util/nicslu_util.a

NVCC = nvcc
CPP = g++
EXE = api_test
# 调试模式配置
DEBUG_CFLAGS = -O0 -g -m64 -Wall -std=c++11 $(LU_INC) -DGLU_DEBUG=${DEBUG}
DEBUG_NVCCFLAGS = -O0 -g -G -arch=sm_80 -std=c++11 -Xcompiler $(LU_INC)

# 默认使用发布模式（-O3），通过命令切换为调试模式
ifeq ($(DEBUG), 1)
    CFLAGS = $(DEBUG_CFLAGS)
    NVCCFLAGS = $(DEBUG_NVCCFLAGS)
else
    CFLAGS = -O3 -m64 -Wall -std=c++11 $(LU_INC) -DGLU_DEBUG=${DEBUG}
    NVCCFLAGS = -O3 -lineinfo -arch=sm_80 -std=c++11 -Xcompiler $(LU_INC)
endif

MAIN: $(EXE)

# api_test: Timer.o numeric.o symbolic.o glu.o api_test.o $(PREPROCESS_LIBS)
# 	$(NVCC) $^ -o $@

api_test: Timer.o numeric.o symbolic.o api_test.o $(PREPROCESS_LIBS) $(GLU_LIB)
	$(NVCC) $^ -o $@ -L. -lglu

Timer.o: Timer.cpp
	$(CPP) $(CFLAGS) -c $< -o $@

numeric.o: numeric.cu
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

symbolic.o: symbolic.cc
	$(CPP) $(CFLAGS) -c $< -o $@

glu.o: glu.cpp
	$(CPP) $(CFLAGS) -c $< -o $@

api_test.o: api_test.cpp
	$(CPP) $(CFLAGS) -c $< -o $@

preprocess/preprocess.o:
	make -C preprocess/

nicslu/lib/nicslu.a:
	make -C nicslu/

nicslu/lib/nicslu_util.a:
	make -C nicslu/
# 静态库名称
GLU_LIB = libglu.a

# 生成 glu 的静态库
$(GLU_LIB): glu.o
	ar rcs $@ $^



clean:
	rm -f *.o *~ *.so $(EXE)
	make -C preprocess/ clean

distclean:
	rm -f *.o *~ *.so $(EXE)
	make -C nicslu/ clean
	make -C preprocess/ clean
