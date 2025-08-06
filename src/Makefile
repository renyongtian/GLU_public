DEBUG = 0

CCCL_INC = \
	-I~/cccl/cub \
	-I~/cccl/thrust \
	-I~/cccl/libcudacxx/include

LU_INC = -Ipreprocess -I../include -Inicslu/include ${CCCL_INC}

PREPROCESS_LIBS = preprocess/preprocess.o nicslu/lib/nicslu.a nicslu/util/nicslu_util.a

NVCC = nvcc
CPP = g++
EXE = api_test

# 调试模式配置
DEBUG_CFLAGS = -O0 -g -m64 -Wall -std=c++11 $(LU_INC) -DGLU_DEBUG=${DEBUG}
DEBUG_NVCCFLAGS = -O0 -g -G -arch=sm_80 -std=c++11 -Xcompiler "$(LU_INC)"

# 默认使用发布模式（-O3），通过命令切换为调试模式
ifeq ($(DEBUG), 1)
    CFLAGS = $(DEBUG_CFLAGS)
    NVCCFLAGS = $(DEBUG_NVCCFLAGS)
else
	CFLAGS = -O3 -m64 -Wall -fPIC -std=c++11 $(LU_INC) -DGLU_DEBUG=${DEBUG}
	NVCCFLAGS = -O3 -lineinfo -Xcompiler "-fPIC" -arch=sm_80 -std=c++11 -Xcompiler $(LU_INC)
endif

#----------------------
# 对象文件
#----------------------
OBJS = Timer.o numeric.o symbolic.o api_test.o
GLU_OBJS = glu.o numeric.o symbolic.o preprocess/preprocess.o
GLU_LIBS = nicslu/lib/nicslu.a nicslu/util/nicslu_util.a

# 静态和动态库名称
GLU_LIB = libglu.a
GLU_SO  = libglu.so
TMP_DIR = tmp_ar

#----------------------
# 编译规则
#----------------------
.PHONY: all clean distclean

all: $(EXE) $(GLU_LIB) $(GLU_SO)

Timer.o: Timer.cpp
	$(CPP) $(CFLAGS) -c $< -o $@

numeric.o: numeric.cu
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

symbolic.o: symbolic.cc
	$(CPP) $(CFLAGS) -c $< -o $@

api_test.o: api_test.cpp
	$(CPP) $(CFLAGS) -c $< -o $@

glu.o: glu.cpp
	$(CPP) $(CFLAGS) -c $< -o $@

preprocess/preprocess.o:
	make -C preprocess/

nicslu/lib/nicslu.a:
	make -C nicslu/

nicslu/util/nicslu_util.a:
	make -C nicslu/

#----------------------
# 生成可执行程序
#----------------------
api_test: $(OBJS) $(GLU_LIB) $(GLU_SO)
	$(NVCC) $(OBJS) $(PREPROCESS_LIBS) $(GLU_LIB) -o $@

#----------------------
# 生成静态库 libglu.a
#----------------------
$(GLU_LIB): $(GLU_OBJS) $(GLU_LIBS)
	@echo ">>> Building static lib $@"
	rm -rf $(TMP_DIR)
	mkdir -p $(TMP_DIR)
	cd $(TMP_DIR) && ar x ../nicslu/lib/nicslu.a
	cd $(TMP_DIR) && ar x ../nicslu/util/nicslu_util.a
	ar rcs $@ $(GLU_OBJS) $(TMP_DIR)/*.o
	rm -rf $(TMP_DIR)

#----------------------
# 生成共享库 libglu.so
#----------------------
$(GLU_SO): $(GLU_OBJS) $(GLU_LIBS)
	@echo ">>> Building shared lib $@"
	$(NVCC) -shared -o $@ $(GLU_OBJS) $(GLU_LIBS) \
	    -L/usr/local/cuda/lib64 -lcudart

#----------------------
# 默认目标
#----------------------
all: $(EXE) $(GLU_LIB) $(GLU_SO)

#----------------------
# 清理
#----------------------
clean:
	rm -f *.o *~ *.so *.a $(EXE)
	make -C preprocess/ clean

distclean: clean
	make -C nicslu/ clean
