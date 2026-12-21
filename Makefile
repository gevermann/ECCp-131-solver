CC ?= cc
NVCC ?= nvcc
UNAME := $(shell uname -s)
ARCH := $(shell uname -m)
HAS_NVCC := $(shell command -v $(NVCC) >/dev/null 2>&1 && echo 1 || echo 0)

ifeq ($(ARCH),arm64)
  ARCH_FLAGS := -mcpu=native
else ifeq ($(ARCH),aarch64)
  ARCH_FLAGS := -mcpu=native
else
  ARCH_FLAGS := -march=native
endif

CFLAGS ?= -O3 -std=c11 $(ARCH_FLAGS) -Wall -Wextra -fPIC
CUDA_ARCH ?= native
CUDA_FLAGS ?= -O3 -arch=$(CUDA_ARCH) -std=c++17 -Xcompiler -fPIC,-Wall,-Wextra

ifeq ($(UNAME),Darwin)
  CPU_LIB := native/libeccp131_cpu_replay.dylib
  RADIX_LIB := native/libeccp131_radix_store.dylib
  CUDA_LIB :=
else
  CPU_LIB := native/libeccp131_cpu_replay.so
  RADIX_LIB := native/libeccp131_radix_store.so
  ifeq ($(HAS_NVCC),1)
    CUDA_LIB := native/libeccp131_cuda.so
  else
    CUDA_LIB :=
  endif
endif

all: $(CPU_LIB) $(RADIX_LIB) $(CUDA_LIB)

cuda: native/libeccp131_cuda.so native/libeccp131_cpu_replay.so native/libeccp131_radix_store.so

native/libeccp131_cpu_replay.dylib native/libeccp131_cpu_replay.so: native/eccp131_cpu_replay.c
	$(CC) $(CFLAGS) -shared $< -o $@

native/libeccp131_radix_store.dylib native/libeccp131_radix_store.so: native/eccp131_radix_store.c
	$(CC) $(CFLAGS) -shared $< -o $@

native/libeccp131_cuda.so: native/eccp131_cuda.cu
	$(NVCC) $(CUDA_FLAGS) --shared $< -o $@

test: all
	python3 -u tests/test_eccp131_solver.py -v
	python3 -u tests/test_eccp131_cluster.py -v
	python3 -u tests/test_nanoclimb_harness.py -v

bench: cuda
	python3 -u eccp131_solver.py --bench

clean:
	rm -f native/libeccp131_cpu_replay.dylib native/libeccp131_cpu_replay.so native/libeccp131_radix_store.dylib native/libeccp131_radix_store.so native/libeccp131_cuda.so

.PHONY: all cuda test bench clean
