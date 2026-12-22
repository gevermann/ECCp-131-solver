CC ?= cc
NVCC ?= nvcc
UNAME := $(shell uname -s)
ARCH := $(shell uname -m)
HAS_NVCC := $(shell command -v $(NVCC) >/dev/null 2>&1 && echo 1 || echo 0)

ifeq ($(ARCH),arm64)
  ARCH_FLAGS ?= -mcpu=native
else ifeq ($(ARCH),aarch64)
  ARCH_FLAGS ?= -mcpu=native
else
  ARCH_FLAGS ?= -march=native
endif

CFLAGS ?= -O3 -std=c11 $(ARCH_FLAGS) -Wall -Wextra -fPIC
CUDA_ARCH ?= native
NVCC_THREADS ?= 0
NVCC_MAJOR := $(shell $(NVCC) --version 2>/dev/null | sed -n 's/.*release \([0-9][0-9]*\)\..*/\1/p' | head -n 1)
CUDA_FLAGS ?= -Wno-deprecated-gpu-targets -O3 -arch=$(CUDA_ARCH) -std=c++17 -Xcompiler -fPIC,-Wall,-Wextra
# CUDA 13+ removed offline compilation for Pascal (sm_61) and Volta (sm_70); auto-gate them on nvcc major version.
CUDA_FATBIN_LEGACY_GENCODE := \
	-gencode arch=compute_61,code=sm_61 \
	-gencode arch=compute_70,code=sm_70
ifeq ($(shell test -n "$(NVCC_MAJOR)" && [ "$(NVCC_MAJOR)" -ge 13 ] && echo 1 || echo 0),1)
  CUDA_FATBIN_LEGACY_GENCODE :=
endif
CUDA_FATBIN_GENCODE ?= $(CUDA_FATBIN_LEGACY_GENCODE) \
	-gencode arch=compute_75,code=sm_75 \
	-gencode arch=compute_80,code=sm_80 \
	-gencode arch=compute_86,code=sm_86 \
	-gencode arch=compute_89,code=sm_89 \
	-gencode arch=compute_90,code=sm_90 \
	-gencode arch=compute_100,code=sm_100 \
	-gencode arch=compute_120,code=sm_120 \
	-gencode arch=compute_120,code=compute_120

ifeq ($(UNAME),Darwin)
  CPU_LIB := native/libeccp131_cpu_replay.dylib
  RADIX_LIB := native/libeccp131_radix_store.dylib
  CUDA_LIB :=
  METAL_LIB := native/libeccp131_metal.dylib
else
  CPU_LIB := native/libeccp131_cpu_replay.so
  RADIX_LIB := native/libeccp131_radix_store.so
  METAL_LIB :=
  ifeq ($(HAS_NVCC),1)
    CUDA_LIB := native/libeccp131_cuda.so
  else
    CUDA_LIB :=
  endif
endif

METAL_FLAGS ?= -O3 $(ARCH_FLAGS) -fobjc-arc -Wall -Wextra -fPIC -framework Metal -framework Foundation

all: $(CPU_LIB) $(RADIX_LIB) $(CUDA_LIB) $(METAL_LIB)

cuda: native/libeccp131_cuda.so native/libeccp131_cpu_replay.so native/libeccp131_radix_store.so

metal: native/libeccp131_metal.dylib native/libeccp131_cpu_replay.dylib native/libeccp131_radix_store.dylib

cuda-fatbin: native/libeccp131_cpu_replay.so native/libeccp131_radix_store.so
	$(NVCC) --threads $(NVCC_THREADS) --cudart static -Wno-deprecated-gpu-targets -O3 -std=c++17 $(CUDA_FATBIN_GENCODE) -Xcompiler -fPIC,-Wall,-Wextra -Xlinker --exclude-libs,ALL --shared native/eccp131_cuda.cu -o native/libeccp131_cuda.so

native/libeccp131_cpu_replay.dylib native/libeccp131_cpu_replay.so: native/eccp131_cpu_replay.c
	$(CC) $(CFLAGS) -shared $< -o $@

native/libeccp131_radix_store.dylib native/libeccp131_radix_store.so: native/eccp131_radix_store.c
	$(CC) $(CFLAGS) -shared $< -o $@

native/libeccp131_cuda.so: native/eccp131_cuda.cu
	$(NVCC) $(CUDA_FLAGS) --shared $< -o $@

native/libeccp131_metal.dylib: native/eccp131_metal.m
	$(CC) $(METAL_FLAGS) -shared $< -o $@

test: all
	python3 -u tests/test_eccp131_solver.py -v
	python3 -u tests/test_eccp131_cluster.py -v
	python3 -u tests/test_eccp131_metal.py -v
	python3 -u tests/test_worker_cli.py -v
	python3 -u tests/test_nanoclimb_harness.py -v

bench: all
	python3 -u eccp131_solver.py --bench

clean:
	rm -f native/libeccp131_cpu_replay.dylib native/libeccp131_cpu_replay.so native/libeccp131_radix_store.dylib native/libeccp131_radix_store.so native/libeccp131_cuda.so native/libeccp131_metal.dylib

.PHONY: all cuda metal cuda-fatbin test bench clean
