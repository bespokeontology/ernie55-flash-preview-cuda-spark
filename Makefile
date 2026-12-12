# SPDX-License-Identifier: Apache-2.0
# Pure-C++17 / CUDA Blackwell (sm_120 + sm_121a) Makefile for ERNIE-5.5-Flash-Preview WHT128-HLUT4

CXX ?= g++
NVCC ?= $(shell command -v nvcc 2>/dev/null || ls /usr/local/cuda-13.0/bin/nvcc /usr/local/cuda/bin/nvcc 2>/dev/null | head -n1)
CUOBJDUMP ?= $(shell command -v cuobjdump 2>/dev/null || ls /usr/local/cuda-13.0/bin/cuobjdump /usr/local/cuda/bin/cuobjdump 2>/dev/null | head -n1)
HOST_ARCH ?= $(shell $(CXX) -dumpmachine 2>/dev/null || uname -m)

CUDA_HOME ?= $(shell if [ -n "$(NVCC)" ]; then dirname "$$(dirname "$(NVCC)")"; elif [ -d /usr/local/cuda-13.0 ]; then echo /usr/local/cuda-13.0; else echo /usr/local/cuda; fi)
ENABLE_CUDA ?= $(if $(NVCC),1,0)
USE_PCRE2 ?= $(shell printf '#define PCRE2_CODE_UNIT_WIDTH 8\n#include <pcre2.h>\nint main(){return 0;}\n' | $(CXX) -x c++ - -lpcre2-8 -o /tmp/.pcre2_chk_$$$$ 2>/dev/null && rm -f /tmp/.pcre2_chk_$$$$ && echo 1 || echo 0)

PREFIX_MAP := -ffile-prefix-map=$(CURDIR)=.
COMMON_CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -Werror $(PREFIX_MAP) -Isrc -Icuda -pthread

ifneq ($(findstring aarch64,$(HOST_ARCH)),)
  ARCH_FLAGS := -march=armv8.2-a+crc+fp16
else ifneq ($(findstring x86_64,$(HOST_ARCH)),)
  ARCH_FLAGS := -msse4.2 -mavx2 -mfma
else
  ARCH_FLAGS :=
endif

ifeq ($(USE_PCRE2),1)
  PCRE2_CXXFLAGS := -DERNIE55_USE_PCRE2=1
  PCRE2_LDFLAGS  := -lpcre2-8
else
  PCRE2_CXXFLAGS := -DERNIE55_USE_PCRE2=0
  PCRE2_LDFLAGS  :=
endif

OPENMP_FLAGS := -fopenmp
CXXFLAGS := $(COMMON_CXXFLAGS) $(ARCH_FLAGS) $(PCRE2_CXXFLAGS) $(OPENMP_FLAGS)
LDFLAGS  := -pthread $(OPENMP_FLAGS) $(PCRE2_LDFLAGS)

CUDA_GENCODE ?= -gencode arch=compute_120,code=sm_120 -gencode arch=compute_121a,code=sm_121a
NVCCFLAGS := -std=c++17 -O3 -lineinfo --ptxas-options=-v -Xcompiler "$(PREFIX_MAP) -Wall -Wextra" -DERNIE55_ENABLE_CUDA=1 -Isrc -Icuda $(CUDA_GENCODE)

CUDA_TARGET_LIB := $(shell ls -d $(CUDA_HOME)/targets/*-linux/lib $(CUDA_HOME)/lib64 2>/dev/null | head -n1)
CUDA_TARGET_INC := $(shell ls -d $(CUDA_HOME)/targets/*-linux/include $(CUDA_HOME)/include 2>/dev/null | head -n1)

comma := ,
ifeq ($(ENABLE_CUDA),1)
  CUDA_CXXFLAGS := -DERNIE55_ENABLE_CUDA=1 -I$(CUDA_HOME)/include $(if $(CUDA_TARGET_INC),-I$(CUDA_TARGET_INC),)
  CUDA_LDFLAGS  := -L$(CUDA_HOME)/lib64 $(if $(CUDA_TARGET_LIB),-L$(CUDA_TARGET_LIB) -Wl$(comma)-rpath$(comma)$(CUDA_TARGET_LIB),) -Wl,-rpath,$(CUDA_HOME)/lib64 -lcudart -lnccl
  CUDA_OBJS     := build/wht128_hlut4_kernels.o build/mla_dsa_kernels.o
else
  CUDA_CXXFLAGS := -DERNIE55_ENABLE_CUDA=0
  CUDA_LDFLAGS  :=
  CUDA_OBJS     :=
endif

SRC_OBJS := \
  build/ernie55_tokenizer.o \
  build/safetensors_direct.o \
  build/ernie55_cuda_runtime.o

BINS_CORE := \
  bin/ernie55_cuda_fe \
  bin/ernie55_cuda_verify_unit \
  bin/ernie55_cuda_verify_gates

BINS_TOOLS := \
  bin/hf_pull \
  bin/svg_plates \
  bin/pdf_monograph \
  bin/sanitize_session \
  bin/sanitize_verifier

.PHONY: all host cuda cuda-aarch64 audit-ptx verify-unit verify-sanitize clean dirs

all: dirs $(BINS_CORE) $(BINS_TOOLS)

host: dirs
	$(MAKE) ENABLE_CUDA=0 $(BINS_CORE) $(BINS_TOOLS)

cuda: dirs
	@test -n "$(NVCC)" || (echo "[ERR] nvcc not found; install cuda-toolkit-13-0 + libnccl-dev or pass NVCC=..." && exit 1)
	$(MAKE) ENABLE_CUDA=1 $(CUDA_OBJS) $(BINS_CORE) $(BINS_TOOLS)

cuda-aarch64: cuda
	@cp -f bin/ernie55_cuda_fe bin/ernie55_cuda_spark_linux_aarch64

dirs:
	@mkdir -p build bin artifacts docs/figures

build/ernie55_tokenizer.o: src/ernie55_tokenizer.cpp src/ernie55_tokenizer.hpp src/ernie55_json.hpp | dirs
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/safetensors_direct.o: src/safetensors_direct.cpp src/safetensors_direct.hpp src/platform_simd.hpp src/ernie55_config.hpp | dirs
	$(CXX) $(CXXFLAGS) $(CUDA_CXXFLAGS) -c $< -o $@

build/ernie55_cuda_runtime.o: src/ernie55_cuda_runtime.cpp src/ernie55_cuda_runtime.hpp src/ernie55_config.hpp src/ernie55_tree_spec.hpp src/ernie55_dspark.hpp src/ernie55_ngram_lookahead.hpp src/safetensors_direct.hpp cuda/wht128_hlut4_kernels.cuh cuda/mla_dsa_kernels.cuh | dirs
	$(CXX) $(CXXFLAGS) $(CUDA_CXXFLAGS) -c $< -o $@

build/wht128_hlut4_kernels.o: cuda/wht128_hlut4_kernels.cu cuda/wht128_hlut4_kernels.cuh src/ernie55_config.hpp | dirs
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/mla_dsa_kernels.o: cuda/mla_dsa_kernels.cu cuda/mla_dsa_kernels.cuh src/ernie55_config.hpp | dirs
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

bin/ernie55_cuda_fe: src/ernie55_cuda_fe.cpp $(SRC_OBJS) $(CUDA_OBJS) | dirs
	$(CXX) $(CXXFLAGS) $(CUDA_CXXFLAGS) $< $(SRC_OBJS) $(CUDA_OBJS) $(LDFLAGS) $(CUDA_LDFLAGS) -o $@

bin/ernie55_cuda_verify_unit: tools/ernie55_cuda_verify_unit.cpp $(SRC_OBJS) $(CUDA_OBJS) | dirs
	$(CXX) $(CXXFLAGS) $(CUDA_CXXFLAGS) $< $(SRC_OBJS) $(CUDA_OBJS) $(LDFLAGS) $(CUDA_LDFLAGS) -o $@

bin/ernie55_cuda_verify_gates: tools/ernie55_cuda_verify_gates.cpp $(SRC_OBJS) $(CUDA_OBJS) | dirs
	$(CXX) $(CXXFLAGS) $(CUDA_CXXFLAGS) $< $(SRC_OBJS) $(CUDA_OBJS) $(LDFLAGS) $(CUDA_LDFLAGS) -o $@

bin/hf_pull: tools/hf_pull.cpp src/ernie55_json.hpp | dirs
	$(CXX) $(COMMON_CXXFLAGS) $(ARCH_FLAGS) $< -pthread -o $@

bin/svg_plates: tools/svg_plates.cpp src/ernie55_json.hpp | dirs
	$(CXX) $(COMMON_CXXFLAGS) $(ARCH_FLAGS) $< -pthread -o $@

bin/pdf_monograph: tools/pdf_monograph.cpp src/ernie55_json.hpp | dirs
	$(CXX) $(COMMON_CXXFLAGS) $(ARCH_FLAGS) $< -o $@

bin/sanitize_session: tools/sanitize_session.cpp | dirs
	$(CXX) $(COMMON_CXXFLAGS) $(ARCH_FLAGS) $< -o $@

bin/sanitize_verifier: tools/sanitize_verifier.cpp | dirs
	$(CXX) $(COMMON_CXXFLAGS) $(ARCH_FLAGS) $< -o $@

audit-ptx: cuda
	@echo "=== Checking zero .py files and INV-CS-02 Wave-17 HLUT4-only lock ==="
	@test "$$(find . -maxdepth 4 -name '*.py' | wc -l)" -eq 0
	@echo "=== Auditing CUDA resource usage (0 stack frame, 0 spills, 0 device sinf/cosf) ==="
	@$(CUOBJDUMP) --dump-resource-usage bin/ernie55_cuda_verify_unit | tee build/ptx_resource_usage.txt
	@! grep -E "stack frame|spill stores|spill loads" build/ptx_resource_usage.txt | grep -v "0 bytes"
	@! $(CUOBJDUMP) -ptx bin/ernie55_cuda_verify_unit | grep -E "\b(sinf|cosf|__sinf|__cosf)\b"
	@echo "[PASS] audit-ptx: 0 spills, 0 stack frame, 0 device sinf/cosf"

verify-unit: bin/ernie55_cuda_verify_unit
	./bin/ernie55_cuda_verify_unit

verify-sanitize: bin/sanitize_verifier
	./bin/sanitize_verifier --mode workspace --no-aer

clean:
	rm -rf build bin

# ============================================================================
# Unified ISO/IEC 27001:2022, ISO/IEC 42001:2023, IEC 62304 4-SOUP,
# Hash-Only NIST FIPS 205 (SLH-DSA), Kolmogorov-Cramer-Dumitrescu &
# Stage-14 California Statutory + 22-Standard ISO/FDA/NIST Conformity Gate
# ============================================================================
ISO_CXX      ?= g++
ISO_CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -Werror -fPIE -pie -Wl,-z,relro,-z,now -Wl,-z,noexecstack -ffile-prefix-map="$(CURDIR)"=.
ISO_PACK_DIR := iso-audit-pack
ISO_REC_DIR  := $(ISO_PACK_DIR)/receipts
ISO_ART_DIR  := $(ISO_PACK_DIR)/artifacts
DAEMON_ELFS  ?= --elf bin/iso_evidence_verifier --elf bin/kolmogorov_dumitrescu_metrology_verifier --elf bin/iso_conformance_pdf --elf bin/california_statutory_verifier

.PHONY: iso-tools california-audit iso-evidence iso-clean

bin/california_statutory_verifier: tools/california_statutory_verifier.cpp
	@mkdir -p bin
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/california_statutory_verifier.cpp -o bin/california_statutory_verifier

iso-tools: bin/california_statutory_verifier
	@mkdir -p bin $(ISO_REC_DIR) $(ISO_ART_DIR)
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/iso_evidence_verifier.cpp -o bin/iso_evidence_verifier
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/kolmogorov_dumitrescu_metrology_verifier.cpp -o bin/kolmogorov_dumitrescu_metrology_verifier
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/iso_conformance_pdf.cpp -o bin/iso_conformance_pdf
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/iso_svg_plates.cpp -o bin/iso_svg_plates

california-audit: bin/california_statutory_verifier
	@mkdir -p $(ISO_REC_DIR)
	./bin/california_statutory_verifier \
		--doc $(ISO_PACK_DIR)/CALIFORNIA_STATUTORY_CONFORMITY.md \
		--iso-receipt $(ISO_REC_DIR)/iso_technical_evidence_receipt.json \
		--json $(ISO_REC_DIR)/california_statutory_conformity_receipt.json

iso-evidence: iso-tools
	@BIND_ARG=""; \
	if [ -f "$(ISO_REC_DIR)/locked_silicon_binding.json" ]; then \
		BIND_ARG="--binding-file $(ISO_REC_DIR)/locked_silicon_binding.json"; \
	fi; \
	./bin/kolmogorov_dumitrescu_metrology_verifier --self-test $$BIND_ARG \
		--json $(ISO_REC_DIR)/kolmogorov_dumitrescu_metrology_receipt.json
	./bin/iso_conformance_pdf --self-test --pages 4 --verify-zero-pii \
		--out $(ISO_ART_DIR)/iso_conformance_dossier_4page.pdf
	./bin/iso_svg_plates --out-dir $(ISO_ART_DIR)
	@for svg in $(ISO_ART_DIR)/*.svg; do \
		[ -f "$$svg" ] || continue; \
		./bin/california_statutory_verifier \
			--stamp-sb942-svg "$$svg" \
			--system "bespoke-ontology-iso-plate" \
			--version "v1.0.3-iso-california" \
			--timestamp "2026-12-09T00:00:00Z"; \
		./bin/california_statutory_verifier --verify-sb942 "$$svg"; \
	done
	./bin/iso_evidence_verifier --self-test \
		$(DAEMON_ELFS) \
		--hash-file $(ISO_PACK_DIR)/CALIFORNIA_STATUTORY_CONFORMITY.md \
		--hash-file tools/california_statutory_verifier.cpp \
		--ssh-conf $(ISO_PACK_DIR)/ssh/99-pq-only.conf \
		--sbom $(ISO_REC_DIR)/cyclonedx_1_5_minimal_soup.json \
		--json $(ISO_REC_DIR)/iso_technical_evidence_receipt.json \
		--sha512sums $(ISO_REC_DIR)/SHA512SUMS.txt \
		--slhdsa-out $(ISO_REC_DIR)/SHA512SUMS.txt.slhdsa
	$(MAKE) california-audit
	@EXTRA_HASH=""; \
	for f in \
		$(ISO_REC_DIR)/locked_silicon_binding.json \
		$(ISO_REC_DIR)/production_daemon_elf_audit_receipt.json \
		$(ISO_REC_DIR)/production_daemon_cyclonedx_1_5_sbom.json \
		$(ISO_ART_DIR)/plate_iso_01_zero_egress_boundary.svg \
		$(ISO_ART_DIR)/plate_iso_02_dumitrescu_kolmogorov.svg; do \
		if [ -f "$$f" ]; then EXTRA_HASH="$$EXTRA_HASH --hash-file $$f"; fi; \
	done; \
	./bin/iso_evidence_verifier --self-test \
		$(DAEMON_ELFS) \
		--hash-file $(ISO_REC_DIR)/kolmogorov_dumitrescu_metrology_receipt.json \
		--hash-file $(ISO_REC_DIR)/california_statutory_conformity_receipt.json \
		--hash-file $(ISO_ART_DIR)/iso_conformance_dossier_4page.pdf \
		--hash-file $(ISO_PACK_DIR)/SOA_ISO27001_42001_IEC62304.md \
		--hash-file $(ISO_PACK_DIR)/CALIFORNIA_STATUTORY_CONFORMITY.md \
		--hash-file $(ISO_PACK_DIR)/README_ISO_KOLMOGOROV_DUMITRESCU_CALLOUT.md \
		--hash-file tools/california_statutory_verifier.cpp \
		--hash-file GEMINI.md \
		--hash-file NEON_OVERNIGHT_MASTER_WORK_ORDER_ISO_KOLMOGOROV_DUMITRESCU.md \
		$$EXTRA_HASH \
		--ssh-conf $(ISO_PACK_DIR)/ssh/99-pq-only.conf \
		--sbom $(ISO_REC_DIR)/cyclonedx_1_5_minimal_soup.json \
		--json $(ISO_REC_DIR)/iso_technical_evidence_receipt.json \
		--sha512sums $(ISO_REC_DIR)/SHA512SUMS.txt \
		--slhdsa-out $(ISO_REC_DIR)/SHA512SUMS.txt.slhdsa
	@TMPCHK=$$(mktemp -d); \
	cp -f $(ISO_REC_DIR)/* "$$TMPCHK/"; \
	cp -f $(ISO_ART_DIR)/iso_conformance_dossier_4page.pdf "$$TMPCHK/"; \
	for svg in $(ISO_ART_DIR)/*.svg; do [ -f "$$svg" ] && cp -f "$$svg" "$$TMPCHK/"; done; \
	cp -f $(ISO_PACK_DIR)/SOA_ISO27001_42001_IEC62304.md \
	      $(ISO_PACK_DIR)/CALIFORNIA_STATUTORY_CONFORMITY.md \
	      $(ISO_PACK_DIR)/README_ISO_KOLMOGOROV_DUMITRESCU_CALLOUT.md \
	      tools/california_statutory_verifier.cpp \
	      GEMINI.md \
	      NEON_OVERNIGHT_MASTER_WORK_ORDER_ISO_KOLMOGOROV_DUMITRESCU.md "$$TMPCHK/"; \
	for tok in $(DAEMON_ELFS); do [ "$$tok" = "--elf" ] && continue; [ -f "$$tok" ] && cp -f "$$tok" "$$TMPCHK/"; done; \
	(cd "$$TMPCHK" && sha512sum -c SHA512SUMS.txt); \
	rm -rf "$$TMPCHK"
	./bin/iso_evidence_verifier --verify-slhdsa $(ISO_REC_DIR)/SHA512SUMS.txt $(ISO_REC_DIR)/SHA512SUMS.txt.slhdsa

iso-clean:
	rm -f bin/iso_evidence_verifier bin/kolmogorov_dumitrescu_metrology_verifier bin/iso_conformance_pdf bin/iso_svg_plates bin/california_statutory_verifier
