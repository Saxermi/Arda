CC ?= cc
AR ?= ar
PYTHON ?= python3
PREFIX ?= /usr/local
DESTDIR ?=
BLAS ?= 0
LAPACK ?= 0
SANITIZE ?= 0
LTO ?= 0
VECMATH ?= 0
OPENMP ?= 0
HWLOC ?= 0
FFI ?= 0
MPI ?= 0
OPENCL ?= 0
OPENCL_LDLIBS ?= -lOpenCL
LLVM ?= 0
LLVM_CONFIG ?= llvm-config
REPRODUCIBLE ?= 0
MPICC ?= mpicc
MPIEXEC ?= mpirun
FUZZ_SEED ?= 20261129
FUZZ_CASES ?= 48
override CPPFLAGS += -D_XOPEN_SOURCE=700
CFLAGS ?= -std=c11 -O2 -g -Wall -Wextra -Wpedantic
override CFLAGS += -pthread
override LDLIBS += -lm -pthread
ifeq ($(BLAS),1)
override CPPFLAGS += -DARDA_BLAS
override LDLIBS += -lblas
endif
ifeq ($(LAPACK),1)
override CPPFLAGS += -DARDA_LAPACK
override LDLIBS += -llapack -lblas
endif
ifeq ($(OPENMP),1)
override CFLAGS += -fopenmp
override LDFLAGS += -fopenmp
endif
ifeq ($(HWLOC),1)
override CPPFLAGS += -DARDA_HWLOC
override LDLIBS += -lhwloc
endif
ifeq ($(VECMATH),1)
override CPPFLAGS += -DARDA_VECMATH
override LDLIBS += -lmvec
endif
ifeq ($(FFI),1)
override CPPFLAGS += -DARDA_FFI $(FFI_CPPFLAGS)
override LDLIBS += -lffi
endif
ifeq ($(LLVM),1)
LLVM_CPPFLAGS ?= $(shell $(LLVM_CONFIG) --cppflags)
LLVM_LDLIBS ?= $(shell $(LLVM_CONFIG) --ldflags --link-shared --libs core native orcjit passes --system-libs)
override CPPFLAGS += -DARDA_LLVM $(LLVM_CPPFLAGS)
override LDLIBS += $(LLVM_LDLIBS)
endif
ifeq ($(OPENCL),1)
override CPPFLAGS += -DARDA_OPENCL $(OPENCL_CPPFLAGS)
override LDLIBS += $(OPENCL_LDLIBS)
endif
ifeq ($(MPI),1)
override CC = $(MPICC)
override CPPFLAGS += -DARDA_MPI
endif
ifeq ($(LTO),1)
override CFLAGS += -flto
override LDFLAGS += -flto
endif
ifeq ($(SANITIZE),1)
override CFLAGS += -O1 -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie
override LDFLAGS += -fsanitize=address,undefined -no-pie
endif

ifeq ($(REPRODUCIBLE),1)
override CFLAGS += "-ffile-prefix-map=$(CURDIR)=."
endif

BUILD := build/blas$(BLAS)-lapack$(LAPACK)-sanitize$(SANITIZE)$(if $(filter 1,$(LTO)),-lto)$(if $(filter 1,$(VECMATH)),-vecmath)$(if $(filter 1,$(OPENMP)),-openmp)$(if $(filter 1,$(HWLOC)),-hwloc)$(if $(filter 1,$(FFI)),-ffi)$(if $(filter 1,$(MPI)),-mpi)$(if $(filter 1,$(LLVM)),-llvm)$(if $(filter 1,$(OPENCL)),-opencl)$(if $(filter 1,$(REPRODUCIBLE)),-repro)
override CFLAGS += -fPIC
SRC := $(wildcard src/*.c)
OBJ := $(patsubst src/%.c,$(BUILD)/%.o,$(SRC))
LIBOBJ := $(filter-out $(BUILD)/main.o,$(OBJ))
BIN := $(BUILD)/arda
STAMP := $(BUILD)/flags.txt
GENERATED := src/compute_source.h src/ode_source.h src/opt_source.h src/numerics_source.h src/uncertainty_source.h src/sim_source.h src/nn_source.h src/sciml_source.h src/distnn_source.h src/mlreport_source.h
FORMAT_FILES := $(filter-out $(GENERATED) src/native_mathml.h,$(wildcard src/*.c src/*.h)) include/arda.h tests/host_embed.c tests/host_allocation.c
.PHONY: fuzz all install test-install arda libarda.a libarda.so test test-reference test-host test-host-allocation test-python test-mpi sanitize clean FORCE check-generated format format-check
all: arda libarda.a libarda.so
arda: $(BIN)
	ln -sfn $(BIN) $@
libarda.a libarda.so: %: $(BUILD)/%
	ln -sfn $(BUILD)/$@ $@

# Track compiler/flag changes even when the source files did not change.
$(STAMP): FORCE
	@mkdir -p $(@D)
	@printf '%s\n' '$(CC)' '$(CPPFLAGS)' '$(CFLAGS)' '$(LDFLAGS)' '$(LDLIBS)' > $@.tmp
	@cmp -s $@.tmp $@ && rm -f $@.tmp || mv -f $@.tmp $@

$(BUILD)/%.o: src/%.c $(STAMP)
	$(CC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@
$(BUILD)/vm.o: $(GENERATED)
$(BIN): $(OBJ) $(STAMP)
	$(CC) $(OBJ) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD)/libarda.a: $(LIBOBJ) $(STAMP)
	$(AR) rcs $@ $(LIBOBJ)
$(BUILD)/libarda.so: $(LIBOBJ) $(STAMP) include/libarda.map
	$(CC) -shared $(LIBOBJ) $(filter-out -no-pie,$(LDFLAGS)) $(LDLIBS) -Wl,--version-script=include/libarda.map,-soname,libarda.so -o $@
-include $(OBJ:.o=.d)

src/compute_source.h: lib/compute.arda tools/embed_compute.py tools/embed_module.py
	$(PYTHON) tools/embed_compute.py
src/ode_source.h: lib/ode.arda tools/embed_ode.py tools/embed_module.py
	$(PYTHON) tools/embed_ode.py
src/opt_source.h: lib/opt.arda tools/embed_opt.py tools/embed_module.py
	$(PYTHON) tools/embed_opt.py
src/numerics_source.h: lib/numerics.arda tools/embed_numerics.py tools/embed_module.py
	$(PYTHON) tools/embed_numerics.py
src/uncertainty_source.h: lib/uncertainty.arda tools/embed_uncertainty.py tools/embed_module.py
	$(PYTHON) tools/embed_uncertainty.py
src/sim_source.h: lib/sim.arda tools/embed_sim.py tools/embed_module.py
	$(PYTHON) tools/embed_sim.py
src/nn_source.h: lib/nn.arda tools/embed_nn.py tools/embed_module.py
	$(PYTHON) tools/embed_nn.py
src/sciml_source.h: lib/sciml.arda tools/embed_sciml.py tools/embed_module.py
	$(PYTHON) tools/embed_sciml.py
src/distnn_source.h: lib/distnn.arda tools/embed_distnn.py tools/embed_module.py
	$(PYTHON) tools/embed_distnn.py
src/mlreport_source.h: lib/mlreport.arda tools/embed_mlreport.py tools/embed_module.py
	$(PYTHON) tools/embed_mlreport.py
check-generated:
	$(PYTHON) tools/embed_mathml.py --check-inputs
	$(PYTHON) tools/embed_compute.py --check
	$(PYTHON) tools/embed_sim.py --check
	$(PYTHON) tools/embed_ode.py --check
	$(PYTHON) tools/embed_opt.py --check
	$(PYTHON) tools/embed_numerics.py --check
	$(PYTHON) tools/embed_uncertainty.py --check
	$(PYTHON) tools/embed_nn.py --check
	$(PYTHON) tools/embed_sciml.py --check
	$(PYTHON) tools/embed_distnn.py --check
	$(PYTHON) tools/embed_mlreport.py --check

.PHONY: generate-mathml check-mathml
generate-mathml:
	$(PYTHON) tools/embed_mathml.py
check-mathml:
	$(PYTHON) tools/embed_mathml.py --check

install: $(BIN) $(BUILD)/libarda.a $(BUILD)/libarda.so
	install -d "$(DESTDIR)$(PREFIX)/bin" "$(DESTDIR)$(PREFIX)/lib" "$(DESTDIR)$(PREFIX)/include"
	install -d "$(DESTDIR)$(PREFIX)/libexec/arda/tools" "$(DESTDIR)$(PREFIX)/libexec/arda/python"
	install -d "$(DESTDIR)$(PREFIX)/libexec/arda/lib" "$(DESTDIR)$(PREFIX)/share/doc/arda"
	install -m 0755 $(BIN) "$(DESTDIR)$(PREFIX)/bin/arda"
	install -m 0644 $(BUILD)/libarda.a $(BUILD)/libarda.so "$(DESTDIR)$(PREFIX)/lib/"
	install -m 0644 include/arda.h "$(DESTDIR)$(PREFIX)/include/"
	install -m 0644 tools/arda_*.py "$(DESTDIR)$(PREFIX)/libexec/arda/tools/"
	install -m 0644 python/arda.py "$(DESTDIR)$(PREFIX)/libexec/arda/python/"
	install -m 0644 lib/*.arda "$(DESTDIR)$(PREFIX)/libexec/arda/lib/"
	install -m 0644 LICENSE THIRD_PARTY_NOTICES.md "$(DESTDIR)$(PREFIX)/share/doc/arda/"

test-install: $(BIN) $(BUILD)/libarda.a $(BUILD)/libarda.so
	@staging=$$(mktemp -d); trap 'rm -rf "$$staging"' EXIT; \
	  $(MAKE) install DESTDIR="$$staging" PREFIX=/arda-prefix && \
	  CC="$(CC)" LDLIBS="$(LDLIBS)" $(PYTHON) tests/install_release.py "$$staging/arda-prefix"

test: arda
	ARDA_BIN="$(abspath $(BIN))" $(PYTHON) -m unittest discover -s tests -v

fuzz: $(BIN)
	$(PYTHON) tests/fuzz_mandos.py --binary "$(abspath $(BIN))" --seed "$(FUZZ_SEED)" --cases "$(FUZZ_CASES)"

# Optional dependencies: numpy and scipy, installed in the development environment.
test-reference: arda
	ARDA_BIN="$(abspath $(BIN))" $(PYTHON) -m unittest discover -s tests -p 'reference_*.py' -v

$(BUILD)/test-host-static: tests/host_embed.c include/arda.h $(BUILD)/libarda.a
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude $< $(BUILD)/libarda.a $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD)/test-host-shared: tests/host_embed.c include/arda.h $(BUILD)/libarda.so
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude $< -L$(BUILD) -larda -Wl,-rpath,'$$ORIGIN' $(LDFLAGS) $(LDLIBS) -o $@
test-host: $(BUILD)/test-host-static $(BUILD)/test-host-shared
	$(BUILD)/test-host-static
	$(BUILD)/test-host-shared
# Optional controlled allocation tests use Linux/glibc and the GNU linker.
$(BUILD)/test-host-allocation-static: tests/host_allocation.c include/arda.h $(BUILD)/libarda.a
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude $< $(BUILD)/libarda.a $(LDFLAGS) $(LDLIBS) -Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc -o $@
$(BUILD)/test-host-allocation-shared: tests/host_allocation.c include/arda.h $(BUILD)/libarda.so
	$(CC) $(CPPFLAGS) $(CFLAGS) -DARDA_SHARED_FAULT_TEST -Iinclude $< -L$(BUILD) -larda -Wl,-rpath,'$$ORIGIN' $(LDFLAGS) $(LDLIBS) -o $@
test-host-allocation: $(BUILD)/test-host-allocation-static $(BUILD)/test-host-allocation-shared
	$(BUILD)/test-host-allocation-static
	$(BUILD)/test-host-allocation-shared
test-python: $(BUILD)/libarda.so
	ARDA_LIBRARY="$(abspath $(BUILD)/libarda.so)" PYTHONPATH="$(abspath python)" $(PYTHON) -m unittest discover -s tests -p 'interop_*.py' -v
ifeq ($(MPI),1)
test-mpi: $(BIN)
	ARDA_BIN="$(abspath $(BIN))" MPIEXEC="$(MPIEXEC)" MPIEXEC_FLAGS="$(MPIEXEC_FLAGS)" $(PYTHON) -m unittest discover -s tests -p 'mpi_*.py' -v
else
test-mpi:
	@echo "test-mpi requires MPI=1" >&2
	@exit 1
endif
sanitize:
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 $(MAKE) SANITIZE=1 test
format:
	clang-format -i $(FORMAT_FILES)
format-check:
	clang-format --dry-run --Werror $(FORMAT_FILES)
clean:
	rm -rf build arda libarda.a libarda.so
