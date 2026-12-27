# YoPi: build, test and install.
# SPDX-License-Identifier: MIT
#
#   make -j               the shared and the static library
#   make test             all tests on the processor
#   make test DEVICE=rocm:0
#   make bench            measurements
#   make format lint      the style of the code
#   make doc              the documentation, in _build/doc
#   make install PREFIX=/usr/local
#   make uninstall clean help
#
#   MODE=release          optimized and without symbols, the default
#   MODE=quick            without optimization, to build faster
#   MODE=debug            with checks of memory and undefined behavior
#   NATIVE=1              only for processors like this one
#   TOOL=gcc|clang        the compiler; the default is the one that built MLIR
#   LLVM=/usr             the folder of LLVM and MLIR 23
#   OUT=_build            the folder for all results
#   CCACHE=ccache         keeps objects between builds

MODE    ?= release
PREFIX  ?= /usr/local
DEVICE  ?= cpu
VERSION := 0.1.0
SOMAJOR := 0
WANT    := 23

HOST := $(shell uname -s)
SYS  := $(if $(filter Darwin,$(HOST)),mac,$(if \
          $(findstring NT,$(HOST)),win,linux))

# LLVM and MLIR.  Another version may come first in PATH, so programs are named
# with their folder.
ifeq ($(SYS),mac)
LLVM ?= $(firstword $(wildcard /opt/homebrew/opt/llvm@$(WANT) \
          /opt/homebrew/opt/llvm /usr/local/opt/llvm@$(WANT) /usr/local/opt/llvm))
else ifeq ($(SYS),win)
LLVM ?= $(MINGW_PREFIX)
else
LLVM ?= $(firstword $(wildcard /usr/lib/llvm-$(WANT)) /usr)
endif
find    = $(or $(wildcard $(LLVM)/bin/$(1)),$(1))
CONFIG := $(LLVM)/bin/llvm-config
TBLGEN := $(LLVM)/bin/mlir-tblgen
FORMAT ?= $(call find,clang-format)
TIDY   ?= $(call find,clang-tidy)

# Targets that need no compiler.
ifneq ($(filter-out help clean format doc uninstall,$(or $(MAKECMDGOALS),all)),)
ifneq ($(firstword $(subst ., ,$(shell $(CONFIG) --version))),$(WANT))
$(error YoPi needs LLVM $(WANT) with MLIR; set LLVM to its folder)
endif
INCDIR  := $(subst \,/,$(shell $(CONFIG) --includedir))
LLVMLIB := $(subst \,/,$(shell $(CONFIG) --libdir))

# MLIR finds traits by names that the compiler writes, and those of GCC and of
# Clang differ.  So only the compiler that built MLIR makes a library that works.
MLIR  := $(firstword $(wildcard $(LLVMLIB)/libMLIR.so $(LLVMLIB)/libMLIR.dylib \
           $(LLVM)/bin/libMLIR.dll))
MAKER := $(if $(MLIR),$(shell grep -q 'SymbolTable<Empty>' $(MLIR) && \
           echo clang || echo gcc))
endif

TOOL ?= $(or $(MAKER),gcc)
ifneq ($(filter-out $(TOOL),$(MAKER)),)
MIXED := $(MLIR) was built by $(MAKER), so what TOOL=$(TOOL) builds cannot run
$(if $(filter test bench install,$(MAKECMDGOALS)),$(error $(MIXED)),$(warning $(MIXED)))
endif

ifeq ($(TOOL),clang)
CC  := $(CCACHE) $(call find,clang)
CXX := $(CCACHE) $(call find,clang++)
else ifeq ($(TOOL),gcc)
CC  := $(CCACHE) gcc
CXX := $(CCACHE) g++
else
$(error TOOL is gcc or clang)
endif

# Folders.  Each compiler and mode has objects of its own, and lib and bin have
# those of the last call.
OUT := _build
DEP := $(OUT)/dep/$(TOOL)-$(MODE)
OBJ := $(OUT)/obj/$(TOOL)-$(MODE)
GEN := $(OUT)/gen
LIB := $(OUT)/lib
BIN := $(OUT)/bin

# Flags of the compiler and the linker for each mode.
, := ,
LLD := $(and $(filter-out mac,$(SYS)),$(wildcard $(LLVM)/bin/ld.lld),\
         -B$(LLVM)/bin -fuse-ld=lld)
ifeq ($(MODE),release)
OPT := -O3 -DNDEBUG -ffunction-sections -fdata-sections \
       $(if $(NATIVE),-march=native)
ifeq ($(SYS),mac)
LDOPT := -Wl,-dead_strip,-x
else
LDOPT := -s -Wl,--gc-sections,--as-needed,-O2,--build-id=none \
         $(if $(LLD),-Wl$(,)--icf=all)
endif
ifeq ($(SYS),linux)
OPT   += -fno-unwind-tables -fno-asynchronous-unwind-tables
LDOPT += -Wl,-z,pack-relative-relocs,-Bsymbolic,--hash-style=gnu
endif
else ifeq ($(MODE),debug)
OPT   := -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer
LDOPT := -fsanitize=address,undefined
else ifeq ($(MODE),quick)
OPT   := -O0
else
$(error MODE is release, debug or quick)
endif

# The usual folders of the system must not come before those of C++.
SYSTEM   := $(if $(filter win,$(SYS))$(filter /usr/include,$(INCDIR)),,\
              -isystem $(INCDIR))
override CPPFLAGS += -Iinclude -Isrc -I$(GEN) $(SYSTEM) -D_GNU_SOURCE
COMMON   := $(OPT) -Wall -Wextra -pthread -fvisibility=hidden \
            $(if $(filter win,$(SYS)),,-fPIC)
override CFLAGS += -std=c17 $(COMMON) -Wshadow -Wstrict-prototypes
override CXXFLAGS += -std=c++17 $(COMMON) -Wno-unused-parameter \
            $(if $(filter gcc,$(TOOL)),-Wno-maybe-uninitialized) -fno-exceptions \
            -fvisibility-inlines-hidden

override LDFLAGS += $(LLD) $(LDOPT) -L$(LLVMLIB) \
           $(if $(filter mac win,$(SYS))$(filter /usr/%,$(LLVMLIB)),,\
             -Wl$(,)-rpath$(,)$(LLVMLIB))
override LDLIBS += -lMLIR -lLLVM-$(WANT) -pthread \
           $(if $(filter linux,$(SYS)),-lm -ldl)

USERFLAGS = -std=c++17 $(COMMON)
CXXLIB   := $(if $(filter linux,$(SYS)),-lstdc++,-lc++)

# Names of the libraries.
LINK := $(CXX) $(CXXFLAGS) -shared $(LDFLAGS)
ifeq ($(SYS),mac)
REAL   := libyopi.$(VERSION).dylib
MAJOR  := libyopi.$(SOMAJOR).dylib
SO     := $(LIB)/libyopi.dylib
LDSO   := -Wl,-install_name,@rpath/$(MAJOR),-exported_symbol,_Yopi*,-exported_symbol,__ZN*4yopi*
RPATH  := -Wl,-rpath,@executable_path/../lib
else ifeq ($(SYS),win)
SO     := $(BIN)/libyopi.dll
LDSO   := -Wl,--out-implib,$(LIB)/libyopi.dll.a
EXE    := .exe
else
REAL   := libyopi.so.$(VERSION)
MAJOR  := libyopi.so.$(SOMAJOR)
SO     := $(LIB)/libyopi.so
LDSO   := -Wl,-soname,$(MAJOR),-z,nodelete,--version-script=$(LIB)/exports
RPATH  := -Wl,-rpath,'$$ORIGIN/../lib'
endif

# Files.
SRC    := $(wildcard src/*/*.cpp src/*/*/*.cpp)
OBJS   := $(SRC:src/%.cpp=$(OBJ)/%.o)
TESTS  := $(patsubst test/%.cpp,$(BIN)/test-%$(EXE),$(wildcard test/*.cpp)) \
          $(BIN)/test-CInterface$(EXE)
BENCH  := $(patsubst bench/%.cpp,$(BIN)/bench-%$(EXE),$(wildcard bench/*.cpp))
HDR    := $(wildcard include/*/*.h src/*/*.h src/*/*/*.h)
STYLED := $(HDR) $(SRC) $(wildcard test/*.h test/*.c test/*.cpp bench/*.h bench/*.cpp \
            bench/ref/*.cpp)

# What mlir-tblgen writes.
IR   := $(GEN)/yopi/IR/Yopi
GENS := $(addprefix $(IR),Ops.h.inc Ops.cpp.inc Dialect.h.inc Dialect.cpp.inc \
          Enums.h.inc Enums.cpp.inc Interfaces.h.inc Interfaces.cpp.inc)

.PHONY: all test bench format lint install uninstall doc clean help FORCE
.DELETE_ON_ERROR:

all: $(SO) $(LIB)/libyopi.a $(LIB)/yopi.pc

$(IR)Ops.h.inc: FLAG := -gen-op-decls -dialect=yopi
$(IR)Ops.cpp.inc: FLAG := -gen-op-defs -dialect=yopi
$(IR)Dialect.h.inc: FLAG := -gen-dialect-decls -dialect=yopi
$(IR)Dialect.cpp.inc: FLAG := -gen-dialect-defs -dialect=yopi
$(IR)Enums.h.inc: FLAG := -gen-enum-decls
$(IR)Enums.cpp.inc: FLAG := -gen-enum-defs
$(IR)Interfaces.h.inc: FLAG := -gen-op-interface-decls
$(IR)Interfaces.cpp.inc: FLAG := -gen-op-interface-defs

$(GENS): src/yopi/IR/YopiOps.td
	@mkdir -p $(@D)
	$(TBLGEN) $(FLAG) -I $(INCDIR) $< -o $@

# Kernels in the cache are only valid for the compiler that made them.
$(GEN)/yopi/Stamp.h: $(SRC) $(HDR) src/yopi/IR/YopiOps.td
	@mkdir -p $(@D)
	@sum=$$(cat $^ | { sha256sum 2>/dev/null || shasum -a 256; } | cut -c1-16); \
	  echo "#define YOPI_STAMP \"$(VERSION)-$$sum\"" > $@

# These files hold the last commands, and change only with them.  So objects and
# libraries are built again when a flag, the compiler or the mode is another.
$(OBJ)/flags: TEXT = $(CC) $(CXX) $(CPPFLAGS) $(CFLAGS) $(CXXFLAGS)
$(LIB)/flags: TEXT = $(LINK) $(LDLIBS)
$(OBJ)/flags $(LIB)/flags: FORCE
	@mkdir -p $(@D) $(DEP) $(BIN)
	@echo "$(TEXT)" | cmp -s - $@ || echo "$(TEXT)" > $@

# Most of the time goes into the headers of MLIR, so without optimization the
# files that include the dialect share them compiled.
ifeq ($(MODE),quick)
SUFFIX := $(if $(filter clang,$(TOOL)),pch,gch)
PCH    := $(OBJ)/pch.h.$(SUFFIX)
USERS  := $(shell grep -l 'YopiDialect\.h"' $(SRC))
$(USERS:src/%.cpp=$(OBJ)/%.o): $(PCH)
$(USERS:src/%.cpp=$(OBJ)/%.o): PRE := -include $(OBJ)/pch.h
endif

$(OBJ)/pch.h: $(OBJ)/flags
	@printf '#include "%s"\n' yopi/Pipeline.h yopi/IR/YopiDialect.h \
	  mlir/Dialect/Linalg/IR/Linalg.h \
	  mlir/Dialect/Linalg/Transforms/Transforms.h \
	  mlir/Dialect/Math/IR/Math.h mlir/Dialect/MemRef/IR/MemRef.h \
	  mlir/Dialect/SCF/IR/SCF.h mlir/Dialect/Tensor/IR/Tensor.h \
	  mlir/Transforms/GreedyPatternRewriteDriver.h > $@

$(OBJ)/pch.h.%: $(OBJ)/pch.h | $(GENS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -MF $(DEP)/pch.d -MT $@ \
	  -x c++-header $< -o $@

$(OBJ)/%.o: src/%.cpp $(OBJ)/flags | $(GENS) $(GEN)/yopi/Stamp.h
	@mkdir -p $(@D) $(DEP)/$(*D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(PRE) -MMD -MP -MF $(DEP)/$*.d -c $< -o $@

# The templates of the C++ library are visible without this.
$(LIB)/exports: Makefile $(LIB)/flags
	@echo '{ global: Yopi*; _ZN4yopi*; _ZNK4yopi*; local: *; };' > $@

$(SO): $(OBJS) $(LIB)/flags $(LIB)/exports
	$(LINK) $(LDSO) $(OBJS) $(LDLIBS) -o $(if $(REAL),$(LIB)/$(REAL),$@)
	$(if $(REAL),ln -sf $(REAL) $(LIB)/$(MAJOR) && ln -sf $(MAJOR) $@)

$(LIB)/libyopi.a: $(OBJS) $(LIB)/flags
	rm -f $@
	$(AR) rcs $@ $(OBJS)

$(LIB)/yopi.pc: etc/yopi.pc.in $(LIB)/flags
	sed -e 's|@VERSION@|$(VERSION)|' \
	    -e 's|@PRIVATE@|-L$(LLVMLIB) $(LDLIBS) $(CXXLIB)|' $< > $@

# Tests and measurements only use the public interface.
USE = -Iinclude -MMD -MP -MF $(DEP)/$(@F).d $< -o $@ -L$(LIB) -lyopi \
      $(if $(filter win,$(SYS)),,-lm) $(RPATH)

$(BIN)/test-%$(EXE): test/%.cpp $(SO)
	$(CXX) $(USERFLAGS) $(USE)

$(BIN)/test-%$(EXE): test/%.c $(SO)
	$(CC) $(CFLAGS) $(USE)

$(BIN)/bench-%$(EXE): bench/%.cpp $(SO)
	$(CXX) $(USERFLAGS) $(USE)

test: $(TESTS)
	@YOPI_HOME=$(abspath $(OUT))/cache sh test/run.sh $(DEVICE) $(TESTS)

# One at a time, so that they do not disturb each other.
bench: $(BENCH)
	@for b in $(BENCH); do $$b $(DEVICE) || exit 1; done

format:
	$(FORMAT) -i $(STYLED)

lint: $(GENS) $(GEN)/yopi/Stamp.h
	$(TIDY) --quiet $(SRC) -- $(CPPFLAGS) -std=c++17 -fno-exceptions

doc:
	mkdocs build --strict -d $(abspath $(OUT))/doc

TO := $(DESTDIR)$(PREFIX)

install: all
	install -d $(TO)/include/yopi $(TO)/include/yopi-c $(TO)/lib/pkgconfig
	install -m 644 include/yopi/*.h $(TO)/include/yopi
	install -m 644 include/yopi-c/*.h $(TO)/include/yopi-c
	install -m 644 $(LIB)/libyopi.a $(TO)/lib
	install -m 644 $(LIB)/yopi.pc $(TO)/lib/pkgconfig
ifeq ($(SYS),win)
	install -d $(TO)/bin
	install -m 755 $(SO) $(TO)/bin
	install -m 644 $(LIB)/libyopi.dll.a $(TO)/lib
else
	install -m 755 $(LIB)/$(REAL) $(TO)/lib
	ln -sf $(REAL) $(TO)/lib/$(MAJOR)
	ln -sf $(MAJOR) $(TO)/lib/$(notdir $(SO))
endif

uninstall:
	rm -rf $(TO)/include/yopi $(TO)/include/yopi-c
	rm -f $(TO)/lib/libyopi.* $(TO)/bin/libyopi.dll $(TO)/lib/pkgconfig/yopi.pc

clean:
	rm -rf $(OUT)

help:
	@sed -n '4,22s/^# \{0,1\}//p' $(firstword $(MAKEFILE_LIST))

-include $(wildcard $(DEP)/*.d $(DEP)/*/*.d $(DEP)/*/*/*.d)
