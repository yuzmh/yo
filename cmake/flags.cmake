# flags.cmake - Flags of the compiler and the linker.
#
# Part of the Yo project, under the MIT License.
# SPDX-License-Identifier: MIT

set(CMAKE_C_STANDARD 17)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "Yo only runs on Linux")
endif()
if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  message(FATAL_ERROR "Yo needs GCC or Clang")
endif()

# MLIR finds traits by names that the compiler writes, and those of GCC and of
# Clang differ. So only the compiler that built MLIR makes a library that works.
if(NOT DEFINED YO_MLIR_COMPILER)
  file(STRINGS "${YO_LIBMLIR}" YO_MLIR_NAMES
       REGEX "SymbolTable<Empty>" LIMIT_COUNT 1)
  if(YO_MLIR_NAMES)
    set(YO_MLIR_COMPILER Clang)
  else()
    set(YO_MLIR_COMPILER GNU)
  endif()
  set(YO_MLIR_COMPILER ${YO_MLIR_COMPILER} CACHE INTERNAL "")
endif()
if(NOT CMAKE_CXX_COMPILER_ID MATCHES "${YO_MLIR_COMPILER}")
  message(FATAL_ERROR "MLIR was built by ${YO_MLIR_COMPILER}, so what "
    "${CMAKE_CXX_COMPILER} builds cannot run; set CMAKE_CXX_COMPILER")
endif()

# Modes.

# Release: optimized and without symbols. Debug: with checks of memory and
# undefined behavior.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Release or Debug" FORCE)
endif()

set(YO_RELEASE -O3 -ffunction-sections -fdata-sections
    -fno-unwind-tables -fno-asynchronous-unwind-tables)
set(YO_DEBUG -O1 -fsanitize=address,undefined -fno-omit-frame-pointer)

string(REPLACE "-O3" "" CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE}")
string(REPLACE "-O3" "" CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE}")

add_compile_options(-Wall -Wextra
  "$<$<CONFIG:Release>:${YO_RELEASE}>" "$<$<CONFIG:Debug>:${YO_DEBUG}>")
add_link_options("$<$<CONFIG:Debug>:-fsanitize=address,undefined>")

# Linker.

find_program(YO_LLD NAMES ld.lld HINTS "${LLVM_TOOLS_BINARY_DIR}")
option(YO_LTO "Optimize the libraries as a whole" ON)

# LLD cannot read what GCC writes for this, so its own linker does it.
if(YO_LTO AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  set(YO_LLD "")
  set(YO_LTO_FLAGS "$<$<CONFIG:Release>:-flto=auto>")
elseif(YO_LTO AND YO_LLD)
  set(YO_LTO_FLAGS "$<$<CONFIG:Release>:-flto=full>")
endif()

# What only the library has.
set(YO_LIBRARY_FLAGS
    -Wno-unused-parameter "$<$<COMPILE_LANGUAGE:CXX>:-fno-exceptions>"
    ${YO_LTO_FLAGS})

# Make the shared library TARGET export only the interface, and small.
function(yo_link_library TARGET)
  target_link_options(${TARGET} PRIVATE ${YO_LTO_FLAGS})
  if(YO_LLD)
    target_link_options(${TARGET} PRIVATE -fuse-ld=lld)
  endif()
  target_link_options(${TARGET} PRIVATE "$<$<CONFIG:Release>:-s>"
    "$<$<CONFIG:Release>:-Wl,--gc-sections,--as-needed,-O2,--build-id=none>"
    $<$<AND:$<CONFIG:Release>,$<BOOL:${YO_LLD}>>:-Wl,--icf=all>)

  # The templates of the C++ library are visible without this.
  set(EXPORTS "${PROJECT_SOURCE_DIR}/cmake/yo.exports")
  target_link_options(${TARGET} PRIVATE
    "-Wl,--version-script=${EXPORTS}" -Wl,-z,nodelete)
  set_target_properties(${TARGET} PROPERTIES LINK_DEPENDS "${EXPORTS}")
  target_link_options(${TARGET} PRIVATE
    "$<$<CONFIG:Release>:-Wl,-z,pack-relative-relocs,-Bsymbolic,--hash-style=gnu>")
endfunction()
