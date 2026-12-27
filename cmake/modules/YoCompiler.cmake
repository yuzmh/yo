#===- YoCompiler.cmake - Flags of the compiler and the linker --------------===#
#
# Part of the Yo project, under the MIT License.
# SPDX-License-Identifier: MIT
#
#===------------------------------------------------------------------------===#

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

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

#===------------------------------------------------------------------------===#
# Modes
#===------------------------------------------------------------------------===#

# Release: optimized and without symbols. Debug: with checks of memory and
# undefined behavior. Quick: without optimization, to build faster.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Release, Debug or Quick" FORCE)
endif()

set(YO_RELEASE -O3 -ffunction-sections -fdata-sections)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  list(APPEND YO_RELEASE -fno-unwind-tables -fno-asynchronous-unwind-tables)
endif()
if(YO_NATIVE)
  list(APPEND YO_RELEASE -march=native)
endif()
set(YO_DEBUG -O1 -fsanitize=address,undefined -fno-omit-frame-pointer)

string(REPLACE "-O3" "" CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE}")
string(REPLACE "-O3" "" CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE}")
set(CMAKE_CXX_FLAGS_QUICK "-O0")
set(CMAKE_C_FLAGS_QUICK "-O0")

add_compile_options(-Wall -Wextra
  "$<$<CONFIG:Release>:${YO_RELEASE}>" "$<$<CONFIG:Debug>:${YO_DEBUG}>")
add_link_options("$<$<CONFIG:Debug>:-fsanitize=address,undefined>")

# What only the library has.
set(YO_LIBRARY_FLAGS -fno-exceptions -Wno-unused-parameter)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  list(APPEND YO_LIBRARY_FLAGS -Wno-maybe-uninitialized)
endif()

#===------------------------------------------------------------------------===#
# Linker
#===------------------------------------------------------------------------===#

find_program(YO_LLD NAMES ld.lld HINTS "${LLVM_TOOLS_BINARY_DIR}")

# Make the shared library TARGET export only the interface, and small.
function(yo_link_library TARGET)
  if(APPLE)
    target_link_options(${TARGET} PRIVATE
      -Wl,-exported_symbol,_Yo*,-exported_symbol,__ZN*2yo*
      "$<$<CONFIG:Release>:-Wl,-dead_strip,-x>")
    return()
  endif()

  if(YO_LLD)
    target_link_options(${TARGET} PRIVATE -fuse-ld=lld)
  endif()
  target_link_options(${TARGET} PRIVATE "$<$<CONFIG:Release>:-s>"
    "$<$<CONFIG:Release>:-Wl,--gc-sections,--as-needed,-O2,--build-id=none>"
    $<$<AND:$<CONFIG:Release>,$<BOOL:${YO_LLD}>>:-Wl,--icf=all>)
  if(WIN32)
    return()
  endif()

  # The templates of the C++ library are visible without this.
  set(EXPORTS "${PROJECT_SOURCE_DIR}/cmake/yo.exports")
  target_link_options(${TARGET} PRIVATE
    "-Wl,--version-script=${EXPORTS}" -Wl,-z,nodelete)
  set_target_properties(${TARGET} PROPERTIES LINK_DEPENDS "${EXPORTS}")
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(${TARGET} PRIVATE
      "$<$<CONFIG:Release>:-Wl,-z,pack-relative-relocs,-Bsymbolic,--hash-style=gnu>")
  endif()
endfunction()
