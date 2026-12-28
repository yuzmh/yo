#===- CMakeLists.txt - Build, test and install Yo --------------------------===#
#
# Part of the Yo project, under the MIT License.
# SPDX-License-Identifier: MIT
#
#   cmake --preset release            also: debug, quick
#   cmake --build build               the shared and the static library
#   ctest --test-dir build -j4        all tests on the processor
#   cmake --build build -t bench      measurements
#   cmake --build build -t format     the style of the code; also: lint, doc
#   cmake --install build
#
#===------------------------------------------------------------------------===#

cmake_minimum_required(VERSION 3.25)
project(Yo VERSION 0.3.0 LANGUAGES C CXX
        DESCRIPTION "Builds, compiles and runs compute kernels")

set(YO_LLVM_VERSION 23)

option(YO_NATIVE "Only build for processors like this one" OFF)
option(YO_INCLUDE_TESTS "Build the tests" ${PROJECT_IS_TOP_LEVEL})
option(YO_INCLUDE_BENCHMARKS "Build the measurements" ${PROJECT_IS_TOP_LEVEL})
option(YO_PYTHON "Build the module yothon for Python" ${PROJECT_IS_TOP_LEVEL})
set(YO_DEVICES "cpu" CACHE STRING
    "The devices of the tests and measurements, such as \"cpu;rocm:0\"")

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake/modules")
include(CMakePackageConfigHelpers)
include(GNUInstallDirs)

#===------------------------------------------------------------------------===#
# LLVM and MLIR
#===------------------------------------------------------------------------===#

# Set LLVM_DIR for another place. These come before the folders of PATH, where
# another version may be first.
find_package(LLVM REQUIRED CONFIG HINTS
  /usr/lib/llvm-${YO_LLVM_VERSION}
  /usr/lib64/llvm${YO_LLVM_VERSION}
  /usr/local/llvm${YO_LLVM_VERSION}
  /opt/homebrew/opt/llvm@${YO_LLVM_VERSION}
  /opt/homebrew/opt/llvm
  /usr/local/opt/llvm@${YO_LLVM_VERSION}
  /usr/local/opt/llvm
  /usr)

if(NOT LLVM_VERSION_MAJOR EQUAL YO_LLVM_VERSION)
  message(FATAL_ERROR "Yo needs LLVM ${YO_LLVM_VERSION}, and ${LLVM_DIR} has "
                      "${LLVM_PACKAGE_VERSION}; set LLVM_DIR")
endif()

# The CMake files of MLIR only accept the patch version of LLVM that they were
# built with, but the interface is the same for all of them.
find_library(YO_LIBLLVM NAMES LLVM LLVM-${YO_LLVM_VERSION}
             PATHS ${LLVM_LIBRARY_DIRS} NO_DEFAULT_PATH REQUIRED)
find_library(YO_LIBMLIR NAMES MLIR
             PATHS ${LLVM_LIBRARY_DIRS} NO_DEFAULT_PATH REQUIRED)
find_path(YO_MLIR_INCLUDE_DIR mlir/IR/MLIRContext.h
          PATHS ${LLVM_INCLUDE_DIRS} NO_DEFAULT_PATH REQUIRED)
message(STATUS "Using LLVM ${LLVM_PACKAGE_VERSION} and ${YO_LIBMLIR}")

include(YoCompiler)

#===------------------------------------------------------------------------===#
# The library
#===------------------------------------------------------------------------===#

include(YoTableGen)

file(GLOB_RECURSE YO_SOURCES CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/src/yo/*.c" "${PROJECT_SOURCE_DIR}/src/yo/*.cc")
file(GLOB_RECURSE YO_HEADERS CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/src/*.h" "${PROJECT_SOURCE_DIR}/include/*.h")

math(EXPR YO_VERSION_NUMBER "${PROJECT_VERSION_MAJOR} * 10000 + \
${PROJECT_VERSION_MINOR} * 100 + ${PROJECT_VERSION_PATCH}")

# Both libraries consist of the same objects.
add_library(YoObjects OBJECT ${YO_SOURCES} ${YO_GENERATED})
target_compile_options(YoObjects PRIVATE ${YO_LIBRARY_FLAGS})
target_compile_definitions(YoObjects PRIVATE _GNU_SOURCE
  "YO_VERSION=${YO_VERSION_NUMBER}")
target_include_directories(YoObjects PRIVATE
  "${PROJECT_SOURCE_DIR}/include" "${PROJECT_SOURCE_DIR}/src/yo"
  "${YO_GENERATED_DIR}")
target_include_directories(YoObjects SYSTEM PRIVATE
  ${LLVM_INCLUDE_DIRS} ${YO_MLIR_INCLUDE_DIR})

# Most of the time goes into the headers of MLIR.
if(CMAKE_BUILD_TYPE STREQUAL "Quick")
  target_precompile_headers(YoObjects PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:${PROJECT_SOURCE_DIR}/src/yo/pass/pass.h>"
    "$<$<COMPILE_LANGUAGE:CXX>:${PROJECT_SOURCE_DIR}/src/yo/ir/ir.h>"
    <mlir/Dialect/Linalg/IR/Linalg.h>
    <mlir/Dialect/Linalg/Transforms/Transforms.h>
    <mlir/Dialect/Math/IR/Math.h>
    <mlir/Dialect/MemRef/IR/MemRef.h>
    <mlir/Dialect/SCF/IR/SCF.h>
    <mlir/Dialect/Tensor/IR/Tensor.h>
    <mlir/Transforms/GreedyPatternRewriteDriver.h>)
endif()

add_library(Yo SHARED $<TARGET_OBJECTS:YoObjects>)
add_library(YoStatic STATIC $<TARGET_OBJECTS:YoObjects>)
foreach(TARGET Yo YoStatic)
  target_include_directories(${TARGET} PUBLIC
    "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
  set_target_properties(${TARGET} PROPERTIES OUTPUT_NAME yo LINKER_LANGUAGE CXX)
endforeach()
target_link_libraries(Yo PRIVATE ${YO_LIBMLIR} ${YO_LIBLLVM} Threads::Threads ${CMAKE_DL_LIBS})
target_link_libraries(YoStatic INTERFACE
  ${YO_LIBMLIR} ${YO_LIBLLVM} Threads::Threads ${CMAKE_DL_LIBS})
set_target_properties(Yo PROPERTIES
  VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})
yo_link_library(Yo)
add_library(Yo::Yo ALIAS Yo)
add_library(Yo::YoStatic ALIAS YoStatic)

if(YO_PYTHON)
  find_package(Python 3.13 COMPONENTS Interpreter Development.Module)
  # Highway has the sort that uses vectors.
  find_package(OpenMP COMPONENTS CXX)
  find_library(YOTHON_HWY hwy_contrib)
  if(Python_FOUND AND OpenMP_CXX_FOUND AND YOTHON_HWY)
    add_subdirectory(src/yothon)
  else()
    message(STATUS "Python 3.13 with its headers, Highway or OpenMP was not "
                   "found, so there is no yothon")
  endif()
endif()

#===------------------------------------------------------------------------===#
# Tests, measurements and tools
#===------------------------------------------------------------------------===#

if(YO_INCLUDE_TESTS)
  enable_testing()
  add_subdirectory(test)
endif()
if(YO_INCLUDE_BENCHMARKS)
  add_subdirectory(bench)
endif()

if(PROJECT_IS_TOP_LEVEL)
  include(YoTools)
endif()

#===------------------------------------------------------------------------===#
# Installation
#===------------------------------------------------------------------------===#

install(FILES include/yo.h DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(TARGETS Yo YoStatic EXPORT YoTargets)
set(YO_CMAKE_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/yo")
install(EXPORT YoTargets NAMESPACE Yo:: DESTINATION "${YO_CMAKE_DIR}")
configure_package_config_file(cmake/YoConfig.cmake.in YoConfig.cmake
  INSTALL_DESTINATION "${YO_CMAKE_DIR}")
write_basic_package_version_file(YoConfigVersion.cmake
  COMPATIBILITY SameMinorVersion)
file(RELATIVE_PATH YO_PC_PREFIX
  "/${CMAKE_INSTALL_LIBDIR}/pkgconfig" "/")
configure_file(cmake/yo.pc.in yo.pc @ONLY)
install(FILES "${PROJECT_BINARY_DIR}/YoConfig.cmake"
              "${PROJECT_BINARY_DIR}/YoConfigVersion.cmake"
        DESTINATION "${YO_CMAKE_DIR}")
install(FILES "${PROJECT_BINARY_DIR}/yo.pc"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig")
