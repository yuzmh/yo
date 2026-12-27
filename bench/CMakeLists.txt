# The programs use fork and dlopen.
if(NOT UNIX)
  return()
endif()

cmake_host_system_information(RESULT YO_CORES QUERY NUMBER_OF_PHYSICAL_CORES)
find_program(YO_GXX NAMES g++)
find_program(YO_CLANGXX NAMES clang++ clang++-${YO_LLVM_VERSION}
             HINTS "${LLVM_TOOLS_BINARY_DIR}")

# Clang needs an OpenMP library of its own. Without one, its loops only use one
# thread, and so are left out for more.
set(CLANG_OPENMP -fopenmp-simd)
set(CLANG_HAS_THREADS false)
file(GLOB INTEL_FOLDERS /opt/intel/oneapi/compiler/*/lib)
foreach(FOLDER IN ITEMS "" LISTS INTEL_FOLDERS)
  set(FLAGS -fopenmp)
  if(FOLDER)
    set(FLAGS -fopenmp=libiomp5 "-L${FOLDER}" "-Wl,-rpath,${FOLDER}")
  endif()
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/openmp.cpp"
       "int main() {\n#pragma omp parallel\n  ;\n}\n")
  if(YO_CLANGXX AND NOT CLANG_HAS_THREADS)
    execute_process(COMMAND "${YO_CLANGXX}" ${FLAGS} openmp.cpp -o openmp
                    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
                    RESULT_VARIABLE BAD OUTPUT_QUIET ERROR_QUIET)
    if(NOT BAD)
      set(CLANG_OPENMP ${FLAGS})
      set(CLANG_HAS_THREADS true)
    endif()
  endif()
endforeach()
set(CLANG_MATH)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(CLANG_MATH -fveclib=libmvec -lmvec)
endif()

# Both compilers translate the same loops, whatever builds Yo.
set(LOOPS "${CMAKE_CURRENT_SOURCE_DIR}/Loops.cpp")
set(LIBRARIES)
function(yo_add_loops NAME COMPILER)
  if(NOT COMPILER)
    return()
  endif()
  set(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/loops-${NAME}.so")
  add_custom_command(OUTPUT "${OUTPUT}"
    COMMAND "${COMPILER}" -std=c++17 -O3 -march=native -ffast-math -shared
      -fPIC "${LOOPS}" -o "${OUTPUT}" ${ARGN} -lm -ldl
    DEPENDS "${LOOPS}" Memory.h VERBATIM)
  set(LIBRARIES ${LIBRARIES} "${OUTPUT}" PARENT_SCOPE)
endfunction()
yo_add_loops(gcc "${YO_GXX}" -fopenmp)
yo_add_loops(clang "${YO_CLANGXX}" ${CLANG_OPENMP} ${CLANG_MATH})
add_custom_target(YoLoops DEPENDS ${LIBRARIES})

add_custom_target(bench)
set(LAST "")
foreach(NAME Matrix Vector Bits Grid Network Launch)
  add_executable(bench-${NAME} ${NAME}.cpp)
  add_dependencies(bench-${NAME} YoLoops)
  target_link_libraries(bench-${NAME} PRIVATE Yo::Yo ${CMAKE_DL_LIBS})
  target_compile_definitions(bench-${NAME} PRIVATE
    "YO_BENCH_GCC=\"${CMAKE_CURRENT_BINARY_DIR}/loops-gcc.so\""
    "YO_BENCH_CLANG=\"${CMAKE_CURRENT_BINARY_DIR}/loops-clang.so\""
    YO_BENCH_CLANG_HAS_THREADS=${CLANG_HAS_THREADS}
    YO_BENCH_CORES=${YO_CORES})

  # One after the other, as they need the whole machine.
  foreach(DEVICE ${YO_DEVICES})
    add_custom_command(TARGET bench POST_BUILD
      COMMAND bench-${NAME} "${DEVICE}" USES_TERMINAL VERBATIM)
  endforeach()
  add_dependencies(bench bench-${NAME})
endforeach()
