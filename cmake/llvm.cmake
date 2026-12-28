# llvm.cmake - The libraries of LLVM and MLIR.
#
# Part of the Yo project, under the MIT License.
# SPDX-License-Identifier: MIT

# Set RESULT to the static libraries NAME*, of which only the parts that Yo uses
# are linked. Without the one called NEEDED, set it to the library SHARED.
function(yo_find_archives RESULT NAME NEEDED SHARED)
  set(${RESULT} "${SHARED}" PARENT_SCOPE)
  if(NOT YO_STATIC_LLVM)
    return()
  endif()

  get_filename_component(DIR "${SHARED}" DIRECTORY)
  file(GLOB ARCHIVES "${DIR}/lib${NAME}*.a")
  list(FILTER ARCHIVES EXCLUDE REGEX "Test|CAPI|MlirOpt")
  if("${DIR}/lib${NEEDED}.a" IN_LIST ARCHIVES)
    # They need each other in any order.
    set(${RESULT} -Wl,--start-group ${ARCHIVES} -Wl,--end-group PARENT_SCOPE)
  else()
    message(STATUS "There is no ${NEEDED} in ${DIR}, so ${SHARED} stays whole")
  endif()
endfunction()

yo_find_archives(YO_MLIR_PARTS MLIR MLIRIR "${YO_LIBMLIR}")
yo_find_archives(YO_LLVM_PARTS LLVM LLVMCore "${YO_LIBLLVM}")
set(YO_LLVM_LIBRARIES ${YO_MLIR_PARTS} ${YO_LLVM_PARTS})

# What LLVM itself uses. The linker leaves out what is not needed.
if(NOT YO_LLVM_PARTS STREQUAL YO_LIBLLVM)
  foreach(NAME z zstd)
    find_library(YO_LIB_${NAME} ${NAME} REQUIRED)
    list(APPEND YO_LLVM_LIBRARIES ${YO_LIB_${NAME}})
  endforeach()
endif()
