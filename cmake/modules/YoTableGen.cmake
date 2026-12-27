#===- YoTableGen.cmake - Generated files ----------------------------------===//
#
# Part of the Yo project, under the MIT License.
# SPDX-License-Identifier: MIT
#
#===-----------------------------------------------------------------------===//

set(YO_GENERATED_DIR "${PROJECT_BINARY_DIR}/generated")
set(YO_GENERATED)
find_program(YO_TABLEGEN NAMES mlir-tblgen
             HINTS "${LLVM_TOOLS_BINARY_DIR}" NO_DEFAULT_PATH REQUIRED)

# Run mlir-tblgen with FLAGS on the dialect, for the file yo/IR/Yo<NAME>.inc.
function(yo_tablegen NAME)
  set(SOURCE "${PROJECT_SOURCE_DIR}/src/yo/IR/YoOps.td")
  set(OUTPUT "${YO_GENERATED_DIR}/yo/IR/Yo${NAME}.inc")
  add_custom_command(OUTPUT "${OUTPUT}"
    COMMAND "${YO_TABLEGEN}" ${ARGN} "-I${YO_MLIR_INCLUDE_DIR}" "${SOURCE}" -o "${OUTPUT}"
    DEPENDS "${SOURCE}" COMMENT "Generating Yo${NAME}.inc" VERBATIM)
  set(YO_GENERATED ${YO_GENERATED} "${OUTPUT}" PARENT_SCOPE)
endfunction()

file(MAKE_DIRECTORY "${YO_GENERATED_DIR}/yo/IR")
yo_tablegen(Ops.h -gen-op-decls -dialect=yo)
yo_tablegen(Ops.cpp -gen-op-defs -dialect=yo)
yo_tablegen(Dialect.h -gen-dialect-decls -dialect=yo)
yo_tablegen(Dialect.cpp -gen-dialect-defs -dialect=yo)
yo_tablegen(Enums.h -gen-enum-decls)
yo_tablegen(Enums.cpp -gen-enum-defs)
yo_tablegen(Interfaces.h -gen-op-interface-decls)
yo_tablegen(Interfaces.cpp -gen-op-interface-defs)

# Kernels in the cache are only valid for the compiler that made them.
file(GLOB_RECURSE YO_STAMPED CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/src/*" "${PROJECT_SOURCE_DIR}/include/*")
add_custom_command(OUTPUT "${YO_GENERATED_DIR}/yo/Stamp.h"
  COMMAND "${CMAKE_COMMAND}" "-DROOT=${PROJECT_SOURCE_DIR}"
    "-DVERSION=${PROJECT_VERSION}" "-DOUTPUT=${YO_GENERATED_DIR}/yo/Stamp.h"
    -P "${PROJECT_SOURCE_DIR}/cmake/Stamp.cmake"
  DEPENDS ${YO_STAMPED} "${PROJECT_SOURCE_DIR}/cmake/Stamp.cmake"
  COMMENT "Generating Stamp.h" VERBATIM)
list(APPEND YO_GENERATED "${YO_GENERATED_DIR}/yo/Stamp.h")
