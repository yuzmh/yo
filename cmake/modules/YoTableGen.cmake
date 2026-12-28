#===- YoTableGen.cmake - Generated files -----------------------------------===#
#
# Part of the Yo project, under the MIT License.
# SPDX-License-Identifier: MIT
#
#===------------------------------------------------------------------------===#

set(YO_GENERATED_DIR "${PROJECT_BINARY_DIR}/generated")
set(YO_GENERATED)
find_program(YO_TABLEGEN NAMES mlir-tblgen
             HINTS "${LLVM_TOOLS_BINARY_DIR}" NO_DEFAULT_PATH REQUIRED)

# Run mlir-tblgen with FLAGS on the dialect, for the file ir/<NAME>.inc.
function(yo_tablegen NAME)
  set(SOURCE "${PROJECT_SOURCE_DIR}/src/yo/ir/ops.td")
  set(OUTPUT "${YO_GENERATED_DIR}/ir/${NAME}.inc")
  add_custom_command(OUTPUT "${OUTPUT}"
    COMMAND "${YO_TABLEGEN}" ${ARGN} "-I${YO_MLIR_INCLUDE_DIR}" "${SOURCE}" -o "${OUTPUT}"
    DEPENDS "${SOURCE}" COMMENT "Generating ${NAME}.inc" VERBATIM)
  set(YO_GENERATED ${YO_GENERATED} "${OUTPUT}" PARENT_SCOPE)
endfunction()

file(MAKE_DIRECTORY "${YO_GENERATED_DIR}/ir")
yo_tablegen(ops.h -gen-op-decls -dialect=yo)
yo_tablegen(ops.cpp -gen-op-defs -dialect=yo)
yo_tablegen(dialect.h -gen-dialect-decls -dialect=yo)
yo_tablegen(dialect.cpp -gen-dialect-defs -dialect=yo)
yo_tablegen(enums.h -gen-enum-decls)
yo_tablegen(enums.cpp -gen-enum-defs)
yo_tablegen(interfaces.h -gen-op-interface-decls)
yo_tablegen(interfaces.cpp -gen-op-interface-defs)

# Kernels in the cache are only valid for the compiler that made them.
file(GLOB_RECURSE YO_STAMPED CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/src/*" "${PROJECT_SOURCE_DIR}/include/*")
add_custom_command(OUTPUT "${YO_GENERATED_DIR}/stamp.h"
  COMMAND "${CMAKE_COMMAND}" "-DROOT=${PROJECT_SOURCE_DIR}"
    "-DVERSION=${PROJECT_VERSION}" "-DOUTPUT=${YO_GENERATED_DIR}/stamp.h"
    -P "${PROJECT_SOURCE_DIR}/cmake/Stamp.cmake"
  DEPENDS ${YO_STAMPED} "${PROJECT_SOURCE_DIR}/cmake/Stamp.cmake"
  COMMENT "Generating stamp.h" VERBATIM)
list(APPEND YO_GENERATED "${YO_GENERATED_DIR}/stamp.h")
