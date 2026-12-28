#===- YoTools.cmake - Style, mistakes and documentation --------------------===#
#
# Part of the Yo project, under the MIT License.
# SPDX-License-Identifier: MIT
#
#===------------------------------------------------------------------------===#

find_program(YO_CLANG_FORMAT NAMES clang-format
             HINTS "${LLVM_TOOLS_BINARY_DIR}")
find_program(YO_CLANG_TIDY NAMES clang-tidy HINTS "${LLVM_TOOLS_BINARY_DIR}")
find_program(YO_MKDOCS NAMES mkdocs)

file(GLOB_RECURSE YO_STYLED CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/test/*.h" "${PROJECT_SOURCE_DIR}/test/*.c"
  "${PROJECT_SOURCE_DIR}/test/*.cpp" "${PROJECT_SOURCE_DIR}/bench/*.h"
  "${PROJECT_SOURCE_DIR}/bench/*.cpp")
file(GLOB YOTHON_STYLED CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/src/yothon/*.cpp")
list(APPEND YO_STYLED ${YOTHON_STYLED} ${YO_SOURCES} ${YO_HEADERS})

if(YO_CLANG_FORMAT)
  add_custom_target(format COMMAND "${YO_CLANG_FORMAT}" -i ${YO_STYLED}
                    VERBATIM)
  add_custom_target(check-format
    COMMAND "${YO_CLANG_FORMAT}" --dry-run -Werror ${YO_STYLED} VERBATIM)
endif()
if(YO_CLANG_TIDY)
  add_custom_target(lint
    COMMAND "${YO_CLANG_TIDY}" --quiet -p "${PROJECT_BINARY_DIR}" ${YO_SOURCES}
    DEPENDS ${YO_GENERATED} VERBATIM)
endif()
if(YO_MKDOCS)
  add_custom_target(doc
    COMMAND "${YO_MKDOCS}" build --strict -d "${PROJECT_BINARY_DIR}/doc"
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}" VERBATIM)
endif()
