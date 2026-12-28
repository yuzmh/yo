# The module is a folder in build/python, which PYTHONPATH can name.
set(YOTHON_DIR "${PROJECT_BINARY_DIR}/python/yothon")
file(GLOB YOTHON_SOURCES CONFIGURE_DEPENDS *.cpp)
file(GLOB YOTHON_FILES CONFIGURE_DEPENDS yothon/*)

Python_add_library(yothon MODULE WITH_SOABI ${YOTHON_SOURCES})
target_link_libraries(yothon PRIVATE Yo::Yo OpenMP::OpenMP_CXX ${YOTHON_HWY})
target_compile_options(yothon PRIVATE -Wno-missing-field-initializers
                       -Wno-cast-function-type)
set_target_properties(yothon PROPERTIES
  OUTPUT_NAME _core LIBRARY_OUTPUT_DIRECTORY "${YOTHON_DIR}")

foreach(FILE ${YOTHON_FILES})
  get_filename_component(NAME "${FILE}" NAME)
  add_custom_command(OUTPUT "${YOTHON_DIR}/${NAME}"
    COMMAND "${CMAKE_COMMAND}" -E copy "${FILE}" "${YOTHON_DIR}/${NAME}"
    DEPENDS "${FILE}" VERBATIM)
  list(APPEND YOTHON_COPIES "${YOTHON_DIR}/${NAME}")
endforeach()
add_custom_target(yothon-files ALL DEPENDS ${YOTHON_COPIES})

set(YOTHON_INSTALL_DIR
  "${CMAKE_INSTALL_LIBDIR}/python${Python_VERSION_MAJOR}.${Python_VERSION_MINOR}/site-packages/yothon"
  CACHE STRING "Where to install the module for Python")
# The library is found from where the module is, so that both can move together.
file(RELATIVE_PATH YOTHON_TO_LIB "/${YOTHON_INSTALL_DIR}" "/${CMAKE_INSTALL_LIBDIR}")
set_target_properties(yothon PROPERTIES
  INSTALL_RPATH "$ORIGIN/${YOTHON_TO_LIB};${CMAKE_INSTALL_FULL_LIBDIR}")
install(TARGETS yothon LIBRARY DESTINATION "${YOTHON_INSTALL_DIR}")
install(FILES ${YOTHON_FILES} DESTINATION "${YOTHON_INSTALL_DIR}")
