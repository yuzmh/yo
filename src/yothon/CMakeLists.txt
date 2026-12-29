# The module is a folder in build/python, which PYTHONPATH can name.
set(YOTHON_DIR "${PROJECT_BINARY_DIR}/python/yothon")
file(GLOB YOTHON_SOURCES CONFIGURE_DEPENDS *.c)
file(GLOB YOTHON_FILES CONFIGURE_DEPENDS yothon/*)
list(FILTER YOTHON_FILES EXCLUDE REGEX __pycache__)

Python_add_library(yothon MODULE WITH_SOABI ${YOTHON_SOURCES})
# A wheel has one library, so Yo is a part of it there.
if(YO_WHEEL)
  target_sources(yothon PRIVATE $<TARGET_OBJECTS:YoObjects>)
  target_include_directories(yothon PRIVATE "${PROJECT_SOURCE_DIR}/include")
  target_link_libraries(yothon PRIVATE ${YO_LIBRARIES})
else()
  target_link_libraries(yothon PRIVATE Yo::Yo)
endif()
# Python passes more to functions than some of them need.
target_compile_options(yothon PRIVATE -Wno-unused-parameter ${YO_LTO_FLAGS})
target_link_options(yothon PRIVATE ${YO_LTO_FLAGS})
if(YO_LLD)
  target_link_options(yothon PRIVATE
    -fuse-ld=lld "$<$<CONFIG:Release>:-Wl,--icf=all>")
endif()
target_link_options(yothon PRIVATE
  "$<$<CONFIG:Release>:-s;-Wl,--gc-sections,--as-needed>"
  "-Wl,--version-script=${PROJECT_SOURCE_DIR}/cmake/yothon.exports")
set_target_properties(yothon PROPERTIES
  OUTPUT_NAME _core LINKER_LANGUAGE CXX LIBRARY_OUTPUT_DIRECTORY "${YOTHON_DIR}")

foreach(FILE ${YOTHON_FILES})
  get_filename_component(NAME "${FILE}" NAME)
  add_custom_command(OUTPUT "${YOTHON_DIR}/${NAME}"
    COMMAND "${CMAKE_COMMAND}" -E copy "${FILE}" "${YOTHON_DIR}/${NAME}"
    DEPENDS "${FILE}" VERBATIM)
  list(APPEND YOTHON_COPIES "${YOTHON_DIR}/${NAME}")
endforeach()
add_custom_target(yothon-files ALL DEPENDS ${YOTHON_COPIES})

if(YO_WHEEL)
  install(TARGETS yothon LIBRARY DESTINATION yothon COMPONENT wheel)
  install(FILES ${YOTHON_FILES} DESTINATION yothon COMPONENT wheel)
  return()
endif()

set(YOTHON_INSTALL_DIR
  "${CMAKE_INSTALL_LIBDIR}/python${Python_VERSION_MAJOR}.${Python_VERSION_MINOR}/site-packages/yothon"
  CACHE STRING "Where to install the module for Python")
# The library is found from where the module is, so that both can move together.
file(RELATIVE_PATH YOTHON_TO_LIB "/${YOTHON_INSTALL_DIR}" "/${CMAKE_INSTALL_LIBDIR}")
set_target_properties(yothon PROPERTIES
  INSTALL_RPATH "$ORIGIN/${YOTHON_TO_LIB};${CMAKE_INSTALL_FULL_LIBDIR}")
install(TARGETS yothon LIBRARY DESTINATION "${YOTHON_INSTALL_DIR}")
install(FILES ${YOTHON_FILES} DESTINATION "${YOTHON_INSTALL_DIR}")
