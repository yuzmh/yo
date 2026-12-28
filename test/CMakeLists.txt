file(GLOB YO_TESTS CONFIGURE_DEPENDS *.cc *.c)

foreach(SOURCE ${YO_TESTS})
  get_filename_component(NAME "${SOURCE}" NAME_WE)
  add_executable(test-${NAME} "${SOURCE}")
  target_link_libraries(test-${NAME} PRIVATE Yo::Yo m)

  # The parts of the longest programs run at the same time.
  set(PARTS "")
  if(NAME STREQUAL "fuzz")
    foreach(PART RANGE 15)
      list(APPEND PARTS "part${PART}")
    endforeach()
  elseif(NAME STREQUAL "patterns")
    file(STRINGS "${SOURCE}" LINES REGEX "TEST \\([a-z]+\\)")
    string(REGEX MATCHALL "TEST \\([a-z]+\\)" PARTS "${LINES}")
    list(TRANSFORM PARTS REPLACE "TEST \\((.*)\\)" "\\1")
  endif()

  foreach(DEVICE ${YO_DEVICES})
    set(NAMES ${PARTS})
    if(NOT NAMES)
      set(NAMES all)
    endif()
    foreach(PART IN LISTS NAMES)
      set(TEST "${DEVICE}.${NAME}.${PART}")
      set(ONLY ${PART})
      if(PART STREQUAL "all")
        set(TEST "${DEVICE}.${NAME}")
        set(ONLY)
      endif()
      add_test(NAME "${TEST}" COMMAND test-${NAME} "${DEVICE}" ${ONLY})
      # The driver of ROCm loses copies if many processes share a GPU.
      if(NOT DEVICE STREQUAL "cpu")
        set_tests_properties("${TEST}" PROPERTIES RESOURCE_LOCK gpu)
      endif()
      # The passes of the compiler are checked. Each test has its own cache.
      set_tests_properties("${TEST}" PROPERTIES TIMEOUT 600 ENVIRONMENT
        "YO_VERIFY=1;YO_HOME=${CMAKE_CURRENT_BINARY_DIR}/cache")
    endforeach()
  endforeach()
endforeach()
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/cache")

# The module for Python, which is compared with NumPy.
if(TARGET yothon)
  execute_process(COMMAND "${Python_EXECUTABLE}" -c "import numpy"
                  RESULT_VARIABLE YO_NO_NUMPY OUTPUT_QUIET ERROR_QUIET)
  if(NOT YO_NO_NUMPY AND NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/python/check.py")
    file(STRINGS "${SOURCE}" LINES REGEX "^def [a-z]+\\(\\):")
    foreach(DEVICE ${YO_DEVICES})
      foreach(LINE IN LISTS LINES)
        string(REGEX REPLACE "def ([a-z]+).*" "\\1" NAME "${LINE}")
        set(TEST "${DEVICE}.Python.${NAME}")
        add_test(NAME "${TEST}"
                 COMMAND "${Python_EXECUTABLE}" "${SOURCE}" "${DEVICE}" ${NAME})
        set_tests_properties("${TEST}" PROPERTIES TIMEOUT 600 ENVIRONMENT
          "PYTHONPATH=${PROJECT_BINARY_DIR}/python;YO_HOME=${CMAKE_CURRENT_BINARY_DIR}/cache")
        if(NOT DEVICE STREQUAL "cpu")
          set_tests_properties("${TEST}" PROPERTIES RESOURCE_LOCK gpu)
        endif()
      endforeach()
    endforeach()
  endif()
endif()

# The examples of the documentation. Those in C use memory of the processor.
if(TARGET yothon AND NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
  file(GLOB_RECURSE PAGES CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/doc/*.md")
  foreach(PAGE "${PROJECT_SOURCE_DIR}/README.md" ${PAGES})
    file(STRINGS "${PAGE}" BLOCKS REGEX "^```(python|c|cpp)$")
    if(NOT BLOCKS)
      continue()
    endif()
    file(RELATIVE_PATH NAME "${PROJECT_SOURCE_DIR}" "${PAGE}")
    foreach(DEVICE ${YO_DEVICES})
      if(NOT DEVICE STREQUAL "cpu" AND NAME MATCHES "^doc/(c|how)/")
        continue()
      endif()
      set(TEST "${DEVICE}.${NAME}")
      add_test(NAME "${TEST}"
        COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/doc.py"
                "${DEVICE}" "${NAME}"
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
      set_tests_properties("${TEST}" PROPERTIES TIMEOUT 600 ENVIRONMENT
        "PYTHONPATH=${PROJECT_BINARY_DIR}/python;YO_HOME=${CMAKE_CURRENT_BINARY_DIR}/cache;YO_LIB=${PROJECT_BINARY_DIR};CC=${CMAKE_C_COMPILER};CXX=${CMAKE_CXX_COMPILER}")
      if(NOT DEVICE STREQUAL "cpu")
        set_tests_properties("${TEST}" PROPERTIES RESOURCE_LOCK gpu)
      endif()
    endforeach()
  endforeach()
endif()
