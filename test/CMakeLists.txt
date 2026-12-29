# A mistake in the compiler should end its test, and not take the memory of all
# other programs. The checks of a debug build reserve far more than they use.
set(YO_LIMIT sh -c "ulimit -d 3000000 && exec \"$@\"" sh)
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
  set(YO_LIMIT)
endif()

# Add a test for a device, with variables of the environment and a command.
function(yo_add_test TEST DEVICE)
  cmake_parse_arguments(PARSE_ARGV 2 ARG "" "" "ENVIRONMENT;COMMAND")
  add_test(NAME "${TEST}" COMMAND ${YO_LIMIT} ${ARG_COMMAND}
           WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
  set_tests_properties("${TEST}" PROPERTIES TIMEOUT 600 ENVIRONMENT
    "YO_HOME=${CMAKE_CURRENT_BINARY_DIR}/cache;${ARG_ENVIRONMENT}")
  # The driver of ROCm loses copies if many processes share a GPU.
  if(NOT DEVICE STREQUAL "cpu")
    set_tests_properties("${TEST}" PROPERTIES RESOURCE_LOCK gpu)
  endif()
endfunction()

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
      # The passes of the compiler are checked.
      yo_add_test("${TEST}" ${DEVICE} ENVIRONMENT "YO_VERIFY=1"
        COMMAND $<TARGET_FILE:test-${NAME}> ${DEVICE} ${ONLY})
    endforeach()
  endforeach()
endforeach()
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/cache")

# The device for GPUs of NVIDIA works with a driver that has no GPU here. The
# numbers are the versions of chips, of which the first one is too old.
add_library(fake-cuda SHARED driver/cuda.c)
set_target_properties(fake-cuda PROPERTIES OUTPUT_NAME cuda SOVERSION 1
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/driver")
add_executable(test-driver driver/check.c)
target_link_libraries(test-driver PRIVATE Yo::Yo)
add_dependencies(test-driver fake-cuda)
foreach(CHIP 52 60 75 90 120)
  yo_add_test("cpu.driver.${CHIP}" cpu COMMAND $<TARGET_FILE:test-driver>
    ENVIRONMENT "YO_VERIFY=1" "FAKE_CHIP=${CHIP}"
      "LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}/driver:$ENV{LD_LIBRARY_PATH}")
endforeach()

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
        yo_add_test("${DEVICE}.Python.${NAME}" ${DEVICE}
          ENVIRONMENT "PYTHONPATH=${PROJECT_BINARY_DIR}/python"
          COMMAND "${Python_EXECUTABLE}" "${SOURCE}" ${DEVICE} ${NAME})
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
      yo_add_test("${DEVICE}.${NAME}" ${DEVICE}
        ENVIRONMENT "PYTHONPATH=${PROJECT_BINARY_DIR}/python"
          "YO_LIB=${PROJECT_BINARY_DIR}" "CC=${CMAKE_C_COMPILER}"
          "CXX=${CMAKE_CXX_COMPILER}"
        COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/doc.py"
                ${DEVICE} "${NAME}")
    endforeach()
  endforeach()
endif()
