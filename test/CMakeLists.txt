file(GLOB YO_TESTS CONFIGURE_DEPENDS *.cpp *.c)

foreach(SOURCE ${YO_TESTS})
  get_filename_component(NAME "${SOURCE}" NAME_WE)
  add_executable(test-${NAME} "${SOURCE}")
  target_link_libraries(test-${NAME} PRIVATE Yo::Yo)
  if(NOT WIN32)
    target_link_libraries(test-${NAME} PRIVATE m)
  endif()

  # The parts of the longest program run at the same time.
  set(PARTS "")
  if(NAME STREQUAL "Fuzz")
    foreach(PART RANGE 15)
      list(APPEND PARTS "part${PART}")
    endforeach()
  endif()

  foreach(DEVICE ${YO_DEVICES})
    foreach(PART IN LISTS PARTS ITEMS "")
      if(PARTS AND PART STREQUAL "")
        continue()
      endif()
      string(REGEX REPLACE "\\.$" "" TEST "${DEVICE}.${NAME}.${PART}")
      add_test(NAME "${TEST}" COMMAND test-${NAME} "${DEVICE}" ${PART})
      # The passes of the compiler are checked. Each test has its own cache.
      set_tests_properties("${TEST}" PROPERTIES TIMEOUT 600 ENVIRONMENT
        "YO_VERIFY=1;YO_HOME=${CMAKE_CURRENT_BINARY_DIR}/cache")
    endforeach()
  endforeach()
endforeach()
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/cache")
