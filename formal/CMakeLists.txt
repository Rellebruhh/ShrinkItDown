add_executable(sid_rounding_tests rounding_tests.cpp)
target_compile_features(sid_rounding_tests PRIVATE cxx_std_17)
add_test(NAME formal.rounding COMMAND sid_rounding_tests)

option(SID_TEST_LEAN "Run the Lean rounding proof as a CTest test" OFF)
if(SID_TEST_LEAN)
  find_program(SID_LEAN_EXECUTABLE lean REQUIRED)
  add_test(NAME formal.lean
    COMMAND "${SID_LEAN_EXECUTABLE}" -j1 -DwarningAsError=true Rounding.lean)
  set_tests_properties(formal.lean PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
endif()
