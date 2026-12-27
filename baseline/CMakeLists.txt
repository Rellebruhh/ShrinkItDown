cmake_minimum_required(VERSION 3.20)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(ShrinkItDownBaseline VERSION 0.1.0 LANGUAGES CXX)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    include(CTest)
endif()

add_library(sid-baseline-lib STATIC parser.cpp)
target_compile_features(sid-baseline-lib PUBLIC cxx_std_17)
target_include_directories(sid-baseline-lib PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")

if(MSVC)
    target_compile_options(sid-baseline-lib PRIVATE /W4)
else()
    target_compile_options(sid-baseline-lib PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(sid-baseline main.cpp)
target_link_libraries(sid-baseline PRIVATE sid-baseline-lib)
if(MSVC)
    target_compile_options(sid-baseline PRIVATE /W4)
else()
    target_compile_options(sid-baseline PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(BUILD_TESTING)
    add_executable(sid-baseline-tests tests.cpp)
    target_link_libraries(sid-baseline-tests PRIVATE sid-baseline-lib)
    if(MSVC)
        target_compile_options(sid-baseline-tests PRIVATE /W4)
    else()
        target_compile_options(sid-baseline-tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME baseline.parser COMMAND sid-baseline-tests)
    add_test(NAME baseline.cli
        COMMAND "${CMAKE_COMMAND}"
            "-DBASELINE=$<TARGET_FILE:sid-baseline>"
            "-DWORKDIR=${CMAKE_CURRENT_BINARY_DIR}/cli-test"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cli-test.cmake")
endif()
