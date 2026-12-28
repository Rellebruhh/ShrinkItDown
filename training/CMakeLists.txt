cmake_minimum_required(VERSION 3.20)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(ShrinkItDownTraining LANGUAGES CXX)
    include(CTest)
endif()

add_library(sid-training STATIC model.cpp data_v2.cpp)
target_compile_features(sid-training PUBLIC cxx_std_17)
add_executable(sid-train train.cpp)
target_link_libraries(sid-train PRIVATE sid-training)

if(BUILD_TESTING)
    add_executable(sid-training-tests tests.cpp)
    target_link_libraries(sid-training-tests PRIVATE sid-training)
    add_executable(sid-training-data-v2 data_v2_tests.cpp)
    target_link_libraries(sid-training-data-v2 PRIVATE sid-training)
    add_test(NAME sid-training-numerics COMMAND sid-training-tests)
    add_test(NAME sid-training-data-v2 COMMAND sid-training-data-v2)
    add_test(NAME sid-training-cli
        COMMAND ${CMAKE_COMMAND}
        -DTRAIN=$<TARGET_FILE:sid-train>
        -DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/cli-test
        -P ${CMAKE_CURRENT_SOURCE_DIR}/cli-test.cmake)
    add_test(NAME sid-training-v2-cli
        COMMAND ${CMAKE_COMMAND}
        -DTRAIN=$<TARGET_FILE:sid-train>
        -DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/cli-v2-test
        -P ${CMAKE_CURRENT_SOURCE_DIR}/cli-v2-test.cmake)
endif()
