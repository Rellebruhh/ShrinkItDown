if(NOT DEFINED BASELINE OR NOT DEFINED WORKDIR)
    message(FATAL_ERROR "BASELINE and WORKDIR must be defined")
endif()

file(REMOVE_RECURSE "${WORKDIR}")
file(MAKE_DIRECTORY "${WORKDIR}")

set(input_file "${WORKDIR}/requests.txt")
set(expected_file "${WORKDIR}/expected.jsonl")
set(actual_file "${WORKDIR}/actual.jsonl")

file(WRITE "${input_file}"
"What is the temperature in room 2?\n"
"Check humidity in room 1\r\n"
"Turn on the light in room 3.\n"
"Do not turn on the light in room 1\n"
"Temperature and humidity in room 2\n"
"\n"
"Is the light on in room 1?\n"
"Switch off room 2 lights\n"
)

file(WRITE "${expected_file}"
"{\"tool\":\"temperature\",\"room\":2}\n"
"{\"tool\":\"humidity\",\"room\":1}\n"
"{\"tool\":\"light\",\"room\":3,\"on\":true}\n"
"{\"tool\":\"none\"}\n"
"{\"tool\":\"none\"}\n"
"{\"tool\":\"none\"}\n"
"{\"tool\":\"none\"}\n"
"{\"tool\":\"light\",\"room\":2,\"on\":false}\n"
)

execute_process(
    COMMAND "${BASELINE}"
    INPUT_FILE "${input_file}"
    OUTPUT_FILE "${actual_file}"
    RESULT_VARIABLE run_result
)
if(NOT run_result EQUAL 0)
    message(FATAL_ERROR "sid-baseline exited with ${run_result}")
endif()

file(READ "${expected_file}" expected_text)
file(READ "${actual_file}" actual_text)
if(NOT actual_text STREQUAL expected_text)
    message(FATAL_ERROR
        "CLI output mismatch.\nExpected:\n${expected_text}\nActual:\n${actual_text}")
endif()

# Empty stdin must produce empty stdout and exit 0.
set(empty_in "${WORKDIR}/empty.txt")
set(empty_out "${WORKDIR}/empty.out")
file(WRITE "${empty_in}" "")
execute_process(
    COMMAND "${BASELINE}"
    INPUT_FILE "${empty_in}"
    OUTPUT_FILE "${empty_out}"
    RESULT_VARIABLE empty_result
)
if(NOT empty_result EQUAL 0)
    message(FATAL_ERROR "sid-baseline exited with ${empty_result} on empty stdin")
endif()
file(SIZE "${empty_out}" empty_size)
if(NOT empty_size EQUAL 0)
    message(FATAL_ERROR "expected empty output on empty stdin, got ${empty_size} bytes")
endif()

# Unexpected arguments must fail with non-zero status.
execute_process(
    COMMAND "${BASELINE}" --unknown-flag
    RESULT_VARIABLE bad_arg_result
    ERROR_QUIET
)
if(bad_arg_result EQUAL 0)
    message(FATAL_ERROR "expected non-zero exit for unexpected argument")
endif()
