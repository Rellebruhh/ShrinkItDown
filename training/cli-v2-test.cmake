function(run_train expected_code)
    execute_process(COMMAND ${ARGN}
        RESULT_VARIABLE result OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr)
    if(expected_code EQUAL 0 AND NOT result EQUAL 0)
        message(FATAL_ERROR "${ARGN} failed (${result})\n${stdout}${stderr}")
    endif()
    if(NOT expected_code EQUAL 0 AND result EQUAL 0)
        message(FATAL_ERROR "${ARGN} unexpectedly succeeded\n${stdout}${stderr}")
    endif()
    set(train_output "${stdout}" PARENT_SCOPE)
    set(train_error "${stderr}" PARENT_SCOPE)
endfunction()

function(compare_dir dir_a dir_b)
    foreach(name ${ARGN})
        execute_process(COMMAND "${CMAKE_COMMAND}" -E compare_files
            "${dir_a}/${name}" "${dir_b}/${name}" RESULT_VARIABLE result)
        if(NOT result EQUAL 0)
            message(FATAL_ERROR "${name} differs between ${dir_a} and ${dir_b}")
        endif()
    endforeach()
endfunction()

function(check_model_updates path expected_le_hex label)
    file(READ "${path}" header OFFSET 0 LIMIT 28 HEX)
    string(SUBSTRING "${header}" 0 16 magic_hex)
    if(NOT magic_hex STREQUAL "5349444d30303031")
        message(FATAL_ERROR "${label}: bad SIDM0001 magic ${magic_hex}")
    endif()
    string(SUBSTRING "${header}" 48 8 updates_hex)
    if(NOT updates_hex STREQUAL "${expected_le_hex}")
        message(FATAL_ERROR "${label}: expected updates hex ${expected_le_hex}, got ${updates_hex}")
    endif()
endfunction()

file(REMOVE_RECURSE "${OUTPUT}")

# 1. Deterministic export-corpus and SHA-256 verification.
run_train(0 "${TRAIN}" export-corpus "${OUTPUT}/exp1" --corpus synthetic-v2)
run_train(0 "${TRAIN}" export-corpus "${OUTPUT}/exp2" --corpus synthetic-v2)
compare_dir("${OUTPUT}/exp1" "${OUTPUT}/exp2"
    pretrain-train.txt pretrain-dev.txt tune-train.jsonl tune-dev.jsonl
    corpus-manifest.json corpus-families.jsonl)

file(READ "${OUTPUT}/exp1/corpus-manifest.json" manifest)
foreach(entry pretrain:pretrain-train.txt pretrain_dev:pretrain-dev.txt
              tune:tune-train.jsonl tune_dev:tune-dev.jsonl)
    string(REPLACE ":" ";" pair "${entry}")
    list(GET pair 0 split_key)
    list(GET pair 1 split_file)
    string(JSON expected_sha GET "${manifest}" splits "${split_key}" sha256)
    file(SHA256 "${OUTPUT}/exp1/${split_file}" actual_sha)
    if(NOT actual_sha STREQUAL "${expected_sha}")
        message(FATAL_ERROR "${split_file} SHA-256 mismatch: manifest=${expected_sha} actual=${actual_sha}")
    endif()
endforeach()

# 2. v1 still rejects 0 pretrain steps and rejects conflicting env/flag.
run_train(1 "${TRAIN}" pilot "${OUTPUT}/v1-zero" 0 5 8 7 1 2 96)
run_train(1 "${CMAKE_COMMAND}" -E env "SID_CORPUS=synthetic-v2"
    "${TRAIN}" pilot "${OUTPUT}/conflict" 5 5 8 7 1 2 96 --corpus synthetic-v1)

# 3. v2 0-step pretrain ablation via SID_CORPUS=synthetic-v2 + mid-tune resume.
run_train(0 "${CMAKE_COMMAND}" -E env "SID_CORPUS=synthetic-v2"
    "${TRAIN}" pilot "${OUTPUT}/v2-z-full" 0 12 8 7 1 2 96)
run_train(0 "${CMAKE_COMMAND}" -E env "SID_CORPUS=synthetic-v2"
    "${TRAIN}" pilot "${OUTPUT}/v2-z-split" 0 12 8 7 1 2 96 --max-updates 4)
run_train(0 "${TRAIN}" resume "${OUTPUT}/v2-z-split")

set(V2_FILES progress.sid pretrain.sid tuned.sid learning.csv validation.csv
             config.json pretrain-train.txt pretrain-dev.txt tune-train.jsonl
             tune-dev.jsonl corpus-manifest.json corpus-families.jsonl predictions.jsonl)
compare_dir("${OUTPUT}/v2-z-full" "${OUTPUT}/v2-z-split" ${V2_FILES})

# Verify 0-step pretrain.sid has updates == 0 and initial == pretrain in validation.csv.
check_model_updates("${OUTPUT}/v2-z-full/pretrain.sid" "00000000" "v2-z pretrain.sid")
check_model_updates("${OUTPUT}/v2-z-full/tuned.sid" "0c000000" "v2-z tuned.sid")
file(STRINGS "${OUTPUT}/v2-z-full/validation.csv" val_rows)
list(GET val_rows 1 init_row)
list(GET val_rows 2 pre_row)
string(REGEX REPLACE "^initial," "" init_losses "${init_row}")
string(REGEX REPLACE "^pretrain," "" pre_losses "${pre_row}")
if(NOT init_losses STREQUAL "${pre_losses}")
    message(FATAL_ERROR "0-step v2 initial/pretrain validation mismatch: ${init_row} vs ${pre_row}")
endif()

# 4. v2 nonzero pretrain: uninterrupted vs paused EXACTLY at phase boundary vs multi-split.
run_train(0 "${TRAIN}" pilot "${OUTPUT}/v2-p-full" 10 12 8 7 1 2 96 --corpus synthetic-v2)
run_train(0 "${TRAIN}" pilot "${OUTPUT}/v2-p-bound" 10 12 8 7 1 2 96 --corpus synthetic-v2 --max-updates 10)
run_train(0 "${TRAIN}" resume "${OUTPUT}/v2-p-bound")
compare_dir("${OUTPUT}/v2-p-full" "${OUTPUT}/v2-p-bound" ${V2_FILES})

run_train(0 "${TRAIN}" pilot "${OUTPUT}/v2-p-multi" 10 12 8 7 1 2 96 --corpus synthetic-v2 --max-updates 4)
run_train(0 "${TRAIN}" resume "${OUTPUT}/v2-p-multi" --max-updates 6)
run_train(0 "${TRAIN}" resume "${OUTPUT}/v2-p-multi" --max-updates 5)
run_train(0 "${TRAIN}" resume "${OUTPUT}/v2-p-multi")
compare_dir("${OUTPUT}/v2-p-full" "${OUTPUT}/v2-p-multi" ${V2_FILES})

# Verify Adam update reset at v2 phase transition (pretrain=10, tuned=12, NOT 22!).
check_model_updates("${OUTPUT}/v2-p-full/pretrain.sid" "0a000000" "v2-p pretrain.sid")
check_model_updates("${OUTPUT}/v2-p-full/tuned.sid" "0c000000" "v2-p tuned.sid")

# Verify identical tune_sampler_seed and tune_reset_optimizer across both v2 arms.
file(READ "${OUTPUT}/v2-z-full/config.json" cfg_z)
file(READ "${OUTPUT}/v2-p-full/config.json" cfg_p)
string(JSON seed_z GET "${cfg_z}" tune_sampler_seed)
string(JSON seed_p GET "${cfg_p}" tune_sampler_seed)
string(JSON reset_z GET "${cfg_z}" tune_reset_optimizer)
string(JSON reset_p GET "${cfg_p}" tune_reset_optimizer)
if(NOT seed_z EQUAL seed_p OR NOT reset_z OR NOT reset_p)
    message(FATAL_ERROR "v2 ablation arms differ in tune RNG seed or reset flag")
endif()

# Verify v1 still keeps combined optimizer updates (12 + 13 = 25 = 0x19).
run_train(0 "${TRAIN}" pilot "${OUTPUT}/v1-check" 12 13 8 7 1 2 96)
check_model_updates("${OUTPUT}/v1-check/tuned.sid" "19000000" "v1 tuned.sid")

# 5. Cross-corpus resume rejection (both flag and SID_CORPUS env).
run_train(0 "${TRAIN}" pilot "${OUTPUT}/v1-paused" 10 5 8 7 1 2 96 --max-updates 3)
run_train(1 "${TRAIN}" resume "${OUTPUT}/v1-paused" --corpus synthetic-v2)
run_train(1 "${CMAKE_COMMAND}" -E env "SID_CORPUS=synthetic-v2"
    "${TRAIN}" resume "${OUTPUT}/v1-paused")

run_train(0 "${TRAIN}" pilot "${OUTPUT}/v2-paused" 10 5 8 7 1 2 96 --corpus synthetic-v2 --max-updates 3)
run_train(1 "${TRAIN}" resume "${OUTPUT}/v2-paused" --corpus synthetic-v1)
run_train(1 "${CMAKE_COMMAND}" -E env "SID_CORPUS=synthetic-v1"
    "${TRAIN}" resume "${OUTPUT}/v2-paused")

# 6. Tampered corpus SHA-256 digest in SIDR0002 progress.sid must be rejected on resume.
# Layout: 8B magic + 4B id_len + 20B "builtin-synthetic-v2" = 32 bytes before manifest digest.
find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
    execute_process(COMMAND "${Python3_EXECUTABLE}" -c
        "import pathlib, sys; p = pathlib.Path(sys.argv[1]); b = bytearray(p.read_bytes()); b[32] = ord('1') if b[32] != ord('1') else ord('0'); p.write_bytes(b)"
        "${OUTPUT}/v2-paused/progress.sid"
        RESULT_VARIABLE py_res)
    if(NOT py_res EQUAL 0)
        message(FATAL_ERROR "failed to tamper checkpoint for negative test")
    endif()
    run_train(1 "${TRAIN}" resume "${OUTPUT}/v2-paused")
endif()
