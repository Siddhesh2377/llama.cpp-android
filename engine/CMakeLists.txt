if(TARGET tn-engine)
    return()
endif()

set(ENGINE_SOURCES
    tn-log.cpp
    thread-engine.cpp
    power-engine.cpp
    ggml-engine.cpp
    ggml-engine-vlm.cpp
    rag-engine.cpp
    vt_cache.cpp
    vlm_kv_cache.cpp
)

add_library(tn-engine STATIC ${ENGINE_SOURCES})

target_include_directories(tn-engine PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/common
    ${CMAKE_SOURCE_DIR}/ggml/include
    ${CMAKE_SOURCE_DIR}/vendor
)

target_link_libraries(tn-engine PUBLIC mtmd llama-common llama ggml)
target_compile_features(tn-engine PRIVATE cxx_std_17)

target_compile_options(tn-engine PRIVATE -Wno-cast-qual)

# ── vlm-bench ────────────────────────────────────────────────────────────────
# Standalone binary used to measure VLM per-stage timings on an Android device.
add_executable(vlm-bench vlm-bench.cpp)
target_link_libraries(vlm-bench PRIVATE tn-engine)
target_compile_features(vlm-bench PRIVATE cxx_std_17)
if(ANDROID)
    target_link_libraries(vlm-bench PRIVATE log)
endif()

# ── kernel-microbench ────────────────────────────────────────────────────────
# Single-op timing harness for chasing kernel-level regressions (i8mm n=1,
# repack, etc.). Push to /data/local/tmp and run via adb. See top of
# kernel-microbench.cpp for argv flags.
add_executable(kernel-microbench kernel-microbench.cpp)
target_link_libraries(kernel-microbench PRIVATE tn-engine)
target_compile_features(kernel-microbench PRIVATE cxx_std_17)
if(ANDROID)
    target_link_libraries(kernel-microbench PRIVATE log)
endif()

# ── engine-test ──────────────────────────────────────────────────────────────
# End-to-end checks. `unit` needs no model; the model suites are registered
# with CTest when TN_TEST_MODELS_DIR points at a directory of GGUF files
# (see engine/tests/README.md for the expected names).
add_executable(engine-test tests/engine-test.cpp)
target_link_libraries(engine-test PRIVATE tn-engine)
target_compile_features(engine-test PRIVATE cxx_std_17)
if(ANDROID)
    target_link_libraries(engine-test PRIVATE log)
endif()

if(NOT ANDROID)
    add_test(NAME tn-engine-unit COMMAND engine-test unit)

    set(TN_TEST_MODELS_DIR "" CACHE PATH "directory holding the GGUF models used by engine-test")
    if(TN_TEST_MODELS_DIR)
        file(GLOB TN_LLM_MODELS   "${TN_TEST_MODELS_DIR}/llm-*.gguf")
        file(GLOB TN_EMBED_MODELS "${TN_TEST_MODELS_DIR}/embed-*.gguf")
        file(GLOB TN_VLM_MODELS   "${TN_TEST_MODELS_DIR}/vlm-*.gguf")
        foreach(model ${TN_LLM_MODELS})
            get_filename_component(name ${model} NAME)
            string(REPLACE ".gguf" "" name ${name})
            add_test(NAME tn-engine-${name} COMMAND engine-test llm ${model})
        endforeach()
        foreach(model ${TN_EMBED_MODELS})
            get_filename_component(name ${model} NAME)
            string(REPLACE ".gguf" "" name ${name})
            add_test(NAME tn-engine-${name} COMMAND engine-test rag ${model})
        endforeach()
        foreach(model ${TN_VLM_MODELS})
            get_filename_component(name ${model} NAME)
            string(REPLACE ".gguf" "" name ${name})
            string(REPLACE "/vlm-" "/mmproj-" mmproj ${model})
            if(EXISTS ${mmproj})
                add_test(NAME tn-engine-${name}
                    COMMAND engine-test vlm ${model} ${mmproj} ${CMAKE_SOURCE_DIR}/tools/mtmd/test-1.jpeg)
            endif()
        endforeach()
    endif()
endif()
