# Tool-Neuron engine

This directory holds everything Tool-Neuron adds to llama.cpp. The rest of the repository is upstream `ggml-org/llama.cpp` with no source changes, so syncing with upstream is a rebase of this directory plus one hook in the root `CMakeLists.txt`.

## What is here

| File | Purpose |
|---|---|
| `ggml-engine.{h,cpp}`, `ggml-engine-vlm.cpp` | C API for loading a GGUF by path or file descriptor, generating text, context accounting, session save and load, sliding-window KV eviction, and image input through `mtmd`. |
| `rag-engine.{h,cpp}` | Embedding model host with late chunking, binary-quantized search, float re-rank, and index export and import. |
| `thread-engine.{h,cpp}` | CPU cluster detection and per-mode thread, affinity and batch settings. |
| `power-engine.{h,cpp}` | Thermal zone polling and the thread mode it recommends. |
| `vt_cache.{h,cpp}` | On-disk cache of vision-encoder output, keyed by image hash. |
| `vlm_kv_cache.{h,cpp}` | On-disk cache of KV state after an image prefill. |
| `tn-log.{h,cpp}` | Logger. `tn_log_bridge_llama()` routes llama.cpp and mtmd output through it. |
| `vlm-bench.cpp`, `kernel-microbench.cpp` | Timing tools for a device. |
| `tests/engine-test.cpp` | End-to-end checks, described below. |

The engine calls only public APIs: `llama.h`, `common/`, and `tools/mtmd`. It does not include upstream internals, and that is the rule that keeps rebases cheap. If a feature needs a change inside `src/`, `ggml/` or `tools/mtmd`, make it a separate small commit so it can be dropped when upstream gains the same thing.

## Build

Host:

```sh
cmake -S . -B build-host -G Ninja -DTN_BUILD_ENGINE=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DLLAMA_BUILD_SERVER=OFF -DLLAMA_OPENSSL=OFF -DBUILD_SHARED_LIBS=OFF
cmake --build build-host --target tn-engine engine-test
```

Android arm64 (the flags `gguf_lib` uses):

```sh
cmake -S . -B build-android -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-29 \
  -DTN_BUILD_ENGINE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_OPENSSL=OFF \
  -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF \
  -DGGML_CPU_ARM_ARCH=armv8-a -DGGML_CPU_KLEIDIAI=ON \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,-z,max-page-size=16384"
cmake --build build-android --target engine-test vlm-bench kernel-microbench
```

`TN_BUILD_ENGINE` needs `LLAMA_BUILD_COMMON=ON` and builds `tools/mtmd` itself when the tools tree is off. An app that embeds this repository with `add_subdirectory` links the `tn-engine` target.

## Tests

`engine-test` has four suites. Its exit code is the number of failed checks.

```sh
engine-test unit
engine-test llm <model.gguf>
engine-test rag <embedding.gguf>
engine-test vlm <model.gguf> <mmproj.gguf> <image>
```

`unit` needs no model. It covers defaults, null and unloaded handles, thread and thermal policy, and both disk caches. The model suites cover path and fd loading, greedy determinism, stop sequences, cancellation from the token callback, session round trips, KV eviction, thread modes, embedding similarity, retrieval, index export and import, and image description.

To run them through CTest, put models in one directory using these names and pass it at configure time:

```
llm-<name>.gguf
embed-<name>.gguf
vlm-<name>.gguf  +  mmproj-<name>.gguf
```

```sh
cmake -S . -B build-host -DTN_BUILD_ENGINE=ON -DTN_TEST_MODELS_DIR=$PWD/models-test
ctest --test-dir build-host -R tn-engine --output-on-failure
```

On a device:

```sh
adb push build-android/bin/engine-test /data/local/tmp/tn/
adb push models-test/llm-lfm2-350m-q4.gguf /data/local/tmp/tn/
adb shell "cd /data/local/tmp/tn && TMPDIR=/data/local/tmp/tn ./engine-test llm llm-lfm2-350m-q4.gguf"
```

## Things to know

- **Prompts are already templated.** `ggml_engine_generate` and `ggml_engine_vlm_generate` take the final prompt string. Apply the chat template before calling them. A chat-tuned model given a bare prompt can answer with an immediate end-of-sequence token.
- **File descriptors.** `*_load_model_from_fd` dups the descriptor and loads through `llama_model_load_from_file_ptr`, so the caller can close its copy right after the call. This is the path for Android SAF `content://` models. `ggml_engine_vlm_load_from_fd` still goes through `/proc/self/fd/N`, because `mtmd` only accepts a path; it works for app-private files and can fail for SAF documents.
- **Embedding models.** `rag-engine` runs every model through `llama_decode`. That covers encoder-only models (nomic, BGE) and decoder-only ones (Qwen3-Embedding, EmbeddingGemma). `llama_encode` crashes on the second kind.
- **Sessions.** A session file is a plain llama state file. The saved token count carries `n_past`. Files written by the pre-rebase fork, which appended a 12-byte trailer, do not load.
- **`rag_engine_extract_text`** needs `rag_ingest_extract`, which the host app provides. The symbol is weak; without it the function returns null.
- **Batch API.** The engine still uses `llama_batch` and `llama_decode`, which upstream has marked deprecated in favour of `llama_batch_ext` and `llama_process`. They work today and produce build warnings.

## Syncing with upstream

```sh
git fetch upstream master
git rebase upstream/master        # on the port branch
cmake --build build-host --target engine-test && ctest --test-dir build-host -R tn-engine
```

Compile errors after a rebase are almost always signature changes in `mtmd.h`, `mtmd-helper.h` or `llama.h`. Check any struct the engine fills field by field (`mtmd_input_text`, `llama_model_params`, `llama_context_params`): a new field left uninitialized compiles cleanly and fails at run time. Value-initialize them with `{}` or start from the `*_default_params()` function.
