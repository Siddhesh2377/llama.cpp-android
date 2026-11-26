// End-to-end checks for the Tool-Neuron engine. Runs on the host and on
// Android (push to /data/local/tmp). Exit code is the number of failed checks.
//
//   engine-test unit
//   engine-test llm <model.gguf>
//   engine-test rag <embedding.gguf>
//   engine-test vlm <model.gguf> <mmproj.gguf> <image>

#include "ggml-engine.h"
#include "power-engine.h"
#include "rag-engine.h"
#include "thread-engine.h"
#include "vlm_kv_cache.h"
#include "vt_cache.h"

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

static int g_failed = 0;
static int g_passed = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (cond) {                                                              \
            g_passed++;                                                          \
        } else {                                                                 \
            g_failed++;                                                          \
            std::fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); \
        }                                                                        \
    } while (0)

struct capture {
    std::string text;
    int         n_tokens   = 0;
    int         stop_after = -1;
};

static bool on_token(const char * piece, void * ud) {
    auto * c = (capture *) ud;
    c->text += piece;
    c->n_tokens++;
    return c->stop_after < 0 || c->n_tokens < c->stop_after;
}

static ggml_engine_sampling greedy(int n_predict) {
    ggml_engine_sampling s = ggml_engine_default_sampling();
    s.temperature    = 0.0f;
    s.top_k          = 0;
    s.top_p          = 1.0f;
    s.min_p          = 0.0f;
    s.repeat_penalty = 1.0f;
    s.n_predict      = n_predict;
    return s;
}

static ggml_engine_params small_params() {
    ggml_engine_params p = ggml_engine_default_params();
    p.n_ctx = 2048;
    return p;
}

static std::string take(char * s) {
    std::string out = s ? s : "";
    ggml_engine_free_string(s);
    return out;
}

static bool read_file(const char * path, std::vector<unsigned char> & out) {
    FILE * f = std::fopen(path, "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    out.resize((size_t) sz);
    const size_t n = std::fread(out.data(), 1, (size_t) sz, f);
    std::fclose(f);
    return n == (size_t) sz;
}

// ── unit: no model needed ────────────────────────────────────────────────────

static void test_unit() {
    ggml_engine_params p = ggml_engine_default_params();
    CHECK(p.use_mmap && !p.use_mlock && p.flash_attn);

    ggml_engine_sampling s = ggml_engine_default_sampling();
    CHECK(s.temperature > 0.0f && s.n_predict > 0 && s.stop_sequence_count == 0);

    ggml_engine_device_info dev = ggml_engine_get_device_info();
    CHECK(dev.n_cores_total > 0);
    CHECK(dev.n_perf_cores + dev.n_efficiency_cores <= dev.n_cores_total);
    CHECK(ggml_engine_recommend_batch(500LL * 1024 * 1024) > 0);

    // every entry point must tolerate null / unloaded engines
    CHECK(!ggml_engine_is_loaded(nullptr));
    CHECK(ggml_engine_load_model(nullptr, "x") == GGML_ENGINE_ERROR_LOAD_FAILED);
    CHECK(ggml_engine_context_size(nullptr) == 0);
    CHECK(ggml_engine_context_used(nullptr) == 0);
    ggml_engine_unload_model(nullptr);
    ggml_engine_cancel(nullptr);
    ggml_engine_clear_context(nullptr);
    ggml_engine_free(nullptr);
    CHECK(!ggml_engine_vlm_is_loaded(nullptr));
    ggml_engine_vlm_free(nullptr);
    CHECK(!rag_engine_is_loaded(nullptr));
    rag_engine_free(nullptr);

    ggml_engine_t * eng = ggml_engine_create(small_params());
    CHECK(eng != nullptr);
    CHECK(!ggml_engine_is_loaded(eng));
    CHECK(ggml_engine_generate(eng, "hi", greedy(4), nullptr, nullptr) == GGML_ENGINE_ERROR_NO_MODEL);
    CHECK(ggml_engine_load_model(eng, "/nonexistent/model.gguf") == GGML_ENGINE_ERROR_LOAD_FAILED);
    CHECK(ggml_engine_load_model_from_fd(eng, -1) == GGML_ENGINE_ERROR_LOAD_FAILED);
    CHECK(!ggml_engine_is_loaded(eng));
    CHECK(ggml_engine_vlm_load(eng, "/nonexistent/mmproj.gguf", ggml_engine_vlm_default_params()) == nullptr);
    CHECK(take(ggml_engine_model_info_json(eng)).size() >= 2);
    ggml_engine_free(eng);

    rag_engine_t * rag = rag_engine_create(rag_engine_default_params());
    CHECK(rag != nullptr);
    CHECK(rag_engine_load_model(rag, "/nonexistent/embed.gguf") != 0);
    CHECK(rag_engine_load_model_from_fd(rag, -1) != 0);
    CHECK(rag_engine_document_count(rag) == 0);
    CHECK(rag_engine_add_document(rag, "text", "doc") < 0);
    int32_t n = -1;
    CHECK(rag_engine_query(rag, "q", &n) == nullptr);
    rag_engine_free(rag);
}

static std::string make_temp_dir() {
    const char * base = std::getenv("TMPDIR");
    std::string tmpl = std::string(base ? base : "/tmp") + "/tn-engine-test-XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    const char * dir = mkdtemp(buf.data());
    return dir ? dir : "";
}

static void fill_hash(uint8_t * hash, uint8_t seed) {
    for (int i = 0; i < 32; i++) hash[i] = (uint8_t) (seed + i);
}

static void test_thread_and_power() {
    tn_device_info dev = tn_detect_device();
    CHECK(dev.n_cores_total > 0);

    for (int mode = TN_THREAD_POWER_SAVING; mode <= TN_THREAD_PERFORMANCE; mode++) {
        tn_thread_config cfg = tn_thread_config_for_mode((tn_thread_mode) mode);
        CHECK(cfg.n_threads_generation >= 1 && cfg.n_threads_generation <= dev.n_cores_total);
        CHECK(cfg.n_threads_batch >= 1 && cfg.n_threads_batch <= dev.n_cores_total);
        CHECK(cfg.n_batch > 0);
        CHECK(cfg.n_perf_core_ids >= 0 && cfg.n_perf_core_ids <= 16);
        CHECK(cfg.n_efficiency_core_ids >= 0 && cfg.n_efficiency_core_ids <= 16);
    }
    tn_thread_config saving = tn_thread_config_for_mode(TN_THREAD_POWER_SAVING);
    tn_thread_config perf   = tn_thread_config_for_mode(TN_THREAD_PERFORMANCE);
    CHECK(saving.n_threads_generation <= perf.n_threads_generation);

    const int64_t gb = 1024LL * 1024 * 1024;
    CHECK(tn_max_model_size(8 * gb, 4096) >= tn_max_model_size(4 * gb, 4096));
    CHECK(tn_max_model_size(4 * gb, 4096) < 4 * gb);
    CHECK(tn_recommend_batch_size(200 * 1024 * 1024) > 0);
    CHECK(tn_available_ram_bytes() > 0);

    tn_power_state now = tn_power_get_thermal_state();
    CHECK(now.throttling_level >= 0 && now.throttling_level <= 3);

    tn_power_state cool{};
    cool.max_temp_milli_c = 30000;
    cool.n_zones_read     = 1;
    CHECK(tn_power_recommend_mode(TN_THREAD_PERFORMANCE, &cool) == TN_THREAD_PERFORMANCE);
    CHECK(tn_power_recommend_mode(TN_THREAD_POWER_SAVING, &cool) == TN_THREAD_POWER_SAVING);

    tn_power_state critical{};
    critical.max_temp_milli_c = 110000;
    critical.throttling_level = 3;
    critical.n_zones_read     = 1;
    CHECK(tn_power_recommend_mode(TN_THREAD_PERFORMANCE, &critical) < TN_THREAD_PERFORMANCE);
    CHECK(tn_power_recommend_mode(TN_THREAD_POWER_SAVING, &critical) == TN_THREAD_POWER_SAVING);
}

static void test_vt_cache() {
    const std::string dir = make_temp_dir();
    CHECK(!dir.empty());
    if (dir.empty()) return;

    const int32_t n_tokens = 16, n_embd = 64;
    std::vector<float> embd((size_t) n_tokens * n_embd);
    for (size_t i = 0; i < embd.size(); i++) embd[i] = (float) i * 0.25f;
    const int64_t entry_bytes = (int64_t) (embd.size() * sizeof(float));

    uint8_t h1[32], h2[32], h3[32];
    fill_hash(h1, 1); fill_hash(h2, 50); fill_hash(h3, 100);

    vt_cache_t * c = vt_cache_create(dir.c_str(), entry_bytes * 10);
    CHECK(c != nullptr);
    if (!c) return;
    CHECK(vt_cache_count(c) == 0);

    std::vector<float> out(embd.size());
    int32_t out_tok = 0, out_embd = 0;
    CHECK(!vt_cache_lookup(c, h1, out.data(), out.size(), &out_tok, &out_embd));
    CHECK(vt_cache_misses(c) == 1);

    CHECK(vt_cache_store(c, h1, embd.data(), n_tokens, n_embd));
    CHECK(vt_cache_count(c) == 1 && vt_cache_total_bytes(c) >= entry_bytes);
    CHECK(vt_cache_peek(c, h1, &out_tok, &out_embd) && out_tok == n_tokens && out_embd == n_embd);
    CHECK(vt_cache_lookup(c, h1, out.data(), out.size(), &out_tok, &out_embd));
    CHECK(out == embd && vt_cache_hits(c) == 1);
    CHECK(!vt_cache_lookup(c, h1, out.data(), 4, &out_tok, &out_embd)); // buffer too small

    int32_t n_listed = 0;
    vt_cache_entry_info * list = vt_cache_list(c, &n_listed);
    CHECK(n_listed == 1 && list != nullptr && list[0].n_tokens == n_tokens);
    vt_cache_list_free(list);
    vt_cache_free(c);

    // entries survive a reopen
    c = vt_cache_create(dir.c_str(), entry_bytes * 10);
    CHECK(c != nullptr && vt_cache_count(c) == 1);
    std::fill(out.begin(), out.end(), 0.0f);
    CHECK(vt_cache_lookup(c, h1, out.data(), out.size(), &out_tok, &out_embd) && out == embd);

    // shrinking the budget evicts down to it
    CHECK(vt_cache_store(c, h2, embd.data(), n_tokens, n_embd));
    CHECK(vt_cache_store(c, h3, embd.data(), n_tokens, n_embd));
    CHECK(vt_cache_count(c) == 3);
    vt_cache_set_budget(c, entry_bytes * 2);
    CHECK(vt_cache_get_budget(c) == entry_bytes * 2);
    CHECK(vt_cache_total_bytes(c) <= entry_bytes * 2 + 4096);
    CHECK(vt_cache_count(c) < 3);

    CHECK(vt_cache_remove(c, h3) || vt_cache_count(c) >= 0);
    vt_cache_clear(c);
    CHECK(vt_cache_count(c) == 0 && vt_cache_total_bytes(c) == 0);
    vt_cache_free(c);
    rmdir(dir.c_str());

    CHECK(vt_cache_count(nullptr) == 0);
    vt_cache_free(nullptr);
}

static void test_vlm_kv_cache() {
    const std::string dir = make_temp_dir();
    CHECK(!dir.empty());
    if (dir.empty()) return;

    std::vector<uint8_t> blob(64 * 1024);
    for (size_t i = 0; i < blob.size(); i++) blob[i] = (uint8_t) (i * 31u);

    uint8_t h1[32], h2[32];
    fill_hash(h1, 7); fill_hash(h2, 90);

    vlm_kv_cache_t * c = vlm_kv_cache_create(dir.c_str(), (int64_t) blob.size() * 8);
    CHECK(c != nullptr);
    if (!c) return;

    std::vector<uint8_t> out(blob.size());
    size_t out_size = 0;
    int32_t out_tok = 0;
    CHECK(!vlm_kv_cache_lookup(c, h1, out.data(), out.size(), &out_size, &out_tok));
    CHECK(vlm_kv_cache_store(c, h1, blob.data(), blob.size(), 321));
    CHECK(vlm_kv_cache_peek(c, h1, &out_tok, &out_size) && out_tok == 321 && out_size == blob.size());
    CHECK(vlm_kv_cache_lookup(c, h1, out.data(), out.size(), &out_size, &out_tok));
    CHECK(out_size == blob.size() && out == blob && out_tok == 321);
    CHECK(vlm_kv_cache_hits(c) == 1 && vlm_kv_cache_misses(c) == 1);
    vlm_kv_cache_free(c);

    c = vlm_kv_cache_create(dir.c_str(), (int64_t) blob.size() * 8);
    CHECK(c != nullptr && vlm_kv_cache_count(c) == 1);
    CHECK(vlm_kv_cache_store(c, h2, blob.data(), blob.size(), 5));
    CHECK(vlm_kv_cache_remove(c, h1));
    CHECK(!vlm_kv_cache_peek(c, h1, &out_tok, &out_size));
    CHECK(vlm_kv_cache_count(c) == 1);
    vlm_kv_cache_clear(c);
    CHECK(vlm_kv_cache_count(c) == 0 && vlm_kv_cache_total_bytes(c) == 0);
    vlm_kv_cache_free(c);
    rmdir(dir.c_str());

    vlm_kv_cache_free(nullptr);
}

// ── llm ──────────────────────────────────────────────────────────────────────

static void test_llm(const char * model_path) {
    const char * prompt = "The capital of France is";

    ggml_engine_t * eng = ggml_engine_create(small_params());
    CHECK(eng != nullptr);
    if (!eng) return;

    CHECK(ggml_engine_load_model(eng, model_path) == GGML_ENGINE_OK);
    CHECK(ggml_engine_is_loaded(eng));
    if (!ggml_engine_is_loaded(eng)) { ggml_engine_free(eng); return; }

    const std::string info = take(ggml_engine_model_info_json(eng));
    CHECK(info.find('{') != std::string::npos && info.size() > 16);
    CHECK(ggml_engine_context_size(eng) == 2048);
    CHECK(ggml_engine_context_used(eng) == 0);

    int32_t toks[64];
    const int32_t n_tok = ggml_engine_tokenize(eng, "Hello world", toks, 64);
    CHECK(n_tok > 0 && n_tok < 16);
    CHECK(take(ggml_engine_detokenize(eng, toks, n_tok)).find("Hello world") != std::string::npos);

    ggml_engine_context_info ci = ggml_engine_context_status(eng, prompt);
    CHECK(ci.total == 2048 && ci.used == 0 && ci.remaining == 2048);
    CHECK(ci.prompt_estimate > 0 && ci.after_prompt == ci.remaining - ci.prompt_estimate);

    capture first;
    CHECK(ggml_engine_generate(eng, prompt, greedy(24), on_token, &first) == GGML_ENGINE_OK);
    CHECK(first.n_tokens > 0 && !first.text.empty());
    CHECK(take(ggml_engine_get_response(eng)) == first.text);
    ggml_engine_perf perf = ggml_engine_get_perf(eng);
    CHECK(perf.prompt_tokens > 0 && perf.generated_tokens == first.n_tokens);
    CHECK(perf.generation_tokens_per_sec > 0.0);
    const int32_t used_after_first = ggml_engine_context_used(eng);
    CHECK(used_after_first >= perf.prompt_tokens);
    CHECK(ggml_engine_context_remaining(eng) == 2048 - used_after_first);
    std::printf("[llm] greedy: %s\n", first.text.c_str());

    // greedy decoding from a cleared context must be reproducible
    capture second;
    CHECK(ggml_engine_generate(eng, prompt, greedy(24), on_token, &second) == GGML_ENGINE_OK);
    CHECK(second.text == first.text);

    capture cont;
    CHECK(ggml_engine_generate_continue(eng, " Also,", greedy(8), on_token, &cont) == GGML_ENGINE_OK);
    CHECK(ggml_engine_context_used(eng) > used_after_first);

    capture stopped;
    stopped.stop_after = 3;
    CHECK(ggml_engine_generate(eng, prompt, greedy(64), on_token, &stopped) == GGML_ENGINE_OK);
    CHECK(stopped.n_tokens <= 3);

    ggml_engine_sampling with_stop = greedy(64);
    const std::string stop_word = first.text.size() > 6 ? first.text.substr(3, 3) : "";
    if (!stop_word.empty()) {
        with_stop.stop_sequences[0]   = stop_word.c_str();
        with_stop.stop_sequence_count = 1;
        capture c;
        CHECK(ggml_engine_generate(eng, prompt, with_stop, on_token, &c) == GGML_ENGINE_OK);
        CHECK(take(ggml_engine_get_response(eng)).find(stop_word) == std::string::npos);
    }

    capture sampled;
    ggml_engine_sampling def = ggml_engine_default_sampling();
    def.n_predict = 16;
    def.seed      = 42;
    CHECK(ggml_engine_generate(eng, prompt, def, on_token, &sampled) == GGML_ENGINE_OK);
    CHECK(sampled.n_tokens > 0);

    // session round trip
    capture before_save;
    CHECK(ggml_engine_generate(eng, prompt, greedy(8), on_token, &before_save) == GGML_ENGINE_OK);
    const int32_t used_saved = ggml_engine_context_used(eng);
    char session_path[256];
    std::snprintf(session_path, sizeof(session_path), "%s.tn-session.tmp", model_path);
    const char * tmpdir = std::getenv("TMPDIR");
    if (tmpdir) std::snprintf(session_path, sizeof(session_path), "%s/tn-engine-test.session", tmpdir);
    CHECK(ggml_engine_save_session(eng, session_path));
    ggml_engine_clear_context(eng);
    CHECK(ggml_engine_context_used(eng) == 0);
    CHECK(ggml_engine_load_session(eng, session_path));
    CHECK(ggml_engine_context_used(eng) == used_saved);
    capture after_load;
    CHECK(ggml_engine_generate_continue(eng, " and", greedy(8), on_token, &after_load) == GGML_ENGINE_OK);
    std::remove(session_path);
    CHECK(!ggml_engine_load_session(eng, "/nonexistent/session.bin"));

    // sliding-window eviction keeps the context under budget during a long run
    ggml_engine_kv_policy policy = ggml_engine_default_kv_policy();
    policy.n_sink        = 8;
    policy.n_window      = 96;
    policy.evict_at_full = true;
    ggml_engine_set_kv_policy(eng, policy);
    capture long_run;
    CHECK(ggml_engine_generate(eng, prompt, greedy(256), on_token, &long_run) == GGML_ENGINE_OK);
    ggml_engine_evict_to_budget(eng);
    CHECK(ggml_engine_context_used(eng) <= 2048);
    ggml_engine_set_kv_policy(eng, ggml_engine_default_kv_policy());

    for (int mode = 0; mode <= 2; mode++) {
        ggml_engine_set_thread_mode(eng, mode);
        capture c;
        CHECK(ggml_engine_generate(eng, prompt, greedy(8), on_token, &c) == GGML_ENGINE_OK);
        CHECK(c.n_tokens > 0);
    }
    ggml_engine_set_thread_mode(eng, 1);

    ggml_engine_unload_model(eng);
    CHECK(!ggml_engine_is_loaded(eng));
    CHECK(ggml_engine_generate(eng, prompt, greedy(4), nullptr, nullptr) == GGML_ENGINE_ERROR_NO_MODEL);

    // fd load (the Android SAF path) must behave exactly like a path load
    const int fd = open(model_path, O_RDONLY);
    CHECK(fd >= 0);
    if (fd >= 0) {
        CHECK(ggml_engine_load_model_from_fd(eng, fd) == GGML_ENGINE_OK);
        close(fd); // the engine keeps its own dup
        CHECK(ggml_engine_is_loaded(eng));
        capture from_fd;
        CHECK(ggml_engine_generate(eng, prompt, greedy(24), on_token, &from_fd) == GGML_ENGINE_OK);
        CHECK(from_fd.text == first.text);
    }

    // reload over a loaded model
    CHECK(ggml_engine_load_model(eng, model_path) == GGML_ENGINE_OK);
    CHECK(ggml_engine_context_used(eng) == 0);
    ggml_engine_free(eng);
}

// ── rag ──────────────────────────────────────────────────────────────────────

static float cosine(const float * a, const float * b, int n) {
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < n; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    return (float) (dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12));
}

static std::string top_doc(rag_engine_t * rag, const char * query, const char * prefix = nullptr) {
    int32_t n = 0;
    rag_result * res = prefix ? rag_engine_query_filtered(rag, query, prefix, &n) : rag_engine_query(rag, query, &n);
    std::string id = (res && n > 0 && res[0].doc_id) ? res[0].doc_id : "";
    if (res) rag_engine_free_results(res, n);
    return id;
}

static void test_rag_with(rag_engine_t * rag) {
    const char * doc_paris = "Paris is the capital and largest city of France. The Eiffel Tower stands on the Champ de Mars "
                             "beside the river Seine and is the most visited monument in the country.";
    const char * doc_rust  = "Rust is a systems programming language focused on memory safety. Its borrow checker rejects data "
                             "races at compile time, and cargo is its package manager and build tool.";
    const char * doc_bread = "To bake sourdough bread, feed the starter, mix flour, water and salt, let the dough ferment "
                             "overnight, shape the loaf and bake it in a hot dutch oven until the crust is dark.";

    int32_t n_embd = 0;
    float * e_cat = rag_engine_encode(rag, "A cat is sleeping on the sofa.", true, &n_embd);
    CHECK(e_cat != nullptr && n_embd > 0);
    if (!e_cat) return;
    double norm = 0;
    for (int i = 0; i < n_embd; i++) norm += e_cat[i] * e_cat[i];
    CHECK(std::fabs(std::sqrt(norm) - 1.0) < 1e-2);

    int32_t n2 = 0, n3 = 0;
    float * e_kitten = rag_engine_encode(rag, "A kitten naps on the couch.", true, &n2);
    float * e_tax    = rag_engine_encode(rag, "Quarterly corporate tax filings are due in April.", true, &n3);
    CHECK(e_kitten && e_tax && n2 == n_embd && n3 == n_embd);
    if (e_kitten && e_tax) {
        const float near = cosine(e_cat, e_kitten, n_embd);
        const float far  = cosine(e_cat, e_tax, n_embd);
        std::printf("[rag] n_embd=%d cos(related)=%.3f cos(unrelated)=%.3f\n", n_embd, near, far);
        CHECK(near > far);
    }
    rag_engine_free_floats(e_cat);
    rag_engine_free_floats(e_kitten);
    rag_engine_free_floats(e_tax);

    CHECK(rag_engine_add_document(rag, doc_paris, "geo:paris") > 0);
    CHECK(rag_engine_add_document(rag, doc_rust, "code:rust") > 0);
    CHECK(rag_engine_add_document(rag, doc_bread, "food:bread") > 0);
    CHECK(rag_engine_document_count(rag) == 3);
    CHECK(rag_engine_chunk_count(rag) >= 3);

    CHECK(top_doc(rag, "Which city is the capital of France?") == "geo:paris");
    CHECK(top_doc(rag, "How does the borrow checker prevent data races?") == "code:rust");
    CHECK(top_doc(rag, "How do I bake a sourdough loaf?") == "food:bread");
    CHECK(top_doc(rag, "Which city is the capital of France?", "code:") == "code:rust");

    // chunk text is detokenized, so uncased embedding models return it lowercased
    char * prompt = rag_engine_build_prompt(rag, "Which city is the capital of France?", "Answer briefly.");
    std::string prompt_lower = prompt ? prompt : "";
    for (char & ch : prompt_lower) ch = (char) std::tolower((unsigned char) ch);
    CHECK(prompt_lower.find("paris") != std::string::npos);
    CHECK(prompt_lower.find("answer briefly.") != std::string::npos);
    rag_engine_free_string(prompt);

    char * info = rag_engine_info_json(rag);
    CHECK(info != nullptr && std::strchr(info, '{') != nullptr);
    rag_engine_free_string(info);

    int32_t index_size = 0;
    uint8_t * index = rag_engine_export_index(rag, &index_size);
    CHECK(index != nullptr && index_size > 0);

    CHECK(rag_engine_remove_document(rag, "geo:paris") >= 0);
    CHECK(rag_engine_document_count(rag) == 2);
    CHECK(top_doc(rag, "Which city is the capital of France?") != "geo:paris");

    rag_engine_clear(rag);
    CHECK(rag_engine_document_count(rag) == 0 && rag_engine_chunk_count(rag) == 0);

    if (index) {
        CHECK(rag_engine_import_index(rag, index, index_size) >= 0);
        CHECK(rag_engine_document_count(rag) == 3);
        CHECK(top_doc(rag, "Which city is the capital of France?") == "geo:paris");
        CHECK(rag_engine_import_index(rag, index, index_size / 2) < 0);
        rag_engine_free_buffer(index);
    }
    rag_engine_clear(rag);
}

static void test_rag(const char * model_path) {
    rag_engine_t * rag = rag_engine_create(rag_engine_default_params());
    CHECK(rag != nullptr);
    if (!rag) return;

    CHECK(rag_engine_load_model(rag, model_path) == 0);
    CHECK(rag_engine_is_loaded(rag));
    if (rag_engine_is_loaded(rag)) test_rag_with(rag);

    const int fd = open(model_path, O_RDONLY);
    CHECK(fd >= 0);
    if (fd >= 0) {
        CHECK(rag_engine_load_model_from_fd(rag, fd) == 0);
        close(fd);
        CHECK(rag_engine_is_loaded(rag));
        if (rag_engine_is_loaded(rag)) {
            CHECK(rag_engine_add_document(rag, "Mount Everest is the highest mountain on Earth.", "geo:everest") > 0);
            CHECK(top_doc(rag, "What is the tallest mountain?") == "geo:everest");
        }
    }
    rag_engine_free(rag);
}

// ── vlm ──────────────────────────────────────────────────────────────────────

static void test_vlm(const char * model_path, const char * mmproj_path, const char * image_path) {
    ggml_engine_params p = ggml_engine_default_params();
    p.n_ctx = 4096;
    ggml_engine_t * eng = ggml_engine_create(p);
    CHECK(eng != nullptr);
    if (!eng) return;
    CHECK(ggml_engine_load_model(eng, model_path) == GGML_ENGINE_OK);

    ggml_engine_vlm_t * vlm = ggml_engine_vlm_load(eng, mmproj_path, ggml_engine_vlm_default_params());
    CHECK(vlm != nullptr && ggml_engine_vlm_is_loaded(vlm));
    if (!vlm) { ggml_engine_free(eng); return; }
    CHECK(ggml_engine_vlm_supports_vision(vlm));
    CHECK(take(ggml_engine_vlm_info_json(vlm)).find("supports_vision") != std::string::npos);

    std::vector<unsigned char> bytes;
    CHECK(read_file(image_path, bytes));
    ggml_engine_image img{};
    img.data = bytes.data();
    img.size = bytes.size();

    const int32_t n_image_tokens = ggml_engine_vlm_encode_image(vlm, &img);
    CHECK(n_image_tokens > 0);

    // The engine takes an already-templated prompt. Try the bare form first, then
    // ChatML, since chat-tuned models answer a bare prompt with an immediate EOS.
    const std::string question = std::string(ggml_engine_vlm_default_marker()) + "\nDescribe this image in one sentence.";
    const std::string chatml   = "<|im_start|>user\n" + question + "<|im_end|>\n<|im_start|>assistant\n";
    std::string prompt = question;
    capture out;
    CHECK(ggml_engine_vlm_generate(eng, vlm, prompt.c_str(), &img, 1, greedy(32), on_token, &out) == GGML_ENGINE_OK);
    if (out.n_tokens == 0) {
        prompt = chatml;
        CHECK(ggml_engine_vlm_generate(eng, vlm, prompt.c_str(), &img, 1, greedy(32), on_token, &out) == GGML_ENGINE_OK);
    }
    CHECK(out.n_tokens > 0 && !out.text.empty());
    ggml_engine_perf perf = ggml_engine_get_perf(eng);
    CHECK(perf.vlm_image_tokens > 0 && perf.vlm_encode_ms > 0.0);
    std::printf("[vlm] image_tokens=%d encode=%.0fms: %s\n", perf.vlm_image_tokens, perf.vlm_encode_ms, out.text.c_str());

    // text-only turn through the same projector
    capture text_only;
    CHECK(ggml_engine_vlm_generate(eng, vlm, "Say hello.", nullptr, 0, greedy(8), on_token, &text_only) == GGML_ENGINE_OK);

    // garbage bytes must fail cleanly, not crash
    const unsigned char junk[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    ggml_engine_image bad{};
    bad.data = junk;
    bad.size = sizeof(junk);
    CHECK(ggml_engine_vlm_generate(eng, vlm, prompt.c_str(), &bad, 1, greedy(4), nullptr, nullptr) == GGML_ENGINE_ERROR_VLM_ENCODE);
    CHECK(ggml_engine_vlm_encode_image(vlm, &bad) < 0);

    ggml_engine_vlm_free(vlm);
    ggml_engine_free(eng);
}

int main(int argc, char ** argv) {
    tn_engine_set_log_level(TN_ENGINE_LOG_WARN);
    const std::string suite = argc >= 2 ? argv[1] : "";

    if (suite == "unit" && argc == 2) {
        test_unit();
        test_thread_and_power();
        test_vt_cache();
        test_vlm_kv_cache();
    } else if (suite == "llm" && argc == 3) {
        test_llm(argv[2]);
    } else if (suite == "rag" && argc == 3) {
        test_rag(argv[2]);
    } else if (suite == "vlm" && argc == 5) {
        test_vlm(argv[2], argv[3], argv[4]);
    } else {
        std::fprintf(stderr,
            "usage:\n  %s unit\n  %s llm <model.gguf>\n  %s rag <embedding.gguf>\n  %s vlm <model.gguf> <mmproj.gguf> <image>\n",
            argv[0], argv[0], argv[0], argv[0]);
        return 2;
    }

    std::printf("%s: %d passed, %d failed\n", suite.c_str(), g_passed, g_failed);
    return g_failed;
}
