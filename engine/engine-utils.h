#pragma once

#include <cstdio>
#include <cstring>
#include <cstdlib>

#if !defined(_WIN32)
#include <unistd.h>
#endif

#ifdef __cplusplus
#include <initializer_list>
#include <string>

#include "llama.h"

// Duplicate a std::string to a malloc'd C string. Caller must free().
static inline char * strdup_alloc(const std::string & s) {
    char * p = (char *)malloc(s.size() + 1);
    if (p) memcpy(p, s.c_str(), s.size() + 1);
    return p;
}

static inline void tn_batch_clear(llama_batch & batch) {
    batch.n_tokens = 0;
}

// The batch must have been created by llama_batch_init with room for one more token.
static inline void tn_batch_add(llama_batch & batch, llama_token id, llama_pos pos,
                                std::initializer_list<llama_seq_id> seq_ids, bool logits) {
    const int32_t i = batch.n_tokens;
    batch.token[i]    = id;
    batch.pos[i]      = pos;
    batch.n_seq_id[i] = (int32_t) seq_ids.size();
    int32_t k = 0;
    for (llama_seq_id s : seq_ids) {
        batch.seq_id[i][k++] = s;
    }
    batch.logits[i] = logits;
    batch.n_tokens++;
}

// Open a caller-owned fd for model loading. Android SAF hands out fds whose
// /proc/self/fd/N path cannot be re-opened, so the fd is dup'ed and wrapped
// instead. The caller keeps ownership of `fd`; fclose() the result.
static inline FILE * tn_fdopen_dup(int fd) {
#if defined(_WIN32)
    (void) fd;
    return nullptr;
#else
    if (fd < 0) return nullptr;
    const int dup_fd = dup(fd);
    if (dup_fd < 0) return nullptr;
    if (lseek(dup_fd, 0, SEEK_SET) < 0) {
        close(dup_fd);
        return nullptr;
    }
    FILE * f = fdopen(dup_fd, "rb");
    if (!f) close(dup_fd);
    return f;
#endif
}

static inline llama_load_mode tn_load_mode(bool use_mmap, bool use_mlock) {
    if (use_mmap && use_mlock) return LLAMA_LOAD_MODE_MMAP_MLOCK;
    if (use_mmap)              return LLAMA_LOAD_MODE_MMAP;
    if (use_mlock)             return LLAMA_LOAD_MODE_MLOCK;
    return LLAMA_LOAD_MODE_NONE;
}

#endif
