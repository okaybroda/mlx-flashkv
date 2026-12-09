#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MfkEngineStats {
    uint64_t block_bytes;
    uint64_t cache_slots;
    uint64_t live_cache_entries;
    uint64_t writeback_pinned_slots;
    uint64_t allocated_blocks;
    uint64_t capacity_blocks;
    uint64_t max_capacity_blocks;
    uint64_t file_bytes;
    uint64_t max_bytes;
    uint64_t peak_rss_bytes;
    uint64_t total_hits;
    uint64_t total_misses;
    uint64_t total_writes;
} MfkEngineStats;

void* mfk_engine_open(const char* path, uint32_t block_bytes, uint32_t cache_slots, uint64_t max_disk_bytes);
void* mfk_engine_open_external_pool(
    const char* path,
    uint32_t block_bytes,
    uint32_t cache_slots,
    uint64_t max_disk_bytes,
    uint8_t* external_ptr,
    size_t external_bytes);
void mfk_engine_close(void* engine);

uint8_t* mfk_engine_pool_ptr(const void* engine);
size_t mfk_engine_pool_bytes(const void* engine);
uint32_t mfk_engine_block_bytes(const void* engine);
uint32_t mfk_engine_cache_slots(const void* engine);

int32_t mfk_engine_alloc_blocks(void* engine, uint32_t count, uint64_t* out_block_ids);
int32_t mfk_engine_free_blocks(void* engine, const uint64_t* block_ids, uint32_t count);

int32_t mfk_engine_plan_and_submit_reads(
    void* engine,
    const uint64_t* block_ids,
    uint32_t count,
    uint32_t* out_slots,
    uint32_t* out_hits,
    uint32_t* out_misses);
int32_t mfk_engine_finish_reads(void* engine);

int32_t mfk_engine_fetch_qsa_blocks(
    void* engine,
    const uint64_t* unique_global_ids,
    uint32_t unique_page_count,
    const uint32_t* block_page_idx,
    const uint8_t* block_halves,
    uint32_t qsa_block_count,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint8_t* dst_k,
    uint8_t* dst_v,
    uint32_t* out_hits,
    uint32_t* out_misses);

int32_t mfk_engine_fetch_pages_kv(
    void* engine,
    const uint64_t* global_ids,
    uint32_t page_count,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint8_t* dst_k,
    uint8_t* dst_v,
    uint32_t* out_hits,
    uint32_t* out_misses);

int32_t mfk_engine_plan_and_read_qsa_slots(
    void* engine,
    const uint64_t* unique_global_ids,
    uint32_t unique_page_count,
    const uint32_t* block_page_idx,
    uint32_t qsa_block_count,
    uint32_t* out_block_slots,
    uint32_t* out_hits,
    uint32_t* out_misses);

int32_t mfk_engine_plan_and_read_page_slots(
    void* engine,
    const uint64_t* global_ids,
    uint32_t page_count,
    uint32_t* out_page_slots,
    uint32_t* out_hits,
    uint32_t* out_misses);

int32_t mfk_engine_plan_and_read_qsa_raw(
    void* engine,
    const int32_t* raw_qsa_ids,
    uint32_t raw_count,
    const uint64_t* layer_ssd_pages,
    uint32_t ssd_page_count,
    uint32_t qsa_per_page,
    uint32_t* out_slots,
    uint32_t* out_sub_idx,
    uint32_t* out_page_idx,
    uint32_t* out_valid_count,
    uint32_t* out_hits,
    uint32_t* out_misses);

int32_t mfk_engine_prefetch_blocks(
    void* engine,
    const uint64_t* global_ids,
    uint32_t count,
    uint32_t* out_submitted);

int32_t mfk_engine_attach_block_to_slot(
    void* engine,
    uint32_t* b2s_ptr,
    uint32_t b2s_len);

int32_t mfk_engine_ensure_qsa_resident(
    void* engine,
    const int32_t* raw_qsa_ids,
    uint32_t raw_count,
    const uint64_t* layer_ssd_pages,
    uint32_t ssd_page_count,
    uint32_t qsa_per_page,
    uint32_t* out_hits,
    uint32_t* out_misses);

int32_t mfk_engine_submit_writes(
    void* engine,
    const uint64_t* block_ids,
    const uint32_t* slots,
    uint32_t count);
int32_t mfk_engine_is_write_done(const void* engine);
int32_t mfk_engine_finish_writes(void* engine);
int32_t mfk_engine_write_blocks_from_ptr(
    void* engine,
    const uint64_t* block_ids,
    const uint8_t* src_ptr,
    uint32_t count);

int32_t mfk_engine_write_blocks_warm(
    void* engine,
    const uint64_t* block_ids,
    const uint8_t* src_ptr,
    uint32_t count,
    uint32_t* out_slots);

uint64_t mfk_engine_eviction_count(const void* engine);

int32_t mfk_engine_prefetch_qsa_raw(
    void* engine,
    const int32_t* raw_qsa_ids,
    uint32_t raw_count,
    const uint64_t* layer_ssd_pages,
    uint32_t ssd_page_count,
    uint32_t qsa_per_page,
    uint32_t* out_submitted);

int32_t mfk_engine_checkpoint(void* engine, int32_t full_fsync);
int32_t mfk_engine_stats(const void* engine, MfkEngineStats* out_stats);

#ifdef __cplusplus
}
#endif
