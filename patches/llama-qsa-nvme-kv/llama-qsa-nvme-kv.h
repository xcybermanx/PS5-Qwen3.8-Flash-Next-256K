#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct llama_qsa_nvme_config {
    uint32_t    n_qsa_layers     = 12;
    uint32_t    kpool            = 4;
    uint32_t    k_row_bytes      = 544;
    uint32_t    v_row_bytes      = 288;
    uint32_t    gpu_block_slots  = 2048;   // 2048 blocks * 4 tokens = 8192 rows/layer
    uint32_t    max_cells        = 262144; // kv_size
    uint32_t    io_threads       = 4;
    bool        unlink_on_close  = true;   // remove backing file on destruction
    std::string store_path;
};

struct alignas(64) llama_qsa_block_header {
    uint32_t magic;
    uint16_t version;
    uint16_t layer_id;
    uint32_t block_id;
    uint32_t valid_mask;
    uint64_t seq_gen;
    uint32_t k_bytes;
    uint32_t v_bytes;
    uint32_t payload_crc;
    uint32_t header_crc;
    uint8_t  reserved[24];
};
static_assert(sizeof(llama_qsa_block_header) == 64, "Sector header must be 64 bytes");

class llama_qsa_nvme_kv {
public:
    explicit llama_qsa_nvme_kv(const llama_qsa_nvme_config & cfg);
    ~llama_qsa_nvme_kv();

    llama_qsa_nvme_kv(const llama_qsa_nvme_kv &) = delete;
    llama_qsa_nvme_kv & operator=(const llama_qsa_nvme_kv &) = delete;

    // Ingest new tokens (staged by ggml_backend_sched into cached CPU memory), resolve selected
    // cells via write-back LRU + parallel pread, pack unique rows directly into compact GPU
    // HOST_COHERENT pointers, and populate F16 attention mask [u_view, n_tokens].
    // Returns true on success; fail-closed on CRC/IO/overflow.
    bool stage_and_compact(
        uint32_t        qsa_layer_idx,
        uint32_t        n_tokens,
        const int64_t * k_idxs,          // [n_tokens] logical cell indices
        const uint8_t * scratch_k,       // [n_tokens, k_row_bytes]
        const uint8_t * scratch_v,       // [n_tokens, v_row_bytes]
        const int32_t * top_k,           // [n_top, n_tokens]
        size_t          top_k_nb1,
        const uint8_t * top_score,       // F32 [1, n_top, n_tokens]
        size_t          top_score_nb1,
        size_t          top_score_nb2,
        uint32_t        n_top,
        const int32_t * pool_idxs,       // [kpool, n_pool]
        size_t          pool_idxs_nb1,
        uint32_t        n_pool,
        const int32_t * tail_idxs,       // [n_extra, n_tokens]
        size_t          tail_idxs_nb1,
        uint32_t        n_extra,
        uint32_t        n_kv,
        uint32_t        u_view,          // number of columns in mask_fa
        uint32_t        compact_cap,     // max rows in compact_k / compact_v
        uint8_t *       compact_k,       // destination Direct Pool host_ptr
        uint8_t *       compact_v,       // destination Direct Pool host_ptr
        uint16_t *      mask_fa,         // destination F16 [u_view, n_tokens]
        size_t          mask_fa_nb1);

    void invalidate_all();
    void invalidate_cell(uint32_t cell_id);
    void invalidate_cells(const std::vector<uint32_t> & cells);
    void invalidate_cells_from(uint32_t first_cell);
    void log_stats(const char * tag) const;

    size_t   lru_bytes_total() const;
    uint32_t max_blocks_per_layer() const { return max_blocks_; }
    uint64_t crc_errors() const;
    uint64_t nvme_writes() const;
    uint64_t nvme_reads() const;

private:
    struct Impl;
    Impl * impl_ = nullptr;
    llama_qsa_nvme_config cfg_;
    uint32_t max_blocks_ = 0;
};
