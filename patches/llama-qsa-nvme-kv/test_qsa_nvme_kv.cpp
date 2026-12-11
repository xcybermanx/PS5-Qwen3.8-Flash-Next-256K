#include "qsa_nvme_kv.hpp"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <numeric>
#include <random>
#include <unistd.h>
#include <vector>

using namespace ps5lm::ctx;

namespace {

// Encodes deterministic synthetic F32 values inside row bytes (for CPU sparse attention parity)
void fill_token_kv(uint32_t token_id, uint32_t salt, uint32_t k_row_bytes, uint32_t v_row_bytes,
                   uint8_t * k_out, uint8_t * v_out) {
    float * kf = reinterpret_cast<float *>(k_out);
    float * vf = reinterpret_cast<float *>(v_out);
    const size_t nk = k_row_bytes / sizeof(float);
    const size_t nv = v_row_bytes / sizeof(float);
    for (size_t i = 0; i < nk; ++i) {
        kf[i] = std::sin(0.013f * static_cast<float>(token_id + 1u) + 0.17f * static_cast<float>(i + salt));
    }
    for (size_t i = 0; i < nv; ++i) {
        vf[i] = std::cos(0.019f * static_cast<float>(token_id + 1u) + 0.11f * static_cast<float>(i + salt));
    }
}

void compute_sparse_attention_from_rows(
        const uint8_t * k_base, const uint8_t * v_base,
        uint32_t k_row_bytes, uint32_t v_row_bytes,
        const int32_t * rows, uint32_t n_active,
        const std::vector<float> & query, std::vector<float> & out) {
    const size_t nk = k_row_bytes / sizeof(float);
    const size_t nv = v_row_bytes / sizeof(float);
    std::vector<float> scores(n_active, 0.0f);
    float max_s = -1e30f;
    for (uint32_t r = 0; r < n_active; ++r) {
        const float * kr = reinterpret_cast<const float *>(k_base + static_cast<size_t>(rows[r]) * k_row_bytes);
        float dot = 0.0f;
        for (size_t i = 0; i < nk; ++i) dot += query[i] * kr[i];
        scores[r] = dot / std::sqrt(static_cast<float>(nk));
        if (scores[r] > max_s) max_s = scores[r];
    }
    double sum_e = 0.0;
    for (uint32_t r = 0; r < n_active; ++r) {
        scores[r] = std::exp(scores[r] - max_s);
        sum_e += scores[r];
    }
    out.assign(nv, 0.0f);
    for (uint32_t r = 0; r < n_active; ++r) {
        const float w = static_cast<float>(scores[r] / sum_e);
        const float * vr = reinterpret_cast<const float *>(v_base + static_cast<size_t>(rows[r]) * v_row_bytes);
        for (size_t i = 0; i < nv; ++i) out[i] += w * vr[i];
    }
}

} // namespace

int main() {
    const std::string path = "/tmp/test_qsa_nvme_kv_store.bin";
    ::unlink(path.c_str());

    // TEST 1: Geometry & Alignment Check (Qwen3.8 12-layer exact defaults)
    {
        QsaNvmeConfig cfg;
        cfg.store_path = path;
        QsaNvmeKvEngine eng(cfg);
        assert(eng.gpu_lru_bytes_total() == size_t(12) * 2048 * 4 * (544 + 288)); // 81,788,928 B = 78.00 MiB
        assert(eng.warm_ram_bytes_total() == 0);
        for (uint32_t l = 0; l < cfg.n_qsa_layers; ++l) {
            assert((reinterpret_cast<uintptr_t>(eng.gpu_k_slab(l)) & 15u) == 0);
            assert((reinterpret_cast<uintptr_t>(eng.gpu_v_slab(l)) & 15u) == 0);
        }
        std::printf("[PASS] Test 1: Qwen3.8 geometry (78.00 MiB GPU-LRU, 0 MiB Warm RAM, 16 B aligned)\n");
    }

    // TEST 2 & 4: Prefill chunk boundaries (partial tails + completion) + CPU sparse attention parity
    {
        QsaNvmeConfig cfg;
        cfg.n_qsa_layers = 2;
        cfg.gpu_block_slots = 8; // 32 token slots -> forces evictions easily
        cfg.max_blocks_per_layer = 256;
        cfg.store_path = path;
        QsaNvmeKvEngine eng(cfg);

        const uint32_t total_tok = 99; // 24 full blocks + 3-token partial tail
        std::vector<uint8_t> ref_k(total_tok * cfg.k_row_bytes);
        std::vector<uint8_t> ref_v(total_tok * cfg.v_row_bytes);
        for (uint32_t t = 0; t < total_tok; ++t) {
            fill_token_kv(t, 7, cfg.k_row_bytes, cfg.v_row_bytes,
                          ref_k.data() + t * cfg.k_row_bytes,
                          ref_v.data() + t * cfg.v_row_bytes);
        }

        // Chunk boundaries that split right across block boundaries: 7, 13, 19, 60
        uint32_t chunks[] = {7, 13, 19, 60};
        uint32_t pos = 0;
        for (uint32_t ch : chunks) {
            assert(eng.prefill_write(0, pos, ch,
                                     ref_k.data() + pos * cfg.k_row_bytes,
                                     ref_v.data() + pos * cfg.v_row_bytes) == NvmeStatus::Ok);
            pos += ch;
        }
        assert(pos == total_tok);

        // Append 1 token via decode_step_and_plan at pos=99 (completing block 24!)
        std::vector<uint8_t> tok99_k(cfg.k_row_bytes), tok99_v(cfg.v_row_bytes);
        fill_token_kv(99, 7, cfg.k_row_bytes, cfg.v_row_bytes, tok99_k.data(), tok99_v.data());
        ref_k.insert(ref_k.end(), tok99_k.begin(), tok99_k.end());
        ref_v.insert(ref_v.end(), tok99_v.begin(), tok99_v.end());

        // Select duplicate blocks + early block 0 + middle block 12 + new tail block 24 + out-of-range block
        std::vector<uint32_t> sel = {24, 0, 12, 0, 24, 5, 250};
        DecodePlanResult plan;
        assert(eng.decode_step_and_plan(0, 99, tok99_k.data(), tok99_v.data(), sel, 100, plan) == NvmeStatus::Ok);
        assert(plan.n_active_rows == 16); // 4 unique valid blocks {0, 5, 12, 24} * 4 tokens = 16
        assert(plan.n_nvme_reads == 4);

        // Compute exact reference sparse attention on ref_k/ref_v over tokens in {0, 5, 12, 24}
        std::vector<int32_t> ref_rows;
        for (uint32_t b : {0u, 5u, 12u, 24u}) {
            for (uint32_t lane = 0; lane < 4; ++lane) ref_rows.push_back(static_cast<int32_t>(b * 4 + lane));
        }
        std::vector<float> q(cfg.k_row_bytes / sizeof(float), 0.125f);
        std::vector<float> out_ref, out_gpu;
        compute_sparse_attention_from_rows(ref_k.data(), ref_v.data(), cfg.k_row_bytes, cfg.v_row_bytes,
                                           ref_rows.data(), 16, q, out_ref);
        compute_sparse_attention_from_rows(eng.gpu_k_slab(0), eng.gpu_v_slab(0), cfg.k_row_bytes, cfg.v_row_bytes,
                                           plan.plan_rows.data(), plan.n_active_rows, q, out_gpu);
        float max_diff = 0.0f;
        for (size_t i = 0; i < out_ref.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(out_ref[i] - out_gpu[i]));
        }
        assert(max_diff < 1e-6f);
        std::printf("[PASS] Test 2 & 4: Prefill chunk boundaries + CPU sparse attention parity (max_diff=%.2e)\n", max_diff);
    }

    // TEST 3 & 9 & 10: 256K block addressing (block 0..65535), CLOCK wrap eviction + reinsertion, Warm ring & Prefetch
    {
        for (uint32_t warm_sz : {0u, 16u}) {
            QsaNvmeConfig cfg;
            cfg.n_qsa_layers = 1;
            cfg.gpu_block_slots = 4; // Force constant eviction & reinsertion
            cfg.warm_ram_blocks = warm_sz;
            cfg.max_blocks_per_layer = 65536;
            cfg.store_path = path;
            QsaNvmeKvEngine eng(cfg);

            std::vector<uint8_t> bk(cfg.k_row_bytes * 4), bv(cfg.v_row_bytes * 4);
            // Write early definition block 0 (~0K) and far-end block 65000 (~260K)
            for (uint32_t b : {0u, 1u, 2u, 3u, 4u, 5u, 65000u}) {
                for (uint32_t l = 0; l < 4; ++l) {
                    fill_token_kv(b * 4 + l, 11, cfg.k_row_bytes, cfg.v_row_bytes,
                                  bk.data() + l * cfg.k_row_bytes, bv.data() + l * cfg.v_row_bytes);
                }
                assert(eng.prefill_write(0, b * 4, 4, bk.data(), bv.data()) == NvmeStatus::Ok);
            }

            // Lookahead prefetch block 0 before decode step
            eng.submit_lookahead_prefetch(0, {0u});
            eng.drain_prefetch();

            std::vector<uint8_t> dk(cfg.k_row_bytes), dv(cfg.v_row_bytes);
            fill_token_kv(260004, 11, cfg.k_row_bytes, cfg.v_row_bytes, dk.data(), dv.data());
            DecodePlanResult p1;
            // Include active tail block 65001 alongside top-k blocks {0, 65000} (mirrors QSA tail_idxs)
            assert(eng.decode_step_and_plan(0, 260004, dk.data(), dv.data(), {0u, 65000u, 65001u}, 260005, p1) == NvmeStatus::Ok);
            assert(p1.n_active_rows == 9); // block 0 (4) + block 65000 (4) + partial block 65001 (1)
            assert(p1.n_prefetch_hits == 1);
            if (warm_sz > 0) assert(p1.n_warm_hits >= 1);

            // Clobber LRU slots with blocks 1..5 to force eviction of 0 & 65000, then reinsert block 0 & 65000
            DecodePlanResult p2;
            assert(eng.decode_step_and_plan(0, 260005, dk.data(), dv.data(), {1u, 2u, 3u, 4u}, 260006, p2) == NvmeStatus::Ok);
            DecodePlanResult p3;
            assert(eng.decode_step_and_plan(0, 260006, dk.data(), dv.data(), {0u, 65000u, 65001u}, 260007, p3) == NvmeStatus::Ok);
            assert(p3.n_active_rows == 11); // block 0 (4) + 65000 (4) + 65001 (3)
            assert(eng.layer_stats(0).evictions >= 2);
        }
        std::printf("[PASS] Test 3, 9 & 10: 256K addressing (blk 0 & 65000), CLOCK wrap eviction/reinsertion, Warm Ring, No-MTP Prefetch\n");
    }

    // TEST 5 & 6: Sequence truncation, clear, stale generation protection, and cancellation mid-prefill
    {
        QsaNvmeConfig cfg;
        cfg.n_qsa_layers = 2;
        cfg.gpu_block_slots = 16;
        cfg.max_blocks_per_layer = 64;
        cfg.store_path = path;
        QsaNvmeKvEngine eng(cfg);

        std::vector<uint8_t> k(20 * cfg.k_row_bytes, 0x11), v(20 * cfg.v_row_bytes, 0x22);
        assert(eng.prefill_write(0, 0, 20, k.data(), v.data()) == NvmeStatus::Ok);

        // Truncate to 6 tokens: block 0 stays 4 tokens, block 1 keeps 2 tokens (mask=0x3), blocks 2..4 invalidated
        eng.truncate_seq(6);
        std::vector<uint8_t> rk(4 * cfg.k_row_bytes), rv(4 * cfg.v_row_bytes);
        uint32_t vmask = 0;
        assert(eng.read_block_verified(0, 1, rk.data(), rv.data(), vmask) == NvmeStatus::Ok);
        assert(vmask == 0x3u);
        assert(eng.read_block_verified(0, 2, rk.data(), rv.data(), vmask) == NvmeStatus::StaleGeneration);

        // Cancel mid-prefill
        std::atomic<bool> cancel{true};
        assert(eng.prefill_write(1, 0, 16, k.data(), v.data(), &cancel) == NvmeStatus::Canceled);
        assert(eng.read_block_verified(1, 0, rk.data(), rv.data(), vmask) == NvmeStatus::StaleGeneration);

        eng.clear();
        assert(eng.read_block_verified(0, 0, rk.data(), rv.data(), vmask) == NvmeStatus::StaleGeneration);
        std::printf("[PASS] Test 5 & 6: Truncate, clear, stale-generation invalidation, and clean cancellation\n");
    }

    // TEST 8: Fault injection — CRC corruption, wrong header, and short read must fail closed
    {
        QsaNvmeConfig cfg;
        cfg.n_qsa_layers = 1;
        cfg.gpu_block_slots = 8;
        cfg.max_blocks_per_layer = 32;
        cfg.store_path = path;
        QsaNvmeKvEngine eng(cfg);

        std::vector<uint8_t> k(16 * cfg.k_row_bytes, 0x5A), v(16 * cfg.v_row_bytes, 0xA5);
        assert(eng.prefill_write(0, 0, 16, k.data(), v.data()) == NvmeStatus::Ok);

        // Flip 1 byte in block 1 payload directly on disk
        int raw_fd = ::open(path.c_str(), O_RDWR);
        assert(raw_fd >= 0);
        uint8_t byte = 0;
        const off_t flip_off = static_cast<off_t>(1u * kQsaSectorBytes + sizeof(QsaBlockSectorHeader) + 17);
        assert(::pread(raw_fd, &byte, 1, flip_off) == 1);
        byte ^= 0x01u;
        assert(::pwrite(raw_fd, &byte, 1, flip_off) == 1);

        std::vector<uint8_t> dk(cfg.k_row_bytes, 0), dv(cfg.v_row_bytes, 0);
        DecodePlanResult plan;
        assert(eng.decode_step_and_plan(0, 16, dk.data(), dv.data(), {1u}, 17, plan) == NvmeStatus::CorruptCrc);

        // Corrupt block 2 layer_id in header
        uint16_t bad_layer = 99;
        assert(::pwrite(raw_fd, &bad_layer, sizeof(bad_layer), static_cast<off_t>(2u * kQsaSectorBytes + offsetof(QsaBlockSectorHeader, layer_id))) == 2);
        assert(eng.decode_step_and_plan(0, 16, dk.data(), dv.data(), {2u}, 17, plan) == NvmeStatus::CorruptCrc); // caught by header_crc first

        // Truncate backing file to trigger ShortRead
        assert(::ftruncate(raw_fd, 128) == 0);
        ::close(raw_fd);
        assert(eng.decode_step_and_plan(0, 16, dk.data(), dv.data(), {3u}, 17, plan) == NvmeStatus::ShortRead);
        std::printf("[PASS] Test 8: Fault injection (CRC bit-flip, tampered header, short read all fail closed)\n");
    }

    // TEST 11: Full 12-layer parallel pread decode stress & NVMe read-traffic telemetry
    {
        QsaNvmeConfig cfg; // Full 12 QSA layers, 2048 slots/layer, 4 I/O threads
        cfg.max_blocks_per_layer = 1024;
        cfg.store_path = path;
        QsaNvmeKvEngine eng(cfg);

        std::vector<uint8_t> chunk_k(128 * cfg.k_row_bytes), chunk_v(128 * cfg.v_row_bytes);
        for (uint32_t t = 0; t < 128; ++t) {
            fill_token_kv(t, 3, cfg.k_row_bytes, cfg.v_row_bytes,
                          chunk_k.data() + t * cfg.k_row_bytes, chunk_v.data() + t * cfg.v_row_bytes);
        }
        std::vector<uint32_t> sel(32);
        std::iota(sel.begin(), sel.end(), 0u);
        std::vector<uint8_t> dk(cfg.k_row_bytes, 1), dv(cfg.v_row_bytes, 2);

        for (uint32_t l = 0; l < cfg.n_qsa_layers; ++l) {
            assert(eng.prefill_write(l, 0, 128, chunk_k.data(), chunk_v.data()) == NvmeStatus::Ok);
            // Reset GPU-LRU to force parallel pread pool to read all 32 blocks per layer
            eng.reset_layer_lru(l);
            DecodePlanResult p;
            assert(eng.decode_step_and_plan(l, 128, dk.data(), dv.data(), sel, 129, p) == NvmeStatus::Ok);
            assert(p.n_active_rows == 128);
            assert(p.n_nvme_reads == 32);
            // Step 2: 100% cache hit -> 0 NVMe reads
            DecodePlanResult p2;
            assert(eng.decode_step_and_plan(l, 129, dk.data(), dv.data(), sel, 130, p2) == NvmeStatus::Ok);
            assert(p2.n_nvme_reads == 0);
            assert(p2.n_blocks_hit == 32);
        }
        auto tot = eng.total_stats();
        assert(tot.nvme_reads == 12u * 32u);
        assert(tot.block_hits == 12u * 32u);
        std::printf("[PASS] Test 11: 12-layer parallel pread stress + hit/miss accounting (reads=%llu, hits=%llu)\n",
                    (unsigned long long)tot.nvme_reads, (unsigned long long)tot.block_hits);
    }

    ::unlink(path.c_str());
    std::printf("ALL CPU-ONLY PROTOTYPE TESTS PASSED!\n");
    return 0;
}
