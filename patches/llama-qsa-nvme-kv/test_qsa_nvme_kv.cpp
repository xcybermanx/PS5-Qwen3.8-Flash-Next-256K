#include "llama-qsa-nvme-kv.h"

#include <cassert>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <sys/stat.h>
#include <vector>

#if defined(__SSE4_2__)
#include <nmmintrin.h>
#endif

#include "llama-impl.h"

void llama_log_internal(ggml_log_level level, const char * format, ...) {
    (void) level;
    (void) format;
}

static uint32_t sw_crc32c(const void * data, size_t len) {
    const uint8_t * p = static_cast<const uint8_t *>(data);
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= p[i];
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0x82F63B78u & mask);
        }
    }
    return ~crc;
}

#if defined(__SSE4_2__)
static uint32_t hw_crc32c(const void * data, size_t len) {
    const uint8_t * p = static_cast<const uint8_t *>(data);
    uint64_t crc = 0xFFFFFFFFull;
    while (len >= 8) {
        uint64_t v = 0;
        std::memcpy(&v, p, 8);
        crc = _mm_crc32_u64(crc, v);
        p += 8;
        len -= 8;
    }
    uint32_t crc32 = static_cast<uint32_t>(crc);
    while (len > 0) {
        crc32 = _mm_crc32_u8(crc32, *p++);
        --len;
    }
    return ~crc32;
}
#endif

static bool file_exists(const std::string & p) {
    struct stat st{};
    return ::stat(p.c_str(), &st) == 0;
}

int main() {
    // 1. Verify SSE4.2 HW CRC32C matches bit-by-bit software CRC32C exactly
#if defined(__SSE4_2__)
    {
        std::mt19937 rng(42);
        std::vector<uint8_t> buf(4096);
        for (auto & b : buf) b = static_cast<uint8_t>(rng() & 0xFF);
        for (size_t len : {size_t(0), size_t(1), size_t(3), size_t(7), size_t(8), size_t(9), size_t(60), size_t(3328), size_t(4096)}) {
            uint32_t a = sw_crc32c(buf.data(), len);
            uint32_t b = hw_crc32c(buf.data(), len);
            assert(a == b);
        }
        std::cout << "[PASS] Test 1: SSE4.2 HW CRC32C bit-exact vs software CRC32C\n";
    }
#else
    std::cout << "[SKIP] Test 1: SSE4.2 not enabled on this compiler\n";
#endif

    const std::string store_path = "/tmp/test_qsa_nvme_v2.bin";
    const uint32_t k_row = 544;
    const uint32_t v_row = 288;
    const uint32_t kpool = 4;
    const uint32_t n_slots = 4; // small LRU (4 blocks = 16 cells) to force evictions quickly

    {
        llama_qsa_nvme_config cfg;
        cfg.n_qsa_layers    = 2;
        cfg.kpool           = kpool;
        cfg.k_row_bytes     = k_row;
        cfg.v_row_bytes     = v_row;
        cfg.gpu_block_slots = n_slots;
        cfg.max_cells       = 256;
        cfg.io_threads      = 2;
        cfg.unlink_on_close = true;
        cfg.store_path      = store_path;

        llama_qsa_nvme_kv eng(cfg);
        assert(file_exists(store_path));

        std::vector<uint8_t> compact_k(64 * k_row);
        std::vector<uint8_t> compact_v(64 * v_row);
        std::vector<uint16_t> mask_fa(64);
        std::vector<int32_t> pool_idxs(64 * kpool);
        for (uint32_t p = 0; p < 64; ++p) {
            for (uint32_t m = 0; m < kpool; ++m) {
                pool_idxs[p * kpool + m] = static_cast<int32_t>(p * kpool + m);
            }
        }

        auto make_row = [](uint32_t cell, uint8_t tag, uint32_t bytes) {
            std::vector<uint8_t> r(bytes);
            for (uint32_t i = 0; i < bytes; ++i) {
                r[i] = static_cast<uint8_t>((cell * 31u + i * 7u + tag) & 0xFFu);
            }
            return r;
        };

        // 2. Write-back test: write 4 tokens one-by-one into block 0 -> MUST produce 0 NVMe writes!
        for (uint32_t c = 0; c < 4; ++c) {
            int64_t k_idx = c;
            auto sk = make_row(c, 1, k_row);
            auto sv = make_row(c, 2, v_row);
            int32_t top_k[1] = { 0 };
            float top_score[1] = { 1.0f };
            int32_t tail[1] = { static_cast<int32_t>(c) };
            bool ok = eng.stage_and_compact(
                0, 1, &k_idx, sk.data(), sv.data(),
                top_k, sizeof(top_k),
                reinterpret_cast<const uint8_t *>(top_score), sizeof(float), sizeof(float), 1,
                pool_idxs.data(), kpool * sizeof(int32_t), 64,
                tail, sizeof(tail), 1,
                c + 1, 64, 64,
                compact_k.data(), compact_v.data(),
                mask_fa.data(), 64 * sizeof(uint16_t));
            assert(ok);
        }
        assert(eng.nvme_writes() == 0);
        std::cout << "[PASS] Test 2: Write-back LRU incurred 0 NVMe writes for 4 hot decode tokens\n";

        // 3. Fill blocks 1..7 (exceeding 4-slot LRU) to force dirty evictions to NVMe, then reload block 0 & verify bit-exact!
        for (uint32_t c = 4; c < 32; ++c) {
            int64_t k_idx = c;
            auto sk = make_row(c, 1, k_row);
            auto sv = make_row(c, 2, v_row);
            int32_t top_k[1] = { static_cast<int32_t>(c / kpool) };
            float top_score[1] = { 1.0f };
            int32_t tail[1] = { static_cast<int32_t>(c) };
            bool ok = eng.stage_and_compact(
                0, 1, &k_idx, sk.data(), sv.data(),
                top_k, sizeof(top_k),
                reinterpret_cast<const uint8_t *>(top_score), sizeof(float), sizeof(float), 1,
                pool_idxs.data(), kpool * sizeof(int32_t), 64,
                tail, sizeof(tail), 1,
                c + 1, 64, 64,
                compact_k.data(), compact_v.data(),
                mask_fa.data(), 64 * sizeof(uint16_t));
            assert(ok);
        }
        assert(eng.nvme_writes() >= 4); // dirty blocks 0..3 were flushed on eviction

        // Now attend to block 0 (cells 0..3) while ingesting cell 32 -> forces NVMe pread + CRC verify of block 0
        {
            int64_t k_idx = 32;
            auto sk = make_row(32, 1, k_row);
            auto sv = make_row(32, 2, v_row);
            int32_t top_k[1] = { 0 };
            float top_score[1] = { 1.0f };
            int32_t tail[1] = { 32 };
            uint64_t reads_before = eng.nvme_reads();
            bool ok = eng.stage_and_compact(
                0, 1, &k_idx, sk.data(), sv.data(),
                top_k, sizeof(top_k),
                reinterpret_cast<const uint8_t *>(top_score), sizeof(float), sizeof(float), 1,
                pool_idxs.data(), kpool * sizeof(int32_t), 64,
                tail, sizeof(tail), 1,
                33, 64, 64,
                compact_k.data(), compact_v.data(),
                mask_fa.data(), 64 * sizeof(uint16_t));
            assert(ok);
            assert(eng.nvme_reads() > reads_before);
            assert(eng.crc_errors() == 0);
            for (uint32_t c = 0; c < 4; ++c) {
                auto exp_k = make_row(c, 1, k_row);
                auto exp_v = make_row(c, 2, v_row);
                assert(std::memcmp(compact_k.data() + c * k_row, exp_k.data(), k_row) == 0);
                assert(std::memcmp(compact_v.data() + c * v_row, exp_v.data(), v_row) == 0);
            }
            std::cout << "[PASS] Test 3: Evicted dirty block 0 reloaded bit-exact from NVMe (writes="
                      << eng.nvme_writes() << ", reads=" << eng.nvme_reads() << ", crc_err=0)\n";
        }

        // 4. Test batch invalidate_cells + RMW mask on evicted block 1 (cells 4..7)
        {
            eng.invalidate_cells({ 5, 6 }); // invalidate lanes 1 and 2 of evicted block 1
            int64_t k_idx = 6; // rewrite lane 2 of block 1 (lane 0 still live on disk, lane 1 invalidated)
            auto sk = make_row(6, 99, k_row);
            auto sv = make_row(6, 88, v_row);
            int32_t top_k[1] = { 1 };
            float top_score[1] = { 1.0f };
            int32_t tail[1] = { 6 };
            bool ok = eng.stage_and_compact(
                0, 1, &k_idx, sk.data(), sv.data(),
                top_k, sizeof(top_k),
                reinterpret_cast<const uint8_t *>(top_score), sizeof(float), sizeof(float), 1,
                pool_idxs.data(), kpool * sizeof(int32_t), 64,
                tail, sizeof(tail), 1,
                33, 64, 64,
                compact_k.data(), compact_v.data(),
                mask_fa.data(), 64 * sizeof(uint16_t));
            assert(ok);
            assert(eng.crc_errors() == 0);
            // Verify lane 0 preserved and lane 2 updated
            auto exp_k0 = make_row(4, 1, k_row);
            auto exp_k2 = make_row(6, 99, k_row);
            assert(std::memcmp(compact_k.data() + 0 * k_row, exp_k0.data(), k_row) == 0);
            assert(std::memcmp(compact_k.data() + 2 * k_row, exp_k2.data(), k_row) == 0);
            std::cout << "[PASS] Test 4: Batch invalidate_cells + RMW preserved live lanes cleanly\n";
        }

        // 5. Test invalidate_all (clear(false) path) -> fresh cell 0 never reads old disk gen
        {
            eng.invalidate_all();
            uint64_t reads_before = eng.nvme_reads();
            int64_t k_idx = 0;
            auto sk = make_row(0, 77, k_row);
            auto sv = make_row(0, 66, v_row);
            int32_t top_k[1] = { 0 };
            float top_score[1] = { 1.0f };
            int32_t tail[1] = { 0 };
            bool ok = eng.stage_and_compact(
                0, 1, &k_idx, sk.data(), sv.data(),
                top_k, sizeof(top_k),
                reinterpret_cast<const uint8_t *>(top_score), sizeof(float), sizeof(float), 1,
                pool_idxs.data(), kpool * sizeof(int32_t), 64,
                tail, sizeof(tail), 1,
                1, 64, 64,
                compact_k.data(), compact_v.data(),
                mask_fa.data(), 64 * sizeof(uint16_t));
            assert(ok);
            assert(eng.nvme_reads() == reads_before); // 0 reads of stale block 0!
            assert(std::memcmp(compact_k.data(), sk.data(), k_row) == 0);
            std::cout << "[PASS] Test 5: invalidate_all() prevented stale disk RMW on cell 0\n";
        }
    }

    // 6. Verify unlink_on_close removed the backing file on destruction
    assert(!file_exists(store_path));
    std::cout << "[PASS] Test 6: Backing file automatically unlinked on destruction\n";
    return 0;
}
