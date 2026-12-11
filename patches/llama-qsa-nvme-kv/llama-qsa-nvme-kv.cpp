#include "llama-qsa-nvme-kv.h"
#include "llama-impl.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unistd.h>

namespace {

constexpr uint32_t kSectorBytes = 4096;
constexpr uint32_t kMagic       = 0x51534142u;
constexpr uint16_t kFormatVer   = 1;

uint32_t calc_crc32c(const void * data, size_t len) {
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

void * alloc_aligned(size_t align, size_t bytes) {
    void * ptr = nullptr;
    const size_t sz = std::max(bytes, align);
    if (posix_memalign(&ptr, align, sz) != 0 || ptr == nullptr) {
        throw std::bad_alloc();
    }
    std::memset(ptr, 0, sz);
    return ptr;
}

struct AlignedFree {
    void operator()(uint8_t * p) const { std::free(p); }
};
using AlignedBuf = std::unique_ptr<uint8_t, AlignedFree>;

bool pread_exact(int fd, void * dst, size_t n, uint64_t off) {
    uint8_t * out = static_cast<uint8_t *>(dst);
    size_t done = 0;
    while (done < n) {
        ssize_t r = ::pread(fd, out + done, n - done, static_cast<off_t>(off + done));
        if (r == 0) return false;
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        done += static_cast<size_t>(r);
    }
    return true;
}

bool pwrite_exact(int fd, const void * src, size_t n, uint64_t off) {
    const uint8_t * in = static_cast<const uint8_t *>(src);
    size_t done = 0;
    while (done < n) {
        ssize_t w = ::pwrite(fd, in + done, n - done, static_cast<off_t>(off + done));
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return false;
        }
        done += static_cast<size_t>(w);
    }
    return true;
}

bool is_score_live(uint32_t bits) {
    return bits != 0xFF800000u && (bits & 0x7FFFFFFFu) <= 0x7F800000u;
}

struct PreadJob {
    uint32_t  layer_id;
    uint32_t  block_id;
    int32_t   dst_slot;
    uint64_t  offset;
    uint64_t  expected_gen;
    uint8_t * sector_scratch;
    int       err_code; // 0=ok, 1=io/short, 2=header, 3=crc, 4=mismatch/stale
};

class ParallelPreadPool {
public:
    explicit ParallelPreadPool(uint32_t n_threads) {
        const uint32_t n = std::max(1u, std::min(16u, n_threads));
        for (uint32_t i = 0; i < n; ++i) {
            workers_.emplace_back([this]() { loop(); });
        }
    }
    ~ParallelPreadPool() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
        }
        cv_work_.notify_all();
        for (auto & t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    void run(int fd, std::vector<PreadJob> & jobs, size_t n_jobs,
             uint32_t k_blk_bytes, uint32_t v_blk_bytes) {
        if (n_jobs == 0) return;
        if (n_jobs < 4 || workers_.size() <= 1) {
            for (size_t i = 0; i < n_jobs; ++i) {
                exec_one(fd, jobs[i], k_blk_bytes, v_blk_bytes);
            }
            return;
        }
        std::unique_lock<std::mutex> lk(mtx_);
        fd_ = fd;
        jobs_ = &jobs;
        n_jobs_ = n_jobs;
        k_blk_bytes_ = k_blk_bytes;
        v_blk_bytes_ = v_blk_bytes;
        next_idx_.store(0, std::memory_order_relaxed);
        active_workers_ = static_cast<int>(workers_.size());
        ++gen_;
        cv_work_.notify_all();
        cv_done_.wait(lk, [&]() { return active_workers_ == 0; });
    }

private:
    static void exec_one(int fd, PreadJob & j, uint32_t k_blk_bytes, uint32_t v_blk_bytes) {
        if (!pread_exact(fd, j.sector_scratch, kSectorBytes, j.offset)) {
            j.err_code = 1;
            return;
        }
        const auto * hdr = reinterpret_cast<const llama_qsa_block_header *>(j.sector_scratch);
        if (hdr->magic != kMagic || hdr->version != kFormatVer ||
            hdr->k_bytes != k_blk_bytes || hdr->v_bytes != v_blk_bytes) {
            j.err_code = 2;
            return;
        }
        if (hdr->header_crc != calc_crc32c(hdr, offsetof(llama_qsa_block_header, header_crc))) {
            j.err_code = 3;
            return;
        }
        if (hdr->layer_id != j.layer_id || hdr->block_id != j.block_id || hdr->seq_gen != j.expected_gen) {
            j.err_code = 4;
            return;
        }
        const uint8_t * payload = j.sector_scratch + sizeof(llama_qsa_block_header);
        if (hdr->payload_crc != calc_crc32c(payload, static_cast<size_t>(k_blk_bytes) + v_blk_bytes)) {
            j.err_code = 3;
            return;
        }
        j.err_code = 0;
    }

    void loop() {
        uint64_t my_gen = 0;
        for (;;) {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_work_.wait(lk, [&]() { return stop_ || gen_ != my_gen; });
            if (stop_) return;
            my_gen = gen_;
            int fd = fd_;
            auto * jobs = jobs_;
            size_t n = n_jobs_;
            uint32_t kb = k_blk_bytes_;
            uint32_t vb = v_blk_bytes_;
            lk.unlock();

            for (;;) {
                const size_t i = next_idx_.fetch_add(1, std::memory_order_relaxed);
                if (i >= n) break;
                exec_one(fd, (*jobs)[i], kb, vb);
            }

            lk.lock();
            if (--active_workers_ == 0) {
                cv_done_.notify_one();
            }
        }
    }

    std::mutex mtx_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::vector<std::thread> workers_;
    int fd_ = -1;
    std::vector<PreadJob> * jobs_ = nullptr;
    size_t n_jobs_ = 0;
    uint32_t k_blk_bytes_ = 0;
    uint32_t v_blk_bytes_ = 0;
    std::atomic<size_t> next_idx_{0};
    int active_workers_ = 0;
    uint64_t gen_ = 0;
    bool stop_ = false;
};

struct LayerState {
    AlignedBuf gpu_k;
    AlignedBuf gpu_v;
    std::vector<int32_t>  block_to_slot;
    std::vector<int32_t>  slot_to_block;
    std::vector<uint64_t> slot_step;
    std::vector<uint32_t> slot_valid_mask;
    uint32_t clock_hand = 0;
    uint64_t step = 0;

    std::vector<uint64_t> nvme_block_gen;
    std::vector<uint32_t> nvme_valid_mask;
};

uint32_t clock_evict_select(LayerState & L, uint32_t n_slots, uint64_t cur_step, uint64_t hot_floor, uint64_t & evict_cnt) {
    uint32_t slot = L.clock_hand;
    for (uint32_t scanned = 0; scanned < 2u * n_slots; ++scanned) {
        const uint64_t st = L.slot_step[slot];
        if (st != cur_step) {
            if (st == 0 || st < hot_floor || scanned >= n_slots) {
                break;
            }
            L.slot_step[slot] = hot_floor - 1u;
        }
        slot = (slot + 1u) % n_slots;
    }
    L.clock_hand = (slot + 1u) % n_slots;
    const int32_t old_blk = L.slot_to_block[slot];
    if (old_blk >= 0 && L.block_to_slot[static_cast<uint32_t>(old_blk)] == static_cast<int32_t>(slot)) {
        L.block_to_slot[static_cast<uint32_t>(old_blk)] = -1;
        evict_cnt++;
    }
    return slot;
}

} // namespace

struct llama_qsa_nvme_kv::Impl {
    int fd = -1;
    std::vector<LayerState> layers;
    AlignedBuf io_scratch;
    uint32_t scratch_sectors = 0;
    std::unique_ptr<ParallelPreadPool> pool;
    std::mutex mtx;
    uint64_t seq_gen = 1;
    uint32_t k_blk_bytes = 0;
    uint32_t v_blk_bytes = 0;

    // Reusable hash table for unique cell deduplication
    struct HtEntry { uint32_t gen; int32_t key; int32_t val; };
    std::vector<HtEntry> ht;
    uint32_t ht_gen = 0;

    // Telemetry
    uint64_t decode_steps = 0;
    uint64_t prefill_steps = 0;
    uint64_t block_hits = 0;
    uint64_t block_misses = 0;
    uint64_t nvme_reads = 0;
    uint64_t nvme_writes = 0;
    uint64_t evictions = 0;
    uint64_t crc_errs = 0;
    uint64_t pread_us = 0;
    uint64_t pwrite_us = 0;
    uint64_t pack_us = 0;
};

llama_qsa_nvme_kv::llama_qsa_nvme_kv(const llama_qsa_nvme_config & cfg) : cfg_(cfg) {
    if (cfg_.n_qsa_layers == 0 || cfg_.kpool == 0 || cfg_.kpool > 32 ||
        cfg_.gpu_block_slots == 0 || cfg_.max_cells == 0 ||
        cfg_.k_row_bytes == 0 || cfg_.v_row_bytes == 0 ||
        (cfg_.k_row_bytes % 16) != 0 || (cfg_.v_row_bytes % 16) != 0 ||
        cfg_.store_path.empty()) {
        throw std::invalid_argument("llama_qsa_nvme_kv: invalid configuration");
    }
    const uint32_t k_blk = cfg_.kpool * cfg_.k_row_bytes;
    const uint32_t v_blk = cfg_.kpool * cfg_.v_row_bytes;
    if (sizeof(llama_qsa_block_header) + static_cast<size_t>(k_blk) + v_blk > kSectorBytes) {
        throw std::invalid_argument("llama_qsa_nvme_kv: block exceeds single 4096-byte NVMe sector");
    }

    max_blocks_ = (cfg_.max_cells + cfg_.kpool - 1u) / cfg_.kpool + 1u;

    impl_ = new Impl();
    impl_->k_blk_bytes = k_blk;
    impl_->v_blk_bytes = v_blk;
    impl_->fd = ::open(cfg_.store_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (impl_->fd < 0) {
        delete impl_;
        impl_ = nullptr;
        throw std::runtime_error("llama_qsa_nvme_kv: failed to open backing file: " + cfg_.store_path);
    }

    impl_->layers.resize(cfg_.n_qsa_layers);
    for (uint32_t l = 0; l < cfg_.n_qsa_layers; ++l) {
        auto & L = impl_->layers[l];
        L.gpu_k.reset(static_cast<uint8_t *>(alloc_aligned(4096, static_cast<size_t>(cfg_.gpu_block_slots) * k_blk)));
        L.gpu_v.reset(static_cast<uint8_t *>(alloc_aligned(4096, static_cast<size_t>(cfg_.gpu_block_slots) * v_blk)));
        L.block_to_slot.assign(max_blocks_, -1);
        L.slot_to_block.assign(cfg_.gpu_block_slots, -1);
        L.slot_step.assign(cfg_.gpu_block_slots, 0);
        L.slot_valid_mask.assign(cfg_.gpu_block_slots, 0);
        L.nvme_block_gen.assign(max_blocks_, 0);
        L.nvme_valid_mask.assign(max_blocks_, 0);
    }

    impl_->scratch_sectors = 1024;
    impl_->io_scratch.reset(static_cast<uint8_t *>(alloc_aligned(kSectorBytes, static_cast<size_t>(impl_->scratch_sectors) * kSectorBytes)));
    impl_->pool = std::make_unique<ParallelPreadPool>(cfg_.io_threads);

    LLAMA_LOG_INFO("llama_qsa_nvme_kv: ACTIVE (%u QSA layers, kpool=%u, slots=%u/layer, lru=%.2f MiB, sector=4096B payload=%uB, threads=%u, store=%s)\n",
        cfg_.n_qsa_layers, cfg_.kpool, cfg_.gpu_block_slots, lru_bytes_total() / 1048576.0,
        k_blk + v_blk, cfg_.io_threads, cfg_.store_path.c_str());
}

llama_qsa_nvme_kv::~llama_qsa_nvme_kv() {
    if (impl_) {
        log_stats("shutdown");
        impl_->pool.reset();
        if (impl_->fd >= 0) {
            ::close(impl_->fd);
        }
        delete impl_;
        impl_ = nullptr;
    }
}

size_t llama_qsa_nvme_kv::lru_bytes_total() const {
    return static_cast<size_t>(cfg_.n_qsa_layers) * cfg_.gpu_block_slots * (impl_->k_blk_bytes + impl_->v_blk_bytes);
}

uint64_t llama_qsa_nvme_kv::crc_errors() const {
    std::lock_guard<std::mutex> lk(impl_->mtx);
    return impl_->crc_errs;
}

void llama_qsa_nvme_kv::invalidate_all() {
    std::lock_guard<std::mutex> lk(impl_->mtx);
    ++impl_->seq_gen;
    for (auto & L : impl_->layers) {
        std::fill(L.block_to_slot.begin(), L.block_to_slot.end(), -1);
        std::fill(L.slot_to_block.begin(), L.slot_to_block.end(), -1);
        std::fill(L.slot_step.begin(), L.slot_step.end(), 0);
        std::fill(L.slot_valid_mask.begin(), L.slot_valid_mask.end(), 0);
        std::fill(L.nvme_block_gen.begin(), L.nvme_block_gen.end(), 0);
        std::fill(L.nvme_valid_mask.begin(), L.nvme_valid_mask.end(), 0);
        L.clock_hand = 0;
        L.step = 0;
    }
}

void llama_qsa_nvme_kv::invalidate_cell(uint32_t cell_id) {
    if (cell_id >= cfg_.max_cells) return;
    std::lock_guard<std::mutex> lk(impl_->mtx);
    ++impl_->seq_gen;
    const uint32_t blk = cell_id / cfg_.kpool;
    const uint32_t lane = cell_id % cfg_.kpool;
    const uint32_t keep_bit = ~(1u << lane);
    for (auto & L : impl_->layers) {
        L.nvme_valid_mask[blk] &= keep_bit;
        if (L.nvme_valid_mask[blk] == 0) {
            L.nvme_block_gen[blk] = 0;
        }
        const int32_t gs = L.block_to_slot[blk];
        if (gs >= 0) {
            L.slot_valid_mask[gs] &= keep_bit;
            if (L.slot_valid_mask[gs] == 0) {
                L.block_to_slot[blk] = -1;
                L.slot_to_block[gs] = -1;
                L.slot_step[gs] = 0;
            }
        }
    }
}

void llama_qsa_nvme_kv::invalidate_cells_from(uint32_t first_cell) {
    if (first_cell >= cfg_.max_cells) return;
    std::lock_guard<std::mutex> lk(impl_->mtx);
    ++impl_->seq_gen;
    const uint32_t first_blk = first_cell / cfg_.kpool;
    const uint32_t rem = first_cell % cfg_.kpool;
    const uint32_t keep_mask = rem == 0 ? 0u : ((1u << rem) - 1u);
    for (auto & L : impl_->layers) {
        for (uint32_t b = first_blk; b < max_blocks_; ++b) {
            const uint32_t mask = (b == first_blk) ? keep_mask : 0u;
            const int32_t gs = L.block_to_slot[b];
            if (gs >= 0) {
                L.slot_valid_mask[gs] &= mask;
                if (L.slot_valid_mask[gs] == 0) {
                    L.block_to_slot[b] = -1;
                    L.slot_to_block[gs] = -1;
                    L.slot_step[gs] = 0;
                }
            }
            if (mask == 0) {
                L.nvme_block_gen[b] = 0;
                L.nvme_valid_mask[b] = 0;
            } else {
                L.nvme_valid_mask[b] &= mask;
            }
        }
    }
}

void llama_qsa_nvme_kv::log_stats(const char * tag) const {
    std::lock_guard<std::mutex> lk(impl_->mtx);
    const uint64_t tot_blk = impl_->block_hits + impl_->block_misses;
    const double hit_pct = tot_blk > 0 ? (100.0 * impl_->block_hits / (double) tot_blk) : 0.0;
    const double r_mib = impl_->nvme_reads * 4096.0 / 1048576.0;
    const double w_mib = impl_->nvme_writes * 4096.0 / 1048576.0;
    const double r_mbps = impl_->pread_us > 0 ? (r_mib * 1e6 / (double) impl_->pread_us) : 0.0;
    const double w_mbps = impl_->pwrite_us > 0 ? (w_mib * 1e6 / (double) impl_->pwrite_us) : 0.0;
    LLAMA_LOG_INFO("llama_qsa_nvme_kv[%s]: dec=%llu pre=%llu | hits=%llu/%llu (%.1f%%) evict=%llu | nvme_r=%llu (%.1f MiB, %.1f ms, %.1f MiB/s) nvme_w=%llu (%.1f MiB, %.1f ms, %.1f MiB/s) | pack=%.1f ms | crc_err=%llu\n",
        tag,
        (unsigned long long) impl_->decode_steps,
        (unsigned long long) impl_->prefill_steps,
        (unsigned long long) impl_->block_hits,
        (unsigned long long) tot_blk,
        hit_pct,
        (unsigned long long) impl_->evictions,
        (unsigned long long) impl_->nvme_reads, r_mib, impl_->pread_us / 1000.0, r_mbps,
        (unsigned long long) impl_->nvme_writes, w_mib, impl_->pwrite_us / 1000.0, w_mbps,
        impl_->pack_us / 1000.0,
        (unsigned long long) impl_->crc_errs);
}

bool llama_qsa_nvme_kv::stage_and_compact(
        uint32_t qsa_layer_idx, uint32_t n_tokens,
        const int64_t * k_idxs, const uint8_t * scratch_k, const uint8_t * scratch_v,
        const int32_t * top_k, size_t top_k_nb1,
        const uint8_t * top_score, size_t top_score_nb1, size_t top_score_nb2,
        uint32_t n_top,
        const int32_t * pool_idxs, size_t pool_idxs_nb1, uint32_t n_pool,
        const int32_t * tail_idxs, size_t tail_idxs_nb1, uint32_t n_extra,
        uint32_t n_kv, uint32_t u_view, uint32_t compact_cap,
        uint8_t * compact_k, uint8_t * compact_v,
        uint16_t * mask_fa, size_t mask_fa_nb1) {
    using clk = std::chrono::steady_clock;
    std::unique_lock<std::mutex> lk(impl_->mtx);
    if (qsa_layer_idx >= cfg_.n_qsa_layers || !compact_k || !compact_v || !mask_fa) {
        LLAMA_LOG_ERROR("llama_qsa_nvme_kv: invalid stage_and_compact arguments\n");
        return false;
    }

    auto & L = impl_->layers[qsa_layer_idx];
    const uint64_t cur_step  = ++L.step;
    const uint64_t hot_floor = cur_step > 4u ? (cur_step - 4u) : 1u;

    // 1. Coalesced write of newly computed tokens (grouped by block_id)
    const auto tw0 = clk::now();
    {
        struct TokLoc { uint32_t blk; uint32_t lane; uint32_t src_t; };
        thread_local std::vector<TokLoc> wlist;
        wlist.clear();
        wlist.reserve(n_tokens);
        for (uint32_t t = 0; t < n_tokens; ++t) {
            const int64_t c = k_idxs[t];
            if (c >= 0 && static_cast<uint64_t>(c) < cfg_.max_cells) {
                const uint32_t uc = static_cast<uint32_t>(c);
                wlist.push_back({ uc / cfg_.kpool, uc % cfg_.kpool, t });
            }
        }
        std::sort(wlist.begin(), wlist.end(), [](const TokLoc & a, const TokLoc & b) {
            return a.blk != b.blk ? a.blk < b.blk : a.lane < b.lane;
        });

        uint8_t * sec = impl_->io_scratch.get();
        size_t idx = 0;
        while (idx < wlist.size()) {
            const uint32_t blk = wlist[idx].blk;
            size_t end = idx + 1;
            while (end < wlist.size() && wlist[end].blk == blk) ++end;

            const uint64_t off = (static_cast<uint64_t>(qsa_layer_idx) * max_blocks_ + blk) * kSectorBytes;
            uint32_t old_mask = 0;
            uint8_t * payload_k = sec + sizeof(llama_qsa_block_header);
            uint8_t * payload_v = payload_k + impl_->k_blk_bytes;
            std::memset(sec, 0, kSectorBytes);

            uint32_t written_mask = 0;
            for (size_t j = idx; j < end; ++j) written_mask |= (1u << wlist[j].lane);

            const int32_t gs_existing = L.block_to_slot[blk];
            if (L.nvme_block_gen[blk] != 0 && (L.nvme_valid_mask[blk] & ~written_mask) != 0) {
                if (gs_existing >= 0 && (L.slot_valid_mask[gs_existing] & L.nvme_valid_mask[blk]) == L.nvme_valid_mask[blk]) {
                    // Fast path: assemble from hot LRU slab with ZERO pread!
                    const size_t ugs = static_cast<size_t>(gs_existing);
                    std::memcpy(payload_k, L.gpu_k.get() + ugs * impl_->k_blk_bytes, impl_->k_blk_bytes);
                    std::memcpy(payload_v, L.gpu_v.get() + ugs * impl_->v_blk_bytes, impl_->v_blk_bytes);
                    old_mask = L.nvme_valid_mask[blk];
                } else {
                    if (!pread_exact(impl_->fd, sec, kSectorBytes, off)) {
                        LLAMA_LOG_ERROR("llama_qsa_nvme_kv: writeback pread failed layer=%u blk=%u\n", qsa_layer_idx, blk);
                        return false;
                    }
                    const auto * ehdr = reinterpret_cast<const llama_qsa_block_header *>(sec);
                    if (ehdr->magic != kMagic || ehdr->layer_id != qsa_layer_idx || ehdr->block_id != blk ||
                        ehdr->seq_gen != L.nvme_block_gen[blk] ||
                        ehdr->header_crc != calc_crc32c(ehdr, offsetof(llama_qsa_block_header, header_crc)) ||
                        ehdr->payload_crc != calc_crc32c(payload_k, static_cast<size_t>(impl_->k_blk_bytes) + impl_->v_blk_bytes)) {
                        impl_->crc_errs++;
                        LLAMA_LOG_ERROR("llama_qsa_nvme_kv: writeback CRC/header mismatch layer=%u blk=%u\n", qsa_layer_idx, blk);
                        return false;
                    }
                    old_mask = ehdr->valid_mask;
                    impl_->nvme_reads++;
                }
            }

            uint32_t new_mask = old_mask;
            for (size_t j = idx; j < end; ++j) {
                const uint32_t lane = wlist[j].lane;
                const uint32_t st = wlist[j].src_t;
                std::memcpy(payload_k + static_cast<size_t>(lane) * cfg_.k_row_bytes,
                            scratch_k + static_cast<size_t>(st) * cfg_.k_row_bytes, cfg_.k_row_bytes);
                std::memcpy(payload_v + static_cast<size_t>(lane) * cfg_.v_row_bytes,
                            scratch_v + static_cast<size_t>(st) * cfg_.v_row_bytes, cfg_.v_row_bytes);
                new_mask |= (1u << lane);
            }

            const uint64_t new_gen = ++impl_->seq_gen;
            auto * hdr = reinterpret_cast<llama_qsa_block_header *>(sec);
            std::memset(hdr, 0, sizeof(*hdr));
            hdr->magic       = kMagic;
            hdr->version     = kFormatVer;
            hdr->layer_id    = static_cast<uint16_t>(qsa_layer_idx);
            hdr->block_id    = blk;
            hdr->valid_mask  = new_mask;
            hdr->seq_gen     = new_gen;
            hdr->k_bytes     = impl_->k_blk_bytes;
            hdr->v_bytes     = impl_->v_blk_bytes;
            hdr->payload_crc = calc_crc32c(payload_k, static_cast<size_t>(impl_->k_blk_bytes) + impl_->v_blk_bytes);
            hdr->header_crc  = calc_crc32c(hdr, offsetof(llama_qsa_block_header, header_crc));

            if (!pwrite_exact(impl_->fd, sec, kSectorBytes, off)) {
                LLAMA_LOG_ERROR("llama_qsa_nvme_kv: pwrite failed layer=%u blk=%u\n", qsa_layer_idx, blk);
                return false;
            }
            impl_->nvme_writes++;
            L.nvme_block_gen[blk]  = new_gen;
            L.nvme_valid_mask[blk] = new_mask;

            // Keep block hot in LRU slab (admit tail block immediately during decode so subsequent lanes skip pread)
            int32_t gs = gs_existing;
            if (gs < 0) {
                gs = static_cast<int32_t>(clock_evict_select(L, cfg_.gpu_block_slots, cur_step, hot_floor, impl_->evictions));
                L.slot_to_block[gs] = static_cast<int32_t>(blk);
                L.block_to_slot[blk] = gs;
            }
            if (gs >= 0) {
                const size_t ugs = static_cast<size_t>(gs);
                std::memcpy(L.gpu_k.get() + ugs * impl_->k_blk_bytes, payload_k, impl_->k_blk_bytes);
                std::memcpy(L.gpu_v.get() + ugs * impl_->v_blk_bytes, payload_v, impl_->v_blk_bytes);
                L.slot_valid_mask[ugs] = new_mask;
                L.slot_step[ugs]       = cur_step;
            }
            idx = end;
        }
    }
    const auto tw1 = clk::now();
    impl_->pwrite_us += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(tw1 - tw0).count());

    // 2. Collect unique selected cells and per-token slots (uniform deduplicating hash table)
    const uint32_t n_sel = cfg_.kpool * n_top + n_extra;
    thread_local std::vector<int32_t> unique_cells;
    thread_local std::vector<int32_t> token_slots;
    unique_cells.clear();
    token_slots.assign(static_cast<size_t>(n_sel) * n_tokens, -1);

    {
        size_t cap = 4096;
        const size_t min_cap = static_cast<size_t>(compact_cap) * 2 + 16;
        while (cap < min_cap) cap <<= 1;
        if (impl_->ht.size() < cap) {
            impl_->ht.assign(cap, { 0, 0, 0 });
            impl_->ht_gen = 0;
        }
        if (++impl_->ht_gen == 0) {
            std::fill(impl_->ht.begin(), impl_->ht.end(), Impl::HtEntry{ 0, 0, 0 });
            impl_->ht_gen = 1;
        }
        const size_t ht_mask = cap - 1;
        bool overflow = false;

        auto insert_cell = [&](int32_t c) -> int32_t {
            if (c < 0 || static_cast<uint32_t>(c) >= n_kv) return -1;
            size_t h = (static_cast<uint32_t>(c) * 2654435761u) & ht_mask;
            for (;;) {
                auto & ent = impl_->ht[h];
                if (ent.gen != impl_->ht_gen) {
                    if (unique_cells.size() >= compact_cap || unique_cells.size() >= u_view) {
                        overflow = true;
                        return -1;
                    }
                    const int32_t slot = static_cast<int32_t>(unique_cells.size());
                    unique_cells.push_back(c);
                    ent.gen = impl_->ht_gen;
                    ent.key = c;
                    ent.val = slot;
                    return slot;
                }
                if (ent.key == c) return ent.val;
                h = (h + 1) & ht_mask;
            }
        };

        for (uint32_t t = 0; t < n_tokens; ++t) {
            const int32_t * tk_row   = reinterpret_cast<const int32_t *>(reinterpret_cast<const uint8_t *>(top_k) + static_cast<size_t>(t) * top_k_nb1);
            const uint8_t * ts_base  = top_score + static_cast<size_t>(t) * top_score_nb2;
            const int32_t * tail_row = reinterpret_cast<const int32_t *>(reinterpret_cast<const uint8_t *>(tail_idxs) + static_cast<size_t>(t) * tail_idxs_nb1);
            int32_t       * out      = token_slots.data() + static_cast<size_t>(t) * n_sel;

            // Collect top pools and sort ascending on single-token decode for deterministic sums
            if (n_tokens == 1) {
                thread_local std::vector<int32_t> sorted_pools;
                sorted_pools.clear();
                for (uint32_t i = 0; i < n_top; ++i) {
                    const int32_t p = tk_row[i];
                    uint32_t s_bits = 0;
                    std::memcpy(&s_bits, ts_base + static_cast<size_t>(i) * top_score_nb1, sizeof(uint32_t));
                    if (p >= 0 && static_cast<uint32_t>(p) < n_pool && is_score_live(s_bits)) {
                        sorted_pools.push_back(p);
                    }
                }
                std::sort(sorted_pools.begin(), sorted_pools.end());
                uint32_t j = 0;
                for (int32_t p : sorted_pools) {
                    const int32_t * p_row = reinterpret_cast<const int32_t *>(reinterpret_cast<const uint8_t *>(pool_idxs) + static_cast<size_t>(p) * pool_idxs_nb1);
                    for (uint32_t k = 0; k < cfg_.kpool; ++k) out[j++] = insert_cell(p_row[k]);
                }
                while (j < cfg_.kpool * n_top) out[j++] = -1;
                for (uint32_t e = 0; e < n_extra; ++e) out[j++] = insert_cell(tail_row[e]);
            } else {
                uint32_t j = 0;
                for (uint32_t i = 0; i < n_top; ++i) {
                    const int32_t p = tk_row[i];
                    uint32_t s_bits = 0;
                    std::memcpy(&s_bits, ts_base + static_cast<size_t>(i) * top_score_nb1, sizeof(uint32_t));
                    if (p >= 0 && static_cast<uint32_t>(p) < n_pool && is_score_live(s_bits)) {
                        const int32_t * p_row = reinterpret_cast<const int32_t *>(reinterpret_cast<const uint8_t *>(pool_idxs) + static_cast<size_t>(p) * pool_idxs_nb1);
                        for (uint32_t k = 0; k < cfg_.kpool; ++k) out[j++] = insert_cell(p_row[k]);
                    } else {
                        for (uint32_t k = 0; k < cfg_.kpool; ++k) out[j++] = -1;
                    }
                }
                for (uint32_t e = 0; e < n_extra; ++e) out[j++] = insert_cell(tail_row[e]);
            }
        }
        if (overflow) {
            LLAMA_LOG_ERROR("llama_qsa_nvme_kv: compact staging overflow (u_cnt >= compact_cap=%u, n_tokens=%u, n_kv=%u)\n",
                compact_cap, n_tokens, n_kv);
            return false;
        }
    }

    // 3. Resolve all referenced unique blocks via LRU -> batched ParallelPreadPool NVMe
    const auto tr0 = clk::now();
    thread_local std::vector<uint32_t> needed_blocks;
    needed_blocks.clear();
    needed_blocks.reserve(unique_cells.size() / cfg_.kpool + 2);
    for (int32_t c : unique_cells) {
        if (c >= 0 && static_cast<uint32_t>(c) < cfg_.max_cells) {
            needed_blocks.push_back(static_cast<uint32_t>(c) / cfg_.kpool);
        }
    }
    std::sort(needed_blocks.begin(), needed_blocks.end());
    needed_blocks.erase(std::unique(needed_blocks.begin(), needed_blocks.end()), needed_blocks.end());

    // Pass 3a: verify every referenced block exists on NVMe and pin all LRU hits for cur_step first
    uint32_t pinned_slots = 0;
    for (uint32_t i = 0; i < cfg_.gpu_block_slots; ++i) {
        if (L.slot_step[i] == cur_step) pinned_slots++;
    }
    for (uint32_t blk : needed_blocks) {
        if (L.nvme_block_gen[blk] == 0) {
            LLAMA_LOG_ERROR("llama_qsa_nvme_kv: missing unwritten NVMe block layer=%u blk=%u\n", qsa_layer_idx, blk);
            return false;
        }
        const int32_t gs = L.block_to_slot[blk];
        if (gs >= 0) {
            if (L.slot_step[gs] != cur_step) {
                L.slot_step[gs] = cur_step;
                pinned_slots++;
            }
            impl_->block_hits++;
        }
    }

    // Pass 3b: schedule batched NVMe preads for misses; never evict a slot pinned by cur_step
    // (excess prefill misses bypass LRU and unpack directly from io_scratch after CRC verification)
    const uint32_t free_for_admit = (pinned_slots < cfg_.gpu_block_slots) ? (cfg_.gpu_block_slots - pinned_slots) : 0u;
    const uint32_t max_admits = std::min<uint32_t>(free_for_admit, std::max<uint32_t>(1u, cfg_.gpu_block_slots / 2u));
    uint32_t lru_admits = 0;

    thread_local std::vector<PreadJob> jobs;
    thread_local std::vector<std::pair<uint32_t, size_t>> bypass_idx;
    jobs.clear();
    bypass_idx.clear();
    uint32_t miss_cnt = 0;
    for (uint32_t blk : needed_blocks) {
        if (L.block_to_slot[blk] >= 0) continue;
        impl_->block_misses++;
        miss_cnt++;
        if (miss_cnt > impl_->scratch_sectors) {
            impl_->scratch_sectors = miss_cnt + 256u;
            impl_->io_scratch.reset(static_cast<uint8_t *>(
                alloc_aligned(kSectorBytes, static_cast<size_t>(impl_->scratch_sectors) * kSectorBytes)));
            for (size_t ji = 0; ji < jobs.size(); ++ji) {
                jobs[ji].sector_scratch = impl_->io_scratch.get() + ji * kSectorBytes;
            }
        }

        int32_t dst_slot = -1;
        if (lru_admits < max_admits) {
            const uint32_t slot = clock_evict_select(L, cfg_.gpu_block_slots, cur_step, hot_floor, impl_->evictions);
            L.slot_to_block[slot] = static_cast<int32_t>(blk);
            L.block_to_slot[blk]  = static_cast<int32_t>(slot);
            L.slot_step[slot]     = cur_step;
            dst_slot = static_cast<int32_t>(slot);
            lru_admits++;
        } else {
            bypass_idx.push_back({ blk, jobs.size() });
        }

        PreadJob j{};
        j.layer_id = qsa_layer_idx;
        j.block_id = blk;
        j.dst_slot = dst_slot;
        j.offset   = (static_cast<uint64_t>(qsa_layer_idx) * max_blocks_ + blk) * kSectorBytes;
        j.expected_gen = L.nvme_block_gen[blk];
        j.sector_scratch = impl_->io_scratch.get() + jobs.size() * kSectorBytes;
        jobs.push_back(j);
    }

    if (!jobs.empty()) {
        impl_->pool->run(impl_->fd, jobs, jobs.size(), impl_->k_blk_bytes, impl_->v_blk_bytes);
        for (const auto & j : jobs) {
            if (j.err_code != 0) {
                if (j.err_code == 2 || j.err_code == 3) impl_->crc_errs++;
                if (j.dst_slot >= 0) {
                    L.block_to_slot[j.block_id] = -1;
                    L.slot_to_block[j.dst_slot] = -1;
                    L.slot_step[j.dst_slot]     = 0;
                    L.slot_valid_mask[j.dst_slot] = 0;
                }
                LLAMA_LOG_ERROR("llama_qsa_nvme_kv: pread verify failed err=%d layer=%u blk=%u\n",
                    j.err_code, qsa_layer_idx, j.block_id);
                return false;
            }
            if (j.dst_slot >= 0) {
                const auto * hdr = reinterpret_cast<const llama_qsa_block_header *>(j.sector_scratch);
                const uint8_t * pk = j.sector_scratch + sizeof(llama_qsa_block_header);
                const uint8_t * pv = pk + impl_->k_blk_bytes;
                std::memcpy(L.gpu_k.get() + static_cast<size_t>(j.dst_slot) * impl_->k_blk_bytes, pk, impl_->k_blk_bytes);
                std::memcpy(L.gpu_v.get() + static_cast<size_t>(j.dst_slot) * impl_->v_blk_bytes, pv, impl_->v_blk_bytes);
                L.slot_valid_mask[j.dst_slot] = hdr->valid_mask;
            }
            impl_->nvme_reads++;
        }
    }
    const auto tr1 = clk::now();
    impl_->pread_us += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(tr1 - tr0).count());

    // 4. Pack unique rows directly into Direct-Pool HOST_COHERENT compact_k / compact_v + build F16 mask
    const auto tp0 = clk::now();
    const uint32_t u_cnt = static_cast<uint32_t>(unique_cells.size());
    for (uint32_t u = 0; u < u_cnt; ++u) {
        const uint32_t uc   = static_cast<uint32_t>(unique_cells[u]);
        const uint32_t blk  = uc / cfg_.kpool;
        const uint32_t lane = uc % cfg_.kpool;
        const int32_t  gs   = L.block_to_slot[blk];
        if (gs >= 0) {
            const size_t src_row = static_cast<size_t>(gs) * cfg_.kpool + lane;
            std::memcpy(compact_k + static_cast<size_t>(u) * cfg_.k_row_bytes,
                        L.gpu_k.get() + src_row * cfg_.k_row_bytes, cfg_.k_row_bytes);
            std::memcpy(compact_v + static_cast<size_t>(u) * cfg_.v_row_bytes,
                        L.gpu_v.get() + src_row * cfg_.v_row_bytes, cfg_.v_row_bytes);
        } else {
            // Bypass miss: needed_blocks is sorted ascending, so bypass_idx is sorted by blk
            auto it = std::lower_bound(bypass_idx.begin(), bypass_idx.end(), blk,
                [](const std::pair<uint32_t, size_t> & p, uint32_t key) { return p.first < key; });
            if (it == bypass_idx.end() || it->first != blk) {
                LLAMA_LOG_ERROR("llama_qsa_nvme_kv: internal unpack miss layer=%u blk=%u\n", qsa_layer_idx, blk);
                return false;
            }
            const uint8_t * sec = jobs[it->second].sector_scratch;
            const uint8_t * pk  = sec + sizeof(llama_qsa_block_header);
            const uint8_t * pv  = pk + impl_->k_blk_bytes;
            std::memcpy(compact_k + static_cast<size_t>(u) * cfg_.k_row_bytes,
                        pk + static_cast<size_t>(lane) * cfg_.k_row_bytes, cfg_.k_row_bytes);
            std::memcpy(compact_v + static_cast<size_t>(u) * cfg_.v_row_bytes,
                        pv + static_cast<size_t>(lane) * cfg_.v_row_bytes, cfg_.v_row_bytes);
        }
    }
    // Zero-pad tail to multiple of 16 rows (avoid uninitialized NaN reads inside masked FA tiles)
    const uint32_t u_zero_end = std::min<uint32_t>(u_view, ((u_cnt + 255u) / 256u) * 256u);
    if (u_zero_end > u_cnt) {
        std::memset(compact_k + static_cast<size_t>(u_cnt) * cfg_.k_row_bytes, 0,
                    static_cast<size_t>(u_zero_end - u_cnt) * cfg_.k_row_bytes);
        std::memset(compact_v + static_cast<size_t>(u_cnt) * cfg_.v_row_bytes, 0,
                    static_cast<size_t>(u_zero_end - u_cnt) * cfg_.v_row_bytes);
    }

    for (uint32_t t = 0; t < n_tokens; ++t) {
        uint16_t * row = reinterpret_cast<uint16_t *>(reinterpret_cast<uint8_t *>(mask_fa) + static_cast<size_t>(t) * mask_fa_nb1);
        for (uint32_t u = 0; u < u_view; ++u) row[u] = 0xFC00u; // -inf
        const int32_t * slots = token_slots.data() + static_cast<size_t>(t) * n_sel;
        for (uint32_t j = 0; j < n_sel; ++j) {
            const int32_t s = slots[j];
            if (s >= 0 && static_cast<uint32_t>(s) < u_view) {
                row[s] = 0x0000u; // +0.0f
            }
        }
    }
    const auto tp1 = clk::now();
    impl_->pack_us += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(tp1 - tp0).count());

    if (n_tokens == 1) impl_->decode_steps++;
    else impl_->prefill_steps++;

    if (qsa_layer_idx == cfg_.n_qsa_layers - 1 &&
        ((impl_->decode_steps > 0 && impl_->decode_steps % (20u * cfg_.n_qsa_layers) == 0) ||
         (impl_->prefill_steps > 0 && impl_->prefill_steps % (10u * cfg_.n_qsa_layers) == 0))) {
        lk.unlock();
        log_stats("periodic");
    }
    return true;
}
