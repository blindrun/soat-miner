// Autolykos v2 CUDA dataset placement.
// Full and mapped modes evaluate the entire batch. Filtered mode skips
// some candidates and reports only completed evaluations. Cache policy
// is a hint. Actual residency depends on the device and the driver.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <utility>

#include "../../core/algo.h"
#include "mine.cuh"

namespace om {
namespace {

/** Table size N for a given height (consensus rule). */
uint32_t calcN(uint64_t height) {
    const uint32_t NBase = 1u << 26;
    const uint32_t Start = 600u * 1024u;
    const uint32_t Period = 50u * 1024u;
    const uint32_t MaxH = 4198400u;
    uint32_t h = (height < MaxH) ? (uint32_t)height : MaxH;
    if (h < Start) return NBase;
    uint32_t iters = (h - Start) / Period + 1;
    uint32_t N = NBase;
    for (uint32_t i = 0; i < iters; i++) N = N / 100 * 105;
    return N;
}

const size_t kPrefetchHeadroom = 1536ULL << 20;
// Compact Regime-2 bucket capacity: 278,528 entries/bucket (~49 MiB total, lazily allocated)
const uint32_t kBucketCap = 278528u;
// Crossover measured on RTX 5060: <=6.5% tail wins in Regime 1 (L2-Split), >6.5% in Regime 2 (H-ZSCP)
const double kRegime2TailThreshold = 0.065;

class Autolykos2 : public Algorithm {
   public:
    Autolykos2() {
        int lo = 0, hi = 0;
        cudaDeviceGetStreamPriorityRange(&lo, &hi);
        cudaStreamCreateWithPriority(&mine_, cudaStreamNonBlocking, hi);
        cudaStreamCreateWithPriority(&build_, cudaStreamNonBlocking, lo);

        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
                persistL2Max_ = (size_t)prop.persistingL2CacheMaxSize;
                maxL2Win_ = (size_t)prop.accessPolicyMaxWindowSize;
                if (persistL2Max_ > 0) {
                    cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persistL2Max_);
                }
            }
        }
    }

    const char *name() const override { return "autolykos2"; }
    std::string launcherGlob() const override { return "mine_ergo_*"; }

    void setPrefetch(int mode) override { mode_ = mode; }
    void setVramCapMiB(int mib) override { vramCapMiB_ = mib; }
    void setDutyPercent(int pct) override {
        if (pct < 10) pct = 10;
        if (pct > 100) pct = 100;
        dutyPercent_ = pct;
    }
    uint64_t lastEffectiveNonces() const override { return lastEffectiveNonces_; }

    size_t memoryBytes(const Job &job) const override {
        const uint32_t N = calcN(job.epoch);
        const uint32_t nVram = computeVramN(N);
        return (size_t)nVram * 32ULL;
    }

    bool servedFromPrefetch() const override { return servedFromPrefetch_; }
    std::string prefetchNote() const override { return note_; }

    bool prefetchReadyFor(const Job &job) const override {
        return nextValid_ && nextHeight_ == (uint32_t)job.epoch &&
               nextN_ == calcN(job.epoch);
    }

    bool prepare(const Job &job) override {
        if (!mine_ || !build_) return false;
        const uint32_t height = (uint32_t)job.epoch;
        const uint32_t N = calcN(job.epoch);
        const uint32_t nVram = computeVramN(N);
        const uint32_t nHost = (N > nVram) ? (N - nVram) : 0u;
        const size_t vramBytes = (size_t)nVram * 32ULL;
        const size_t hostBytes = (size_t)nHost * 32ULL;
        servedFromPrefetch_ = false;

        // Fast swap when full-table prefetch is ready
        if (nHost == 0 && nextValid_ && nextHeight_ == height && nextN_ == N) {
            const cudaError_t e = cudaStreamSynchronize(build_);
            nextValid_ = false;
            if (e == cudaSuccess) {
                resetL2Window();
                releaseHostTail();
                std::swap(dataset_, next_);
                std::swap(datasetCap_, nextCap_);
                n_ = N;
                nVram_ = N;
                nHost_ = 0;
                regime_ = 0;
                kMax_ = 0;
                fm_ = al_make_fastmod(N);
                height_ = height;
                servedFromPrefetch_ = true;
                if (!ensureScratch()) return false;
                updateNote();
                startPrefetch(height + 1);
                return true;
            }
            fprintf(stderr, "[autolykos2] prefetched build failed: %s\n",
                    cudaGetErrorString(e));
        }

        nextValid_ = false;
        resetL2Window();

        // Decide regime early so bucket buffers are released if not needed
        const double tailFrac = (N > 0) ? (double)nHost / (double)N : 0.0;
        const bool wantRegime2 = (nHost > 0 && tailFrac > kRegime2TailThreshold);
        if (!wantRegime2) releaseBuckets();

        // Allocate dedicated GDDR7 portion [0, nVram)
        if (!dataset_ || datasetCap_ != vramBytes) {
            releaseBuffer(&dataset_, &datasetCap_);
            if (cudaMalloc(&dataset_, vramBytes) != cudaSuccess) {
                fprintf(stderr, "[autolykos2] cudaMalloc %.2f GB failed\n",
                        vramBytes / 1e9);
                return false;
            }
            datasetCap_ = vramBytes;
        }

        // Allocate Zero-Copy Pinned DDR5 tail [nVram, N) when split
        if (nHost > 0) {
            if (!hostTailPinned_ || hostTailCap_ != hostBytes) {
                releaseHostTail();
                cudaError_t he = cudaHostAlloc(&hostTailPinned_, hostBytes,
                                               cudaHostAllocMapped);
                if (he == cudaSuccess) {
                    he = cudaHostGetDevicePointer(&dsHost_, hostTailPinned_, 0);
                }
                if (he != cudaSuccess) {
                    fprintf(stderr,
                            "[autolykos2] pinned DDR5 tail (%.0f MiB) unavailable "
                            "(%s) - falling back to pure-VRAM K=0 pruning\n",
                            hostBytes / 1048576.0, cudaGetErrorString(he));
                    releaseHostTail();
                } else {
                    hostTailCap_ = hostBytes;
                }
            }
        } else {
            releaseHostTail();
        }

        n_ = N;
        nVram_ = nVram;
        nHost_ = nHost;
        fm_ = al_make_fastmod(N);

        if (nHost_ == 0) {
            regime_ = 0;
            kMax_ = 0;
        } else if (!dsHost_) {
            regime_ = 2;
            kMax_ = 0;  // pure-VRAM fallback if pinned RAM allocation failed
        } else if (tailFrac <= kRegime2TailThreshold) {
            regime_ = 1;
            kMax_ = 0;
        } else {
            regime_ = 2;
            if (tailFrac <= 0.105) kMax_ = 1;
            else if (tailFrac <= 0.175) kMax_ = 2;
            else kMax_ = 3;
        }

        // Build GDDR7 slice [0, nVram) and Pinned DDR5 tail [nVram, N) in chunks
        if (!buildRangeChunked(dataset_, 0u, nVram_, height)) {
            fprintf(stderr, "[autolykos2] VRAM dataset build failed: %s\n",
                    cudaGetErrorString(cudaGetLastError()));
            return false;
        }
        if (nHost_ > 0 && dsHost_ != nullptr) {
            if (!buildRangeChunked(dsHost_, nVram_, nHost_, height)) {
                fprintf(stderr, "[autolykos2] pinned tail build failed: %s\n",
                        cudaGetErrorString(cudaGetLastError()));
                return false;
            }
        }
        height_ = height;

        if (!ensureScratch()) return false;
        if (regime_ == 2 && !ensureBuckets()) return false;
        if (nHost_ > 0 && dsHost_ != nullptr) applyL2Window();

        updateNote();
        startPrefetch(height + 1);
        return true;
    }

    bool search(const Job &job, uint64_t nonceBase, uint64_t count,
                std::vector<Solution> *out) override {
        lastEffectiveNonces_ = 0;
        if (!dataset_ || !out) return false;
        if (count == 0) return true;
        // Launches use whole blocks. Never silently scan outside a caller's
        // assigned range or drop a partial block at the end.
        if (count % 256 != 0 || count - 1 > UINT64_MAX - nonceBase ||
            count / 256 > 0x7fffffffULL) {
            fprintf(stderr, "[autolykos2] unsupported nonce range\n");
            return false;
        }
        if (!ensureScratch()) return false;

        if (!jobCached_ || memcmp(lastMsg_, job.msg, 32) != 0) {
            if (cudaMemcpyAsync(dMsg_, job.msg, 32, cudaMemcpyHostToDevice, mine_) != cudaSuccess) return false;
            memcpy(lastMsg_, job.msg, 32);
            uint64_t mw[4];
            memcpy(mw, job.msg, 32);
            precomp_ = b2b_make_step1_precomp(mw);
        }
        if (!jobCached_ || memcmp(lastTarget_, job.target, 32) != 0) {
            if (cudaMemcpyAsync(dTarget_, job.target, 32, cudaMemcpyHostToDevice,
                            mine_) != cudaSuccess) return false;
            memcpy(lastTarget_, job.target, 32);
        }
        jobCached_ = true;
        if (cudaMemsetAsync(dCount_, 0, sizeof(uint32_t), mine_) != cudaSuccess) return false;

        const int threads = 256;

        if (regime_ == 0) {
            // Regime 0: Full-VRAM Fast Path (100% valid nonces)
            uint32_t blocks = (uint32_t)(count / threads);
            if (blocks == 0) blocks = 1;
            al_search_fast<<<blocks, threads, 0, mine_>>>(
                dataset_, reinterpret_cast<const uint64_t *>(dMsg_), precomp_,
                nonceBase, fm_, dTarget_, dSol_, dCount_, kMaxSolutions);
            lastEffectiveNonces_ = (uint64_t)blocks * threads;
        } else if (regime_ == 1) {
            // Regime 1: Asymmetric L2-Pinned Split-VRAM (100% valid nonces!)
            uint32_t blocks = (uint32_t)(count / threads);
            if (blocks == 0) blocks = 1;
            al_search_l2split<<<blocks, threads, 0, mine_>>>(
                dataset_, dsHost_, nVram_,
                reinterpret_cast<const uint64_t *>(dMsg_), precomp_,
                nonceBase, fm_, dTarget_, dSol_, dCount_, kMaxSolutions);
            lastEffectiveNonces_ = (uint64_t)blocks * threads;
        } else {
            // Regime 2: H-ZSCP Tail-Bucketed Pruning + PCIe-First Latency Hiding
            if (!ensureBuckets()) return false;
            const uint64_t subBatch = 1ULL << 20;  // 1,048,576 candidates/sub-step (2x fewer syncs)
            uint64_t processed = 0;
            uint64_t totalValid = 0;

            while (processed < count) {
                uint64_t step = count - processed;
                if (step > subBatch) step = subBatch;
                uint32_t fBlocks = (uint32_t)(step / threads);
                if (fBlocks == 0) fBlocks = 1;

                if (cudaMemsetAsync(dBucketCnts_, 0, 4 * sizeof(uint32_t), mine_) != cudaSuccess) return false;
                const uint64_t bn = nonceBase + processed;
                const uint64_t *dMsgW = reinterpret_cast<const uint64_t *>(dMsg_);

                if (kMax_ == 0) {
                    al_hzscp_filter<0><<<fBlocks, threads, 0, mine_>>>(
                        dataset_, dMsgW, precomp_, bn, fm_, nVram_,
                        dB0_, &dBucketCnts_[0], kBucketCap,
                        dB1_, &dBucketCnts_[1], kBucketCap,
                        dB2_, &dBucketCnts_[2], kBucketCap,
                        dB3_, &dBucketCnts_[3], kBucketCap);
                } else if (kMax_ == 1) {
                    al_hzscp_filter<1><<<fBlocks, threads, 0, mine_>>>(
                        dataset_, dMsgW, precomp_, bn, fm_, nVram_,
                        dB0_, &dBucketCnts_[0], kBucketCap,
                        dB1_, &dBucketCnts_[1], kBucketCap,
                        dB2_, &dBucketCnts_[2], kBucketCap,
                        dB3_, &dBucketCnts_[3], kBucketCap);
                } else if (kMax_ == 2) {
                    al_hzscp_filter<2><<<fBlocks, threads, 0, mine_>>>(
                        dataset_, dMsgW, precomp_, bn, fm_, nVram_,
                        dB0_, &dBucketCnts_[0], kBucketCap,
                        dB1_, &dBucketCnts_[1], kBucketCap,
                        dB2_, &dBucketCnts_[2], kBucketCap,
                        dB3_, &dBucketCnts_[3], kBucketCap);
                } else {
                    al_hzscp_filter<3><<<fBlocks, threads, 0, mine_>>>(
                        dataset_, dMsgW, precomp_, bn, fm_, nVram_,
                        dB0_, &dBucketCnts_[0], kBucketCap,
                        dB1_, &dBucketCnts_[1], kBucketCap,
                        dB2_, &dBucketCnts_[2], kBucketCap,
                        dB3_, &dBucketCnts_[3], kBucketCap);
                }

                if (cudaMemcpyAsync(hBucketCnts_, dBucketCnts_, 4 * sizeof(uint32_t),
                                cudaMemcpyDeviceToHost, mine_) != cudaSuccess) return false;
                if (cudaStreamSynchronize(mine_) != cudaSuccess) {
                    fprintf(stderr, "[autolykos2] hzscp filter failed: %s\n",
                            cudaGetErrorString(cudaGetLastError()));
                    return false;
                }

                const uint32_t n0 = std::min(hBucketCnts_[0], kBucketCap);
                const uint32_t n1 = (kMax_ >= 1) ? std::min(hBucketCnts_[1], kBucketCap) : 0u;
                const uint32_t n2 = (kMax_ >= 2) ? std::min(hBucketCnts_[2], kBucketCap) : 0u;
                const uint32_t n3 = (kMax_ >= 3) ? std::min(hBucketCnts_[3], kBucketCap) : 0u;

                if (n0 > 0) {
                    al_hzscp_gather_k0<<<(n0 + threads - 1u) / threads, threads, 0, mine_>>>(
                        dataset_, dB0_, n0, fm_, dTarget_, dSol_, dCount_, kMaxSolutions);
                }
                if (n1 > 0) {
                    al_hzscp_gather_k1<<<(n1 + threads - 1u) / threads, threads, 0, mine_>>>(
                        dataset_, dsHost_, dB1_, n1, fm_, dTarget_, dSol_, dCount_, kMaxSolutions);
                }
                if (n2 > 0) {
                    al_hzscp_gather_k2<<<(n2 + threads - 1u) / threads, threads, 0, mine_>>>(
                        dataset_, dsHost_, dB2_, n2, fm_, dTarget_, dSol_, dCount_, kMaxSolutions);
                }
                if (n3 > 0) {
                    al_hzscp_gather_k3<<<(n3 + threads - 1u) / threads, threads, 0, mine_>>>(
                        dataset_, dsHost_, dB3_, n3, fm_, dTarget_, dSol_, dCount_, kMaxSolutions);
                }

                totalValid += (uint64_t)n0 + n1 + n2 + n3;
                processed += (uint64_t)fBlocks * threads;
            }
            lastEffectiveNonces_ = totalValid;
        }

        if (cudaMemcpyAsync(hCount_, dCount_, sizeof(uint32_t),
                        cudaMemcpyDeviceToHost, mine_) != cudaSuccess) return false;
        if (cudaStreamSynchronize(mine_) != cudaSuccess) {
            fprintf(stderr, "[autolykos2] search failed: %s\n",
                    cudaGetErrorString(cudaGetLastError()));
            return false;
        }
        uint32_t found = *hCount_;

        if (found == 0) return true;
        if (found > kMaxSolutions) {
            fprintf(stderr,
                    "[autolykos2] warning: %u solutions in one batch exceeds "
                    "the %u-solution buffer; %u dropped.\n",
                    found, kMaxSolutions, found - kMaxSolutions);
            found = kMaxSolutions;
        }

        std::vector<AlSolution> host(found);
        if (cudaMemcpyAsync(host.data(), dSol_, sizeof(AlSolution) * found,
                        cudaMemcpyDeviceToHost, mine_) != cudaSuccess) return false;
        if (cudaStreamSynchronize(mine_) != cudaSuccess) return false;
        for (uint32_t i = 0; i < found; i++) {
            Solution s;
            s.nonce = host[i].nonce;
            memcpy(s.hit, host[i].hit, sizeof(s.hit));
            out->push_back(s);
        }
        return true;
    }

    bool verify(const Job &job, const Solution &sol) const override {
        if (!dataset_) return false;
        if (!ensureScratch()) return false;
        jobCached_ = false;
        if (cudaMemcpyAsync(dMsg_, job.msg, 32, cudaMemcpyHostToDevice, mine_) != cudaSuccess) return false;
        al_verify_one_split<<<1, 1, 0, mine_>>>(dataset_, dsHost_, nVram_,
                                                dMsg_, sol.nonce, n_,
                                                dHit_, dVerifyOk_);
        uint64_t hit[4];
        uint32_t ok = 0;
        if (cudaMemcpyAsync(hit, dHit_, 32, cudaMemcpyDeviceToHost, mine_) != cudaSuccess) return false;
        if (cudaMemcpyAsync(&ok, dVerifyOk_, sizeof(uint32_t),
                        cudaMemcpyDeviceToHost, mine_) != cudaSuccess) return false;
        if (cudaStreamSynchronize(mine_) != cudaSuccess) return false;
        if (ok == 0) return false;

        if (memcmp(hit, sol.hit, sizeof(hit)) != 0) return false;
        for (int i = 3; i >= 0; i--) {
            if (hit[i] != job.target[i]) return hit[i] < job.target[i];
        }
        return false;
    }

    void release() override {
        cudaStreamSynchronize(build_);
        nextValid_ = false;
        jobCached_ = false;
        resetL2Window();
        releaseBuffer(&dataset_, &datasetCap_);
        releaseBuffer(&next_, &nextCap_);
        releaseHostTail();
        releaseBuckets();
        n_ = 0;
        nVram_ = 0;
        nHost_ = 0;
        regime_ = 0;
        kMax_ = 0;
    }

    ~Autolykos2() override {
        release();
        if (dMsg_) cudaFree(dMsg_);
        if (dTarget_) cudaFree(dTarget_);
        if (dSol_) cudaFree(dSol_);
        if (dCount_) cudaFree(dCount_);
        if (dHit_) cudaFree(dHit_);
        if (dVerifyOk_) cudaFree(dVerifyOk_);
        if (dBucketCnts_) cudaFree(dBucketCnts_);
        if (hCount_) cudaFreeHost(hCount_);
        if (hBucketCnts_) cudaFreeHost(hBucketCnts_);
        if (mine_) cudaStreamDestroy(mine_);
        if (build_) cudaStreamDestroy(build_);
    }

   private:
    static const uint32_t kMaxSolutions = 256;

    uint32_t computeVramN(uint32_t N) const {
        const size_t fullBytes = (size_t)N * 32ULL;
        if (vramCapMiB_ < 0) return N;  // explicitly full dataset in VRAM

        size_t capBytes = 0;
        if (vramCapMiB_ > 0) {
            capBytes = (size_t)vramCapMiB_ * 1048576ULL;
        } else {
            size_t freeB = 0, totalB = 0;
            if (cudaMemGetInfo(&freeB, &totalB) != cudaSuccess) return N;
            const size_t availB = freeB + datasetCap_ + bucketsBytes_;
            const size_t fullMargin = 128ULL << 20;
            if (availB > fullMargin && fullBytes <= availB - fullMargin) {
                return N;  // Regime 0: fits cleanly in VRAM with headroom
            }
            // WDDM on Windows reserves ~10% in cudaMemGetInfo's freeB while
            // physical dedicated ceiling stays ~850 MiB below totalB (~7300 MiB
            // on 8151 MiB cards). Recover up to 260 MiB cushion while clamping
            // to a device-specific estimate. WDDM residency is not guaranteed.
            const size_t cushion = std::min((size_t)(260ULL << 20), totalB / 32ULL);
            size_t safeDed = availB + cushion;
            const size_t hardMargin = 851ULL << 20;
            if (totalB > hardMargin) {
                safeDed = std::min(safeDed, totalB - hardMargin);
            }
            if (safeDed >= fullBytes) return N;

            // If we will enter Regime 2 (tail > 6.5%), reserve 52 MiB for bucket buffers
            const double estTail = 1.0 - (double)safeDed / (double)fullBytes;
            if (estTail > kRegime2TailThreshold && safeDed > (52ULL << 20)) {
                safeDed -= (52ULL << 20);
            }
            capBytes = safeDed;
        }

        if (fullBytes <= capBytes) return N;
        uint32_t nVram = (uint32_t)(capBytes / 32ULL);
        if (nVram < 1024u) nVram = 1024u;
        if (nVram > N) nVram = N;
        return nVram;
    }

    bool buildRangeChunked(uint4 *out, uint32_t offset, uint32_t count,
                           uint32_t height) {
        const uint32_t chunk = 1u << 23;  // 8,388,608 elements (~260 ms/chunk)
        uint32_t done = 0;
        while (done < count) {
            const uint32_t cur = std::min(chunk, count - done);
            const auto t0 = std::chrono::steady_clock::now();
            al_build_dataset_range<<<(cur + 255u) / 256u, 256, 0, mine_>>>(
                out + (size_t)done * 2, offset + done, cur, height);
            if (cudaStreamSynchronize(mine_) != cudaSuccess) return false;
            done += cur;
            if (dutyPercent_ < 100 && done < count) {
                const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - t0).count();
                const long long pauseUs = (us * (100 - dutyPercent_)) / dutyPercent_;
                if (pauseUs > 1000) {
                    std::this_thread::sleep_for(std::chrono::microseconds(pauseUs));
                }
            }
        }
        return true;
    }

    void applyL2Window() {
        if (!dsHost_ || nHost_ == 0 || persistL2Max_ == 0 || maxL2Win_ == 0) return;
        const size_t tailBytes = (size_t)nHost_ * 32ULL;
        const size_t winBytes = std::min(tailBytes, maxL2Win_);
        float ratio = (float)persistL2Max_ / (float)winBytes;
        if (ratio > 1.0f) ratio = 1.0f;
        if (ratio < 0.01f) ratio = 0.01f;
        cudaStreamAttrValue attr = {};
        attr.accessPolicyWindow.base_ptr = (void *)dsHost_;
        attr.accessPolicyWindow.num_bytes = winBytes;
        attr.accessPolicyWindow.hitRatio = ratio;
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        cudaStreamSetAttribute(mine_, cudaStreamAttributeAccessPolicyWindow, &attr);
        l2WindowActive_ = true;
    }

    void resetL2Window() {
        if (!l2WindowActive_) return;
        cudaStreamAttrValue attr = {};
        attr.accessPolicyWindow.num_bytes = 0;
        cudaStreamSetAttribute(mine_, cudaStreamAttributeAccessPolicyWindow, &attr);
        cudaCtxResetPersistingL2Cache();
        l2WindowActive_ = false;
    }

    void updateNote() {
        char b[256];
        const double vramM = (double)nVram_ * 32.0 / 1048576.0;
        const double hostM = (double)nHost_ * 32.0 / 1048576.0;
        const double tailPct = (n_ > 0) ? 100.0 * (double)nHost_ / (double)n_ : 0.0;
        const double l2M = (l2WindowActive_ ? persistL2Max_ / 1048576.0 : 0.0);

        if (regime_ == 1) {
            snprintf(b, sizeof(b),
                     "L2-Split active: VRAM=%.0f MiB (__ldcs) + "
                     "Pinned host=%.0f MiB (%.2f%%, __ldca, L2 hint %.0f MiB), "
                     "100%% valid nonces%s",
                     vramM, hostM, tailPct, l2M,
                     dutyPercent_ < 100 ? " [eco-duty]" : "");
            note_ = b;
        } else if (regime_ == 2) {
            snprintf(b, sizeof(b),
                     "H-ZSCP tail-bucketed active (K<=%d): VRAM=%.0f MiB + "
                     "Pinned host=%.0f MiB (%.2f%%, L2 hint %.0f MiB), "
                     "reporting ONLY fully-evaluated valid nonces%s",
                     kMax_, vramM, hostM, tailPct, l2M,
                     dutyPercent_ < 100 ? " [eco-duty]" : "");
            note_ = b;
        } else {
            note_.clear();
        }
    }

    void releaseBuffer(uint4 **p, size_t *cap) {
        if (*p) cudaFree(*p);
        *p = nullptr;
        *cap = 0;
    }

    void releaseHostTail() {
        if (hostTailPinned_) cudaFreeHost(hostTailPinned_);
        hostTailPinned_ = nullptr;
        dsHost_ = nullptr;
        hostTailCap_ = 0;
    }

    bool ensureBuckets() {
        if (dB0_ && dB1_ && dB2_ && dB3_) return true;
        cudaMalloc(&dB0_, (size_t)kBucketCap * sizeof(AlSurvK0));
        cudaMalloc(&dB1_, (size_t)kBucketCap * sizeof(AlSurvK1));
        cudaMalloc(&dB2_, (size_t)kBucketCap * sizeof(AlSurvK2));
        cudaMalloc(&dB3_, (size_t)kBucketCap * sizeof(AlSurvK3));
        if (!dB0_ || !dB1_ || !dB2_ || !dB3_) {
            fprintf(stderr, "[autolykos2] bucket allocation failed\n");
            releaseBuckets();
            return false;
        }
        bucketsBytes_ = (size_t)kBucketCap *
            (sizeof(AlSurvK0) + sizeof(AlSurvK1) + sizeof(AlSurvK2) + sizeof(AlSurvK3));
        return true;
    }

    void releaseBuckets() {
        if (dB0_) { cudaFree(dB0_); dB0_ = nullptr; }
        if (dB1_) { cudaFree(dB1_); dB1_ = nullptr; }
        if (dB2_) { cudaFree(dB2_); dB2_ = nullptr; }
        if (dB3_) { cudaFree(dB3_); dB3_ = nullptr; }
        bucketsBytes_ = 0;
    }

    void startPrefetch(uint32_t height) {
        if (mode_ == 0 || regime_ != 0) return;

        const uint32_t N = calcN(height);
        const size_t bytes = (size_t)N * 32ULL;

        if (!next_ || nextCap_ < bytes) {
            if (next_) {
                cudaStreamSynchronize(build_);
                releaseBuffer(&next_, &nextCap_);
            }
            size_t freeB = 0, totalB = 0;
            if (cudaMemGetInfo(&freeB, &totalB) != cudaSuccess) return;
            if (mode_ != 1 && freeB < bytes + kPrefetchHeadroom) {
                note_ = "build-ahead off: needs a second " + gb(bytes) +
                        " GB dataset resident and only " + gb(freeB) +
                        " GB is free";
                return;
            }
            if (cudaMalloc(&next_, bytes) != cudaSuccess) {
                note_ = "build-ahead off: a second " + gb(bytes) +
                        " GB dataset would not allocate";
                return;
            }
            nextCap_ = bytes;
            note_ = "build-ahead on: holding two datasets, " +
                    gb(bytes * 2) + " GB total";
        }

        al_build_dataset<<<(N + 255) / 256, 256, 0, build_>>>(next_, N, height);
        if (cudaGetLastError() != cudaSuccess) return;
        nextValid_ = true;
        nextHeight_ = height;
        nextN_ = N;
    }

    static std::string gb(size_t bytes) {
        char b[32];
        snprintf(b, sizeof(b), "%.2f", bytes / 1e9);
        return b;
    }

    bool ensureScratch() const {
        if (!dMsg_) cudaMalloc(&dMsg_, 32);
        if (!dTarget_) cudaMalloc(&dTarget_, 32);
        if (!dSol_) cudaMalloc(&dSol_, sizeof(AlSolution) * kMaxSolutions);
        if (!dCount_) cudaMalloc(&dCount_, sizeof(uint32_t));
        if (!dHit_) cudaMalloc(&dHit_, 32);
        if (!dVerifyOk_) cudaMalloc(&dVerifyOk_, sizeof(uint32_t));
        if (!dBucketCnts_) cudaMalloc(&dBucketCnts_, 4 * sizeof(uint32_t));
        if (!hCount_)
            cudaHostAlloc(&hCount_, sizeof(uint32_t), cudaHostAllocDefault);
        if (!hBucketCnts_)
            cudaHostAlloc(&hBucketCnts_, 4 * sizeof(uint32_t), cudaHostAllocDefault);
        if (dMsg_ && dTarget_ && dSol_ && dCount_ && dHit_ && dVerifyOk_ &&
            dBucketCnts_ && hCount_ && hBucketCnts_) return true;
        fprintf(stderr, "[autolykos2] scratch allocation failed\n");
        return false;
    }

    uint4 *dataset_ = nullptr;
    size_t datasetCap_ = 0;
    uint4 *hostTailPinned_ = nullptr;
    uint4 *dsHost_ = nullptr;
    size_t hostTailCap_ = 0;
    uint32_t n_ = 0;
    uint32_t nVram_ = 0;
    uint32_t nHost_ = 0;
    int regime_ = 0;
    int kMax_ = 0;

    AlFastMod fm_{};
    B2bStep1Precomp precomp_{};
    uint32_t height_ = 0;
    int vramCapMiB_ = 0;
    int dutyPercent_ = 100;
    uint64_t lastEffectiveNonces_ = ~0ULL;
    size_t persistL2Max_ = 0;
    size_t maxL2Win_ = 0;
    bool l2WindowActive_ = false;

    mutable bool jobCached_ = false;
    mutable uint8_t lastMsg_[32]{};
    mutable uint64_t lastTarget_[4]{};

    uint4 *next_ = nullptr;
    size_t nextCap_ = 0;
    bool nextValid_ = false;
    uint32_t nextHeight_ = 0;
    uint32_t nextN_ = 0;
    int mode_ = -1;
    bool servedFromPrefetch_ = false;
    std::string note_;

    cudaStream_t mine_ = nullptr;
    cudaStream_t build_ = nullptr;

    AlSurvK0 *dB0_ = nullptr;
    AlSurvK1 *dB1_ = nullptr;
    AlSurvK2 *dB2_ = nullptr;
    AlSurvK3 *dB3_ = nullptr;
    size_t bucketsBytes_ = 0;

    mutable uint8_t *dMsg_ = nullptr;
    mutable uint64_t *dTarget_ = nullptr;
    mutable AlSolution *dSol_ = nullptr;
    mutable uint32_t *dCount_ = nullptr;
    mutable uint64_t *dHit_ = nullptr;
    mutable uint32_t *dVerifyOk_ = nullptr;
    mutable uint32_t *dBucketCnts_ = nullptr;
    mutable uint32_t *hCount_ = nullptr;
    mutable uint32_t *hBucketCnts_ = nullptr;
};

}  // namespace

Algorithm *makeAutolykos2() { return new Autolykos2(); }

}  // namespace om
