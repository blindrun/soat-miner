// Offline regression: block 500012 plus a fixed range with an easier target.
// Full and mapped modes must agree. Filtered modes may return a subset.
#include <array>
#include <memory>
#include <set>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>
#include <string>
#include <cuda_runtime.h>
#include "core/algo.h"

namespace om {
Algorithm *makeAutolykos2();
}

static void hex2bin(const char *hex, uint8_t *out, int n) {
    for (int i = 0; i < n; i++) {
        unsigned v = 0;
        sscanf(hex + i * 2, "%2x", &v);
        out[i] = (uint8_t)v;
    }
}

static void hexToLimbs(const char *hex, uint64_t limb[4]) {
    for (int l = 0; l < 4; l++) {
        uint64_t v = 0;
        for (int j = 0; j < 16; j++) {
            unsigned d = 0;
            sscanf(hex + (3 - l) * 16 + j, "%1x", &d);
            v = (v << 4) | d;
        }
        limb[l] = v;
    }
}

static int failures = 0;
static void check(bool ok, const char *what) {
    printf("  [%-4s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) failures++;
}

int main() {
    using namespace om;
    if (cudaSetDeviceFlags(cudaDeviceMapHost) != cudaSuccess) return 1;

    // Ergo mainnet block 500012
    Job job{};
    hex2bin("21098a45fe5ec2e9b1087e8b248e810a770fe0200a1f8a211ace97faa9813e7b", job.msg, 32);
    job.epoch = 500012;
    const uint64_t wantNonce = 0x1232002a7deb44c0ULL;
    uint64_t wantHit[4];
    hexToLimbs("0000000000001fa822c756eef06389799c10c7c1d06868eb29c75214e0a7aab1", wantHit);
    job.valid = true;

    memcpy(job.target, wantHit, sizeof(wantHit));
    for (int i = 0; i < 4; i++) { if (++job.target[i] != 0) break; }


    Job easy = job;
    easy.target[0] = easy.target[1] = easy.target[2] = 0;
    easy.target[3] = 0x0040000000000000ULL;
    const uint64_t begin = wantNonce - 16384;
    const uint64_t count = 131072;
    using Hit = std::array<uint64_t, 4>;
    std::map<uint64_t, Hit> reference;
    const int caps[] = {-1, 1950, 1880, 1760, 1640};
    const char *modes[] = {"", "L2-Split", "K<=1", "K<=2", "K<=3"};
    for (int i = 0; i < 5; ++i) {
        std::unique_ptr<Algorithm> algo(makeAutolykos2());
        algo->setPrefetch(0);
        algo->setVramCapMiB(caps[i]);
        if (!algo->prepare(job)) return 1;
        const auto note = algo->prefetchNote();
        printf("cap %d MiB: %s\n", caps[i], note.c_str());
        if (i && note.find(modes[i]) == std::string::npos) return 1;
        std::vector<Solution> wins;
        check(algo->search(easy, begin, 0, &wins) && wins.empty() &&
              algo->lastEffectiveNonces() == 0, "empty range");
        check(!algo->search(easy, begin, 257, &wins) && wins.empty(),
              "reject partial block");
        check(!algo->search(easy, UINT64_MAX - 1, 256, &wins) && wins.empty(),
              "reject wrapped range");
        check(!algo->search(easy, begin, count, nullptr), "reject null output");
        if (i < 2) {
            if (!algo->search(job, wantNonce - 2048, 4096, &wins)) return 1;
            check(wins.size() == 1 && wins[0].nonce == wantNonce &&
                  memcmp(wins[0].hit, wantHit, sizeof(wantHit)) == 0 &&
                  algo->verify(job, wins[0]), "known block hit");
            Job boundary = job;
            memcpy(boundary.target, wantHit, sizeof(wantHit));
            if (!wins.empty()) check(!algo->verify(boundary, wins[0]), "strict target");
            wins.clear();
        }
        if (!algo->search(easy, begin, count, &wins)) return 1;
        const auto evaluated = algo->lastEffectiveNonces();
        check(i < 2 ? evaluated == count : evaluated > 0 && evaluated < count,
              "evaluated count");
        check(!wins.empty() && wins.size() < 256 && wins.size() <= evaluated,
              "nonempty results below the solution buffer limit");
        std::set<uint64_t> seen;
        for (auto &win : wins) {
            if (win.nonce < begin || win.nonce >= begin + count ||
                !seen.insert(win.nonce).second || !algo->verify(easy, win)) return 1;
            Hit h{};
            memcpy(h.data(), win.hit, sizeof(win.hit));
            if (!i) reference.emplace(win.nonce, h);
            else {
                const auto it = reference.find(win.nonce);
                if (it == reference.end() || it->second != h) return 1;
            }
        }
        if (i == 1) check(seen.size() == reference.size(), "complete set");
        if (!wins.empty()) {
            Solution bad = wins.front();
            bad.hit[0] ^= 1;
            check(!algo->verify(easy, bad), "reject altered hit");
        }
        printf("%zu unique results checked\n", seen.size());
    }
    printf("%d failed checks\n", failures);
    return failures ? 1 : 0;
}
