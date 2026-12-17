#define UB_IMPL_DIRECT_ERROR_SCAN_V2
#include <deep_ep/impls/comm/ub_ep_direct.hpp>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>

static int failures = 0;
static void expect_eq(const char* name, int64_t got, int64_t want) {
    if (got != want) { std::printf("FAIL %s got=%lld want=%lld\n", name, (long long)got, (long long)want); ++failures; }
}
static int64_t ref_scan(const std::vector<int32_t>& a, int64_t na,
                        const std::vector<int32_t>& b, int64_t nb,
                        const std::vector<int32_t>& c, int64_t nc) {
    int64_t add = 0;
    for (int64_t i = 0; i < na; ++i) add += (a[(size_t)i] != 0);
    for (int64_t i = 0; i < nb; ++i) add += (b[(size_t)i] != 0);
    for (int64_t i = 0; i < nc; ++i) add += (c[(size_t)i] != 0);
    return add;
}
static void run_case(const char* name, int64_t T, int64_t m, int pattern, int64_t init, int64_t repeat) {
    std::vector<int32_t> tok((size_t)(T > 0 ? T : 0)), rel((size_t)(T > 0 ? T : 0)), route((size_t)(m > 0 ? m : 0));
    uint32_t st = (uint32_t)(0x9e3779b9u ^ (uint32_t)(T * 131 + m * 17 + pattern * 7));
    auto nxt = [&]() { st ^= st << 13; st ^= st >> 17; st ^= st << 5; return st; };
    for (int64_t i = 0; i < T; ++i) {
        if (pattern == 0) { tok[(size_t)i] = 0; rel[(size_t)i] = 0; }
        else if (pattern == 1) { tok[(size_t)i] = (int32_t)(i + 1); rel[(size_t)i] = -(int32_t)(i + 1); }
        else if (pattern == 2) { tok[(size_t)i] = ((i % 7) == 0) ? -2 : 0; rel[(size_t)i] = ((i % 11) == 0) ? 3 : 0; }
        else { tok[(size_t)i] = (int32_t)(nxt() % 5 == 0 ? nxt() | 1u : 0); rel[(size_t)i] = (int32_t)(nxt() % 3 == 0 ? 7 : 0); }
    }
    for (int64_t i = 0; i < m; ++i) {
        if (pattern == 0) route[(size_t)i] = 0;
        else if (pattern == 1) route[(size_t)i] = 1;
        else if (pattern == 2) route[(size_t)i] = ((i % 13) == 0) ? -1 : 0;
        else route[(size_t)i] = (int32_t)(nxt() % 6 == 0 ? 1 : 0);
    }
    int64_t ref = ref_scan(tok, T, rel, T, route, m);
    int64_t bad = init;
    int64_t tok_p = (int64_t)(uintptr_t)(tok.empty() ? nullptr : tok.data());
    int64_t rel_p = (int64_t)(uintptr_t)(rel.empty() ? nullptr : rel.data());
    int64_t route_p = (int64_t)(uintptr_t)(route.empty() ? nullptr : route.data());
    for (int64_t r = 0; r < repeat; ++r) {
        ub_direct_error_scan_v2_kernel((uint8_t*)(uintptr_t)tok_p, (uint8_t*)(uintptr_t)rel_p, T,
                                       (uint8_t*)(uintptr_t)&bad, (uint8_t*)(uintptr_t)route_p, m);
    }
    char label[160]; std::snprintf(label, sizeof(label), "%s_T%lld_m%lld_pat%d", name, (long long)T, (long long)m, pattern);
    expect_eq(label, bad, init + repeat * ref);
}
int main() {
    const int64_t Ts[] = {0, 1, 7, 127, 128, 129, 2047, 2048, 2049, 5000};
    const int64_t Ms[] = {0, 1, 17, 2048, 4099};
    for (int64_t T : Ts) for (int64_t m : Ms) for (int pat = 0; pat < 4; ++pat) {
        run_case("scan", T, m, pat, 0, 1);
    }
    run_case("monotonic", 3000, 2500, 3, 5, 3);
    run_case("negative_vals", 10, 10, 2, 100, 2);
    run_case("no_write_zero", 0, 0, 0, 42, 1);
    if (g_gm2ub_calls == 0) { std::printf("FAIL mte2_not_called\n"); ++failures; }
    if (g_ddr_barrier_calls == 0) { std::printf("FAIL ddr_barrier_not_called\n"); ++failures; }
    int64_t tmp = 0;
    std::vector<int32_t> one = {0};
    ub_direct_error_scan_v2_kernel((uint8_t*)one.data(), (uint8_t*)one.data(), 1, (uint8_t*)&tmp, (uint8_t*)one.data(), 1);
    if (g_ddr_barrier_calls == 0) { std::printf("FAIL no_ddr_barrier\n"); ++failures; }
    if (failures == 0) { std::printf("HOST_KERNEL_SELFTEST PASS cases_checked\n"); return 0; }
    std::printf("HOST_KERNEL_SELFTEST FAIL failures=%d\n", failures);
    return 1;
}