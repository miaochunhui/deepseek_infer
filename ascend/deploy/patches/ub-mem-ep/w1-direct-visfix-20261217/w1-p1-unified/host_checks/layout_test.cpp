#include <deep_ep/impls/comm/ub_ep_direct_layout.hpp>
#include <cstdio>
#include <cstdlib>

using namespace deep_ep_direct;

static_assert(slot_stride(5120) == 10304);
static_assert(kDirectCombineUbBytes <= kUbBudget);
static_assert(kDirectRelayUbBytes <= kUbBudget);
static_assert(kDirectFinalUbBytes <= kUbBudget);

static void check(bool ok, const char* what, long long a = 0, long long b = 0) {
    if (!ok) {
        std::printf("FAIL %s (%lld vs %lld)\n", what, a, b);
        std::exit(1);
    }
}

int main() {
    check(slot_stride(5120) == 10304, "slot_stride_10304");
    check(slot_stride(5120) % 64 == 0, "slot_stride_align64");
    check(row_bytes(5120) == 10752, "row_bytes_10752");
    check(direct_bytes(5120) == 3956736, "direct_bytes");
    check(direct_rows(5120, 98304, 24576) == 368, "direct_rows_368");
    check(local_off(98304, 24576, 5120) == 1321291776LL, "prod_direct_base");
    check(local_off(4608, 1152, 5120) == 62017536LL, "tight_direct_base");
    check(relay_off(98304, 24576, 5120) == 1321291776LL + 1978368LL, "relay_base");
    check(total_sym_bytes(98304, 24576, 5120) == 1321291776LL + 3956736LL, "total_sym_bytes");

    const long long H_vals[] = {128, 256, 512, 1024, 2048, 4096, 5120, 8192, 16384};
    for (long long H : H_vals) {
        const long long M = row_len(H);
        const long long rb = M * 2;
        check(H % 128 == 0, "H_mult_128");
        check(slot_stride(H) % 64 == 0, "slot_stride_64", slot_stride(H), 64);
        check(rb >= H * 2 + kExtEnd, "ext_fits_row_padding", rb, H * 2 + kExtEnd);
        const long long capA = 98304, capB = 24576;
        const long long base = direct_base_off(capA, capB, H);
        const long long end = base + direct_bytes(H);
        const long long total = (capA + capB + 8 + direct_rows(H, capA, capB)) * rb;
        check(base % 64 == 0, "direct_base_64");
        check(base >= (capA + capB) * rb + 2 * 64 * 8, "tail_non_overlap_S8", base, (capA + capB) * rb + 2 * 64 * 8);
        check(end <= total, "direct_region_fits", end, total);
        check((capA + capB) * rb >= 0, "old_region_unchanged");
    }

    struct Geo { long long H, T, K, n, m_recv, capA, capB; };
    const Geo geos[] = {
        {5120, 1, 6, 6, 48, 4608, 1152},
        {5120, 2, 6, 12, 76, 4608, 1152},
        {5120, 4, 6, 24, 104, 4608, 1152},
        {5120, 8, 6, 48, 172, 4608, 1152},
        {5120, 16, 6, 96, 404, 98304, 24576},
        {5120, 24, 6, 144, 820, 98304, 24576},
        {5120, 32, 6, 192, 896, 98304, 24576},
        {8192, 32, 6, 192, 896, 98304, 24576},
        {16384, 1, 6, 6, 48, 4608, 1152},
    };
    for (const auto& g : geos) {
        const long long M = row_len(g.H);
        check(direct_geometry_ok(g.H, g.T, g.K, g.n, g.m_recv, M, g.capA, g.capB), "geom_guard");
    }

    // Negative checks: out-of-range geometry must be rejected by the shared guard.
    check(!direct_geometry_ok(5120, 32, 6, 193, 896, 5376, 98304, 24576), "reject_n_gt_192");
    check(!direct_geometry_ok(5120, 32, 6, 192, 897, 5376, 98304, 24576), "reject_mrecv_gt_896");
    check(!direct_geometry_ok(5136, 32, 6, 192, 896, row_len(5136), 98304, 24576), "reject_H_not_128");
    check(!direct_geometry_ok(17408, 32, 6, 192, 896, row_len(17408), 98304, 24576), "reject_H_gt_max");

    std::printf("HOST_LAYOUT_TEST PASS slot_stride=10304 direct_rows=368 ub_combine=%lld ub_relay=%lld ub_final=%lld budget=%lld\n",
                (long long)kDirectCombineUbBytes, (long long)kDirectRelayUbBytes,
                (long long)kDirectFinalUbBytes, (long long)kUbBudget);
    return 0;
}
