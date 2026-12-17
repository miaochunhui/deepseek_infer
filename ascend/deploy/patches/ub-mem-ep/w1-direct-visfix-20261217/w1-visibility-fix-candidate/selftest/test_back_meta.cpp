// W1 direct metadata visibility host selftest.
// Compiles the patched UB_IMPL_DIRECT_BACK_META kernel with the host simulation stubs and calls
// ub_direct_back_meta_kernel directly, comparing rid_back/kind_back against an independent oracle
// that reads perm/order_back/valid_back and recv_pad extensions from GM. It also verifies that the
// SIMT body performs no GM asc_ldcg loads and that MTE2 stages all four inputs.
#define UB_IMPL_DIRECT_BACK_META
#include <deep_ep/impls/comm/ub_ep_direct.hpp>

#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {
using namespace deep_ep_direct;

struct Case {
    const char* name;
    int64_t m_recv;
    int64_t n;
    int64_t H;
    int64_t M;
};

int64_t align32(int64_t v) { return (v + 31) & ~static_cast<int64_t>(31); }
int64_t vb_pad_of(int64_t m_recv) { return ((m_recv + 31) / 32) * 32; }

int run_case(const Case& c) {
    const int64_t m_recv = c.m_recv;
    const int64_t row_bytes = c.M * 2;
    const int64_t vb_pad = vb_pad_of(m_recv);
    const int64_t perm_bytes = align32(m_recv * 8);

    std::vector<uint8_t> recv_pad(static_cast<size_t>(m_recv * row_bytes), 0x5Au);
    std::vector<int64_t> perm(static_cast<size_t>(m_recv), -1);
    std::vector<int64_t> order_back(static_cast<size_t>(m_recv), -1);
    std::vector<uint8_t> valid(static_cast<size_t>(vb_pad), 0xEEu);
    std::vector<int32_t> rid_back(static_cast<size_t>(m_recv), 0x7f7f7f7f);
    std::vector<int32_t> kind_back(static_cast<size_t>(m_recv), 0x7f7f7f7f);

    // Deterministic row extensions with both valid and malformed rid/kind combinations.
    for (int64_t r = 0; r < m_recv; ++r) {
        int32_t erid;
        uint32_t ekind;
        switch (r % 8) {
            case 0: erid = -1; ekind = 1U; break;
            case 1: erid = static_cast<int32_t>(c.n); ekind = 2U; break;
            case 2: erid = 0; ekind = 0U; break;
            case 3: erid = 0; ekind = 3U; break;
            default:
                erid = static_cast<int32_t>((r * 5 + 1) % c.n);
                ekind = (r % 2) ? 1U : 2U;
                break;
        }
        uint32_t eneed = static_cast<uint32_t>(r & 1);
        uint8_t* e = recv_pad.data() + r * row_bytes + c.H * 2 + kExtOff;
        std::memcpy(e + kExtRidOff, &erid, sizeof(erid));
        std::memcpy(e + kExtKindOff, &ekind, sizeof(ekind));
        std::memcpy(e + kExtNeedOff, &eneed, sizeof(eneed));
    }

    // Deterministic valid/order/perm mapping plus deliberate negative/out-of-range entries.
    for (int64_t j = 0; j < m_recv; ++j) {
        valid[static_cast<size_t>(j)] = (j % 11 == 0) ? 0u : ((j % 13 == 0) ? 2u : 1u);
        int64_t pos = (j * 37 + 11) % m_recv;
        order_back[static_cast<size_t>(j)] = pos;
        perm[static_cast<size_t>(pos)] = (pos * 13 + 7) % m_recv;
        if (j % 17 == 2) order_back[static_cast<size_t>(j)] = -1;
        if (j % 19 == 3) order_back[static_cast<size_t>(j)] = m_recv + 1;
        if (j % 23 == 4) {
            order_back[static_cast<size_t>(j)] = j;
            perm[static_cast<size_t>(j)] = -1;
        }
        if (j % 29 == 5) {
            order_back[static_cast<size_t>(j)] = j;
            perm[static_cast<size_t>(j)] = m_recv + 2;
        }
    }

    g_simt_ldcg_calls = 0;
    g_ddr_barrier_calls = 0;
    g_gm2ub_calls = 0;
    g_gm2ub_bursts = 0;
    g_gm2ub_bytes = 0;
    g_gm2ub_strided_bursts = 0;

    ub_direct_back_meta_kernel(
        recv_pad.data(),
        reinterpret_cast<uint8_t*>(perm.data()),
        reinterpret_cast<uint8_t*>(order_back.data()),
        valid.data(),
        reinterpret_cast<uint8_t*>(rid_back.data()),
        reinterpret_cast<uint8_t*>(kind_back.data()),
        m_recv, c.n, c.H, c.M);

    const uint64_t expect_bursts = static_cast<uint64_t>(m_recv) + 3ULL;
    const uint64_t expect_bytes = static_cast<uint64_t>(2 * perm_bytes + vb_pad + m_recv * kBackMetaExtStride);
    int failures = 0;
    if (g_simt_ldcg_calls != 0) {
        std::cerr << "[" << c.name << "] FAIL simt asc_ldcg calls=" << g_simt_ldcg_calls << " expected=0\n";
        ++failures;
    }
    if (g_ddr_barrier_calls != 1) {
        std::cerr << "[" << c.name << "] FAIL ddr barriers=" << g_ddr_barrier_calls << " expected=1\n";
        ++failures;
    }
    if (g_gm2ub_calls != 4 || g_gm2ub_bursts != expect_bursts || g_gm2ub_bytes != expect_bytes
        || g_gm2ub_strided_bursts != static_cast<uint64_t>(m_recv)) {
        std::cerr << "[" << c.name << "] FAIL mte2 staging calls=" << g_gm2ub_calls
                  << " bursts=" << g_gm2ub_bursts << "/" << expect_bursts
                  << " bytes=" << g_gm2ub_bytes << "/" << expect_bytes
                  << " strided_bursts=" << g_gm2ub_strided_bursts << "/" << m_recv << "\n";
        ++failures;
    }

    // Independent oracle: follow the original semantic mapping from GM inputs.
    for (int64_t j = 0; j < m_recv; ++j) {
        int32_t exp_rid = -1;
        int32_t exp_kind = 0;
        if (valid[static_cast<size_t>(j)] != 0) {
            const int64_t pos = order_back[static_cast<size_t>(j)];
            if (pos >= 0 && pos < m_recv) {
                const int64_t r = perm[static_cast<size_t>(pos)];
                if (r >= 0 && r < m_recv) {
                    const uint8_t* e = recv_pad.data() + r * row_bytes + c.H * 2 + kExtOff;
                    int32_t erid = 0;
                    uint32_t ekind = 0;
                    std::memcpy(&erid, e + kExtRidOff, sizeof(erid));
                    std::memcpy(&ekind, e + kExtKindOff, sizeof(ekind));
                    if (erid >= 0 && erid < c.n && (ekind == 1U || ekind == 2U)) {
                        exp_rid = erid;
                        exp_kind = static_cast<int32_t>(ekind);
                    }
                }
            }
        }
        if (rid_back[static_cast<size_t>(j)] != exp_rid) {
            if (failures < 8)
                std::cerr << "[" << c.name << "] FAIL j=" << j << " rid=" << rid_back[j]
                          << " expected=" << exp_rid << "\n";
            ++failures;
        }
        if (kind_back[static_cast<size_t>(j)] != exp_kind) {
            if (failures < 8)
                std::cerr << "[" << c.name << "] FAIL j=" << j << " kind=" << kind_back[j]
                          << " expected=" << exp_kind << "\n";
            ++failures;
        }
    }
    if (failures == 0)
        std::cout << "BACK_META_CASE_PASS name=" << c.name << " m_recv=" << m_recv
                  << " n=" << c.n << " H=" << c.H << " M=" << c.M << "\n";
    return failures;
}
}  // namespace

int main() {
    const Case cases[] = {
        {"small_4", 4, 8, 128, 256},
        {"typical_144_H5120", 144, 24, 5120, 5376},
        {"full_896_H5120", 896, 192, 5120, 5376},
        {"mid_160_H5120", 160, 32, 5120, 5376},
        {"small_32_H256", 32, 8, 256, 512},
    };
    int total_fail = 0;
    for (const auto& c : cases)
        total_fail += run_case(c);
    std::cout << "BACK_META_HOST_SELFTEST cases=" << (sizeof(cases) / sizeof(cases[0]))
              << " failed=" << total_fail << "\n";
    return total_fail == 0 ? 0 : 1;
}
