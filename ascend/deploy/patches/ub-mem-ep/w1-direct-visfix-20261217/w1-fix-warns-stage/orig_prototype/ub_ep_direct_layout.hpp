#pragma once

// W1 P1 isolated direct-combine layout contract (host- and device-shareable, no Ascend headers).
//
// Baseline: DeepEP-Ascend-ub950-capfix-c2b-cap768c-p1b (ub_ep.py 1cfafbd9, ub_ep_tn.hpp 98fc93ee).
// All constants here are pure C++17 so host g++ can evaluate/static_assert the same layout that
// the JIT devices kernels in ub_ep_direct.hpp consume. Flag UB950_EP_COMBINE_DIRECT defaults off.

#include <cstdint>

namespace deep_ep_direct {

constexpr int64_t kMaxN = 192;          // n = T*K fast_tn limit (matches ub_ep_tn.hpp kMaxN)
constexpr int64_t kMaxT = 64;           // T limit (matches ub_ep_tn.hpp kMaxT)
constexpr int64_t kMaxK = 128;          // K bound used for static UB sizing (T=1 n<=64, T>1 n<=192)
constexpr int64_t kMaxRecv = 896;       // m_recv fast_tn limit
constexpr int64_t kMaxS = 8;            // board size
constexpr int64_t kMaxH = 16384;        // direct-path H guard
constexpr int64_t kTile = 128;          // bf16 columns per SIMD tile (same as existing combine_final)
constexpr int64_t kMaxNFast = 192;      // direct inbox row slots per kind (local/relay)

// Direct mailbox slot row: [bf16 payload H*2 bytes | 64 B meta]. stride = H*2 + 64.
constexpr int64_t kMetaBytes = 64;
constexpr int64_t kMetaSeqOff = 0;      // uint64 seq
constexpr int64_t kMetaRidOff = 8;      // uint32 orig rid
constexpr int64_t kMetaSrcOff = 12;     // uint16 writer board-local rank
constexpr int64_t kMetaKindOff = 14;    // uint16 1=local(origin0), 2=relay(origin1)
constexpr int64_t kMetaFlagsOff = 16;   // uint32 bit0=valid, rest 0

// 64 B combine extension inside the existing row padding (old slot tail stays [H*2, H*2+16)).
// extension starts at slot_start + kExtOff so its 64 B read is 32 B aligned and fits H%128==0 rows.
constexpr int64_t kExtOff = 32;
constexpr int64_t kExtBytes = 64;
constexpr int64_t kExtRidOff = 0;       // uint32 orig_rid
constexpr int64_t kExtKindOff = 4;      // uint32 route_kind: 0 invalid / 1 local(own board) / 2 remote(relay)
constexpr int64_t kExtNeedOff = 8;      // uint32 remote_need: twin_need selector on relay board
constexpr int64_t kExtEnd = kExtOff + kExtBytes;

constexpr int64_t align64(int64_t v) { return (v + 63) & ~static_cast<int64_t>(63); }

// Matches UBMemEPBuffer._row_len(hidden) (bf16 elements per row, 512 B aligned).
constexpr int64_t row_len(int64_t H) { return (H + 8 + 255) / 256 * 256; }
constexpr int64_t row_bytes(int64_t H) { return row_len(H) * 2; }
constexpr int64_t slot_stride(int64_t H) { return H * 2 + kMetaBytes; }
constexpr int64_t direct_bytes(int64_t H, int64_t n_fast_max = kMaxNFast) {
    return 2 * n_fast_max * slot_stride(H);
}
constexpr int64_t direct_base_off(int64_t capA, int64_t capB, int64_t H) {
    return (capA + capB + 8) * row_bytes(H);  // appended after the existing 8-row flags/meta tail
}
constexpr int64_t direct_rows(int64_t H, int64_t /*capA*/, int64_t /*capB*/, int64_t n_fast_max = kMaxNFast) {
    const int64_t rb = row_bytes(H);
    return (direct_bytes(H, n_fast_max) + rb - 1) / rb;
}
constexpr int64_t local_off(int64_t capA, int64_t capB, int64_t H) {
    return direct_base_off(capA, capB, H);
}
constexpr int64_t relay_off(int64_t capA, int64_t capB, int64_t H, int64_t n_fast_max = kMaxNFast) {
    return direct_base_off(capA, capB, H) + n_fast_max * slot_stride(H);
}
constexpr int64_t total_sym_bytes(int64_t capA, int64_t capB, int64_t H, int64_t n_fast_max = kMaxNFast) {
    return direct_base_off(capA, capB, H) + 2 * n_fast_max * slot_stride(H);
}

// Geom guard shared by Python cache construction and host layout test.
constexpr bool direct_geometry_ok(int64_t H, int64_t T, int64_t K, int64_t n, int64_t m_recv,
                                  int64_t M, int64_t capA, int64_t capB) {
    return H > 0 && H <= kMaxH && (H % 128) == 0 && T >= 1 && T <= kMaxT && K >= 1 && K <= kMaxK
        && n == T * K && n <= kMaxN && m_recv > 0 && m_recv <= kMaxRecv
        && M == row_len(H) && M * 2 >= H * 2 + kExtEnd
        && T * 8 <= H * 4
        && (slot_stride(H) % 64) == 0 && (row_bytes(H) % 64) == 0
        && (direct_base_off(capA, capB, H) % 64) == 0
        && (8 * row_bytes(H) >= 2 * kMaxS * 64)
        && (direct_base_off(capA, capB, H) + direct_bytes(H) <= (capA + capB + 8) * row_bytes(H)
            + direct_rows(H, capA, capB) * row_bytes(H));
}

// Static UB sizing (bytes). Device kernels assert against kUbBudget; bisheng compile is still a later gate.
constexpr int64_t kDirectCombineUbBytes = align64(kMaxH * 2 + kMetaBytes);            // 32832
constexpr int64_t kDirectRelayRowsBytes = kMaxK * kTile * 2;                          // 32768
constexpr int64_t kDirectRelayUbBytes = align64(kDirectRelayRowsBytes) + align64(kTile * 4);
constexpr int64_t kDirectFinalUbBytes = align64(kMaxK * kTile * 2) + align64(kTile * 4)
                                         + align64(kTile * 2) + align64(kTile * 2);
constexpr int64_t kUbBudget = 64 * 1024;

// ---- Baseline geometry assertions (H=5120, production and tight96) ----
static_assert(slot_stride(5120) == 10304, "direct mailbox slot stride for H=5120 must be 10304 B");
static_assert(slot_stride(5120) % 64 == 0, "slot_stride must be 64 B aligned");
static_assert((5120 * 2) % 64 == 0, "payload bytes must be 64 B aligned");
static_assert(kMetaBytes == 64 && kMetaSeqOff == 0 && kMetaRidOff == 8 && kMetaSrcOff == 12
              && kMetaKindOff == 14 && kMetaFlagsOff == 16, "mailbox meta layout drifted");
static_assert(kExtOff % 32 == 0 && kExtEnd <= 256, "extension must fit the minimum 256 B row padding for H%128==0");
static_assert(row_bytes(5120) == 10752, "row bytes H=5120 must be 10752 B (M=5376)");
static_assert(direct_bytes(5120) == 3956736, "direct inbox bytes must be 3,956,736 B");
static_assert(direct_rows(5120, 98304, 24576) == 368, "direct region must occupy 368 appended rows");
static_assert(local_off(98304, 24576, 5120) == 1321291776, "production direct_base must be 1,321,291,776 B");
static_assert(local_off(4608, 1152, 5120) == 62017536, "tight96 direct_base must be 62,017,536 B");
static_assert(relay_off(98304, 24576, 5120) == 1321291776 + 1978368, "relay_slot base must follow local_slot");
static_assert(relay_off(98304, 24576, 5120) % 64 == 0, "relay_slot base must be 64 B aligned");
static_assert(total_sym_bytes(98304, 24576, 5120) == 1321291776 + 3956736, "direct region end mismatch");
static_assert(local_off(98304, 24576, 5120) % 64 == 0, "direct_base must be 64 B aligned");
static_assert(local_off(98304, 24576, 5120) >= (98304 + 24576) * 10752 + 2 * 64 * 4,
              "direct inbox must not overlap existing flags/meta tail (S=4)");
static_assert(local_off(98304, 24576, 5120) >= (98304 + 24576) * 10752 + 2 * 64 * 8,
              "direct inbox must not overlap existing flags/meta tail (S=8 worst case)");
static_assert(8 * row_bytes(5120) >= 2 * 64 * kMaxS, "flags+meta must stay inside the 8-row tail");
static_assert(direct_geometry_ok(5120, 32, 6, 192, 896, row_len(5120), 98304, 24576),
              "production fast_tn geometry failed direct guard");
static_assert(direct_geometry_ok(5120, 1, 6, 6, 48, row_len(5120), 4608, 1152),
              "tight fast_t1 geometry failed direct guard");
static_assert(direct_geometry_ok(5120, 2, 3, 6, 48, row_len(5120), 4608, 1152),
              "T=2 geometry failed direct guard");

// ---- UB budgets ----
static_assert(kDirectCombineUbBytes == kMaxH * 2 + kMetaBytes, "combine UB size changed");
static_assert(kDirectCombineUbBytes <= kUbBudget, "direct combine kernel UB exceeds 64 KiB budget");
static_assert(kDirectRelayUbBytes <= kUbBudget, "relay_reduce kernel UB exceeds 64 KiB budget");
static_assert(kDirectFinalUbBytes <= kUbBudget, "combine_final_direct kernel UB exceeds 64 KiB budget");
static_assert(kMaxT * 8 <= kMaxH * 4, "status row must hold T uint64 entries");

}  // namespace deep_ep_direct
