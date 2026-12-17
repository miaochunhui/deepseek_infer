#include <cassert>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <vector>
#define UB_IMPL_TN_DIRECT_DISP_SENDER
#include <deep_ep/impls/comm/ub_ep_direct.hpp>
int main() {
  constexpr int64_t H = 128, M = 256, n = 3, E = 16, E_r = 4, S = 2, board = 0;
  constexpr int64_t row_bytes = M * 2;
  std::vector<uint8_t> own((n + 1) * row_bytes, 0xCC);
  std::vector<int64_t> topk = {0, 4, 12};
  std::vector<uint8_t> rk(n + 2, 0xAA);
  ub_tn_direct_dispatch_sender_kernel(reinterpret_cast<uint8_t*>(topk.data()),
      own.data(), rk.data(), n, 1, n, H, M, E, E_r, board, S);
  const int64_t ext_off = H * 2 + deep_ep_direct::kExtOff;
  const uint32_t exp_rid[3] = {0, 1, 2};
  const uint32_t exp_kind[3] = {1, 1, 2};
  const uint32_t exp_need[3] = {0, 0, 1};
  for (int r = 0; r < n; ++r) {
    const uint8_t* e = own.data() + r * row_bytes + ext_off;
    uint32_t rid, kind, need;
    std::memcpy(&rid, e + deep_ep_direct::kExtRidOff, 4);
    std::memcpy(&kind, e + deep_ep_direct::kExtKindOff, 4);
    std::memcpy(&need, e + deep_ep_direct::kExtNeedOff, 4);
    assert(rid == exp_rid[r] && kind == exp_kind[r] && need == exp_need[r]);
    for (int i = 12; i < deep_ep_direct::kExtBytes; ++i) assert(e[i] == 0);
  }
  assert(rk[0] == 1 && rk[1] == 1 && rk[2] == 2 && rk[3] == 0xAA && rk[4] == 0xAA);
  for (int i = 0; i < row_bytes; ++i) assert(own[n * row_bytes + i] == 0xCC);
  std::printf("HOST_WRITE_EXT_CHECK verdict=PASS rows=%ld\n", (long)n);
  return 0;
}
