#define UB_IMPL_DIRECT_ERROR_SCAN
#include <deep_ep/impls/comm/ub_ep_direct.hpp>
static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&ub_direct_error_scan_kernel);
    (void)ptr;
}
