#define UB_IMPL_TN_RELAY_REDUCE
#include <deep_ep/impls/comm/ub_ep_direct.hpp>
static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&ub_tn_relay_reduce_kernel);
    (void)ptr;
}
