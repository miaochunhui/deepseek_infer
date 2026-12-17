#define UB_IMPL_TN_DIRECT_DISP_SENDER
#include <deep_ep/impls/comm/ub_ep_direct.hpp>
static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&ub_tn_direct_dispatch_sender_kernel);
    (void)ptr;
}
