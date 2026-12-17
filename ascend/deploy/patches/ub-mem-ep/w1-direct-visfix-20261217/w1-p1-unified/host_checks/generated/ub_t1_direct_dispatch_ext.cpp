#define UB_IMPL_T1_DIRECT_DISP_EXT
#include <deep_ep/impls/comm/ub_ep_direct.hpp>
static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&ub_t1_direct_dispatch_ext_kernel);
    (void)ptr;
}
