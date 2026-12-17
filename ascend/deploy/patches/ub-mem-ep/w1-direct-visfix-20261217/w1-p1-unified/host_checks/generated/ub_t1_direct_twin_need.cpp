#define UB_IMPL_T1_DIRECT_TWIN_NEED
#include <deep_ep/impls/comm/ub_ep_direct.hpp>
static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&ub_t1_direct_twin_need_kernel);
    (void)ptr;
}
