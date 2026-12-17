#define UB_IMPL_DIRECT_BACK_META
#include <deep_ep/impls/comm/ub_ep_direct.hpp>
static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&ub_direct_back_meta_kernel);
    (void)ptr;
}
