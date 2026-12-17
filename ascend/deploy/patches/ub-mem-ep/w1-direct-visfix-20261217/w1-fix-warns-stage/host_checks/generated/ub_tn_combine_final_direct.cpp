#define UB_IMPL_TN_COMB_FINAL_DIRECT
#include <deep_ep/impls/comm/ub_ep_direct.hpp>
static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&ub_tn_combine_final_direct_kernel);
    (void)ptr;
}
