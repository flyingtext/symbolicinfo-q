#include <bit>
#include "carrier/contraction/deferred/middle/lifting/phase_slice.hpp"
#include "carrier/contraction/deferred/back/slice_binding.hpp"
#include "carrier/common/execution/workspace_budget.hpp"
namespace carrier {
bool PhaseSliceLifting::profitable(const Integer& support_width, const Integer& exact_terms,
    const Integer& work, const optimization::Policy& policy, PhaseRejection* reason) {
    if(reason)*reason=PhaseRejection::none;
    auto reject=[&](PhaseRejection value){if(reason)*reason=value;return false;};
    if (support_width < 0 || exact_terms < 0 || work < 0)
        throw std::invalid_argument("negative phase slice cost input");
    if (support_width >= std::numeric_limits<std::size_t>::digits) return reject(PhaseRejection::address_width);
    const Integer cells = Integer(1) << detail::index(support_width);
    // Account conservatively for the spectrum, map nodes, keys and Number values.
    const Integer bytes = cells * (sizeof(Real) + sizeof(Number) + sizeof(Integer) + 8 * sizeof(void*));
    if (cells * (exact_terms+1) > work * 8) return reject(PhaseRejection::cost);
    if (bytes > WorkspaceBudget::automatic(policy) / 4) return reject(PhaseRejection::workspace);
    return true;
}
CarrierSlice PhaseSliceLifting::apply(const CarrierSlice& source) {
    return CarrierSlice::diagonal(source.boundary(), phase_slice_diagonal(source), source.context(),
        source.scale(), source.residual(), source.origin());
}
}
