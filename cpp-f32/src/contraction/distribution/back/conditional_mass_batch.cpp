#include "carrier/contraction/distribution/back/conditional_mass_batch.hpp"
#include "contraction/distribution/back/conditional-gpu/strategy.hpp"
namespace carrier {
std::optional<std::vector<std::array<Real,4>>> ConditionalMassBatch::evaluate(std::span<const Real> input,std::size_t width,bool lazy,optimization::Policy policy) {
    return optimization::conditional_strategy(policy).execute({input,width,lazy,policy});
}
}
