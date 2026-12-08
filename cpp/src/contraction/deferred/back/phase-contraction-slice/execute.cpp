#include <bit>
#include "carrier/common/execution/workspace_budget.hpp"
#include "carrier/contraction/deferred/back/slice_binding.hpp"
namespace carrier {
Factor phase_slice_diagonal(const CarrierSlice& slice) {
    const auto& payload = std::get<PhaseSlicePayload>(slice.payload());
    const auto& support_ = payload.support;
    const auto& phase_ = payload.phase;
    const auto& policy_ = slice.context().policy;
    constexpr bool conjugated = false;
    const Integer count = Integer(1) << support_.size();
    const Integer bytes = count * (sizeof(Real) + sizeof(Number) + sizeof(Integer) + 8*sizeof(void*));
    if (support_.size() >= std::numeric_limits<std::size_t>::digits ||
        bytes > WorkspaceBudget::automatic(policy_) / 4)
        throw std::length_error("phase slice workspace budget exceeded");
    const std::size_t cells = detail::index(count);
    Factor factor;
    for (const auto& q : support_) factor.variables.push_back(slice.boundary().inputs.at(detail::index(q)).variable);
    std::vector<Real> spectrum(cells);
    auto index = [&](const Integer& mask) {
        std::size_t local = 0;
        for (std::size_t i = 0; i < support_.size(); ++i)
            if ((mask & detail::bit(support_[i])) != 0) local |= std::size_t(1) << i;
        return local;
    };
    PhasePolynomial symbolic;
    symbolic.exact_angles=phase_.exact_angles;
    for (const auto& [mask, a] : phase_.angles) {
        if(symbolic.exact_angles.count(mask))symbolic.angles.emplace(mask,a);
        else spectrum[index(mask)] += a;
    }
    std::vector<std::pair<std::size_t,Complex>> exact;
    for(const auto& [mask,value]:symbolic.trigonometric_terms(policy_))exact.emplace_back(index(mask),value);
    for (std::size_t stride = 1; stride < cells; stride *= 2)
        for (std::size_t base = 0; base < cells; base += stride * 2)
            for (std::size_t j = 0; j < stride; ++j) {
                Real a = spectrum[base + j], b = spectrum[base + j + stride];
                spectrum[base + j] = a + b;
                spectrum[base + j + stride] = a - b;
            }
    using std::cos; using std::sin;
    for (std::size_t x = 0; x < cells; ++x) {
        const Real angle = conjugated ? Real(-spectrum[x]) : spectrum[x];
        Number value(Complex{Real(cos(angle)), Real(sin(angle))});
        for(const auto& [mask,z]:exact) {
            const bool negative=(std::popcount(x&mask)%2)!=0;
            value=value*Number(Complex{z.real,(negative!=conjugated)?Real(-z.imag):z.imag});
        }
        factor.entries.emplace_hint(factor.entries.end(), Integer(x),std::move(value));
    }
    return factor;
}
}
