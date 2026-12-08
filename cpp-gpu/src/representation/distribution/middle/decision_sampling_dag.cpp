#include "carrier/representation/distribution/middle/decision_sampling_dag.hpp"
#include "representation/individual/back/numeric-bit-operations/strategy.hpp"
#include <algorithm>
#include <array>
#include <functional>
#include <map>
#include <tuple>
namespace carrier {
Real DecisionSamplingDag::probability_zero(std::size_t bit, const Integer &mask,
                                           const Integer &pattern) const {
    const optimization::NumericBitOperations bits(optimizations_);
    if (bit >= qubits_ || mask < 0 || pattern < 0 || (mask >> qubits_) != 0 || (pattern & mask) != pattern ||
        bits.test(mask, bit))
        throw std::invalid_argument("invalid sampling DAG conditional assignment");
    std::vector<unsigned char> fixed(qubits_);
    for (std::size_t q = 0; q < qubits_; ++q)
        if (bits.test(mask, q))
            fixed[q] = bits.test(pattern, q) ? 2 : 1;
    // A shared binary exponent per branch pair keeps all probability arithmetic
    // float32 without underflow from long chains of constrained free variables.
    struct Mass {
        std::array<Real, 2> value{};
        int exponent = 0;
    };
    std::vector<Mass> mass(nodes_.size());
    for (std::size_t id = 0; id < nodes_.size(); ++id) {
        const auto &node = nodes_[id];
        auto &out = mass[id];
        if (node.level == qubits_)
            out = {{node.weight, node.weight}, node.exponent};
        else if (fixed[node.level])
            out = mass[fixed[node.level] == 1 ? node.low : node.high];
        else {
            const auto &low = mass[node.low];
            const auto &high = mass[node.high];
            const bool low_zero = low.value[0] == 0 && low.value[1] == 0;
            const bool high_zero = high.value[0] == 0 && high.value[1] == 0;
            out.exponent = low_zero    ? high.exponent
                           : high_zero ? low.exponent
                                       : std::max(low.exponent, high.exponent);
            auto l = [&](unsigned b) { return std::ldexp(low.value[b], low.exponent - out.exponent); };
            auto h = [&](unsigned b) { return std::ldexp(high.value[b], high.exponent - out.exponent); };
            if (node.level == bit)
                out.value = {l(0), h(1)};
            else
                for (unsigned b = 0; b < 2; ++b)
                    out.value[b] = Real(0.5) * l(b) + Real(0.5) * h(b);
            const Real maximum = std::max(out.value[0], out.value[1]);
            if (maximum > 0) {
                int shift = 0;
                std::frexp(maximum, &shift);
                for (auto &value : out.value)
                    value = std::ldexp(value, -shift);
                out.exponent += shift;
            }
        }
    }
    const auto &m = mass[root_].value;
    if (!(m[0] + m[1] > 0) || !std::isfinite(m[0] + m[1]))
        throw std::runtime_error("invalid sampling DAG mass");
    return m[0] / (m[0] + m[1]);
}
} // namespace carrier

namespace carrier {
DecisionSamplingDag::Step DecisionSamplingDag::step(std::size_t bit, std::size_t id) const {
    if (bit >= qubits_)
        throw std::out_of_range("sampling DAG bit outside scope");
    const auto &node = ordered_.at(id);
    if (node.level == bit)
        return {node.probability, node.low, node.high};
    return {Real(0.5), id, id};
}
} // namespace carrier
