#include <bit>
#include "carrier/contraction/deferred/middle/lowering/phase_slice.hpp"
#include "carrier/contraction/deferred/middle/lifting/phase_slice.hpp"
#include <set>
#include <atomic>
namespace carrier {
namespace {
std::array<std::array<std::atomic<std::size_t>, static_cast<std::size_t>(PhaseRejection::count)>,3> outcomes{};
std::array<std::atomic<std::size_t>,3> errors{};
std::optional<PhaseLoweringResult> lower_phase(
    std::span<const QuantumOperation> operations, const Integer& qubits, optimization::Policy policy, std::size_t* scanned, Integer first_operation, PhaseRejection& reason) {
    auto reject=[&](PhaseRejection value)->std::optional<PhaseLoweringResult>{reason=value;return {};};
    if (first_operation < 0) throw std::invalid_argument("negative source operation offset");
    if(scanned) *scanned=0;
    if (!policy.enabled("0176")) return reject(PhaseRejection::disabled);
    if (operations.empty()) return reject(PhaseRejection::empty);
    // Avoid building a CX matrix or looking up the memory budget at every ordinary gate.
    if (!std::holds_alternative<PhasePolynomial>(operations.front())) {
        const auto* gate = std::get_if<Gate>(&operations.front());
        if (!gate || gate->targets().size() != 2 || !gate->monomial()) return reject(PhaseRejection::unsupported_start);
    }
    PhasePolynomial accumulated;
    std::vector<Integer> support;
    std::size_t consumed = 0;
    std::map<Integer, Integer> rows;
    std::set<Integer> touched;
    const auto cx = Gate::cx(0, 1, policy).matrix();
    std::vector<std::size_t> residual_indices;
    Integer work = 0;
    Real magnitude = 0;
    auto row = [&](const Integer& q) -> Integer {
        auto it = rows.find(q);
        return it == rows.end() ? detail::bit(q) : it->second;
    };
    auto transform = [&](Integer mask) {
        if (mask < 0 || (mask >> detail::index(qubits)) != 0)
            throw std::out_of_range("phase slice mask outside register");
        Integer mapped = 0;
        while (mask != 0) {
            Integer q = boost::multiprecision::lsb(mask);
            mapped ^= row(q);
            touched.insert(q);
            mask &= mask - 1;
        }
        return mapped;
    };
    for (const auto& op : operations) {
        if (const auto* phase = std::get_if<PhasePolynomial>(&op)) {
            for (const auto& [mask, a] : phase->angles) {
                (void)Number(a);
                using std::abs;
                const Real size=abs(a);
                if(size>std::numeric_limits<Real>::max()/2-magnitude)return reject(PhaseRejection::magnitude_overflow);
                magnitude+=size;
                accumulated.angles[transform(mask)] += a;
                ++work;
            }
            for (const auto& [mask, a] : phase->exact_angles) {
                auto& value = accumulated.exact_angles[transform(mask)];
                value = value + a;
                ++work;
            }
        } else if (const auto* gate = std::get_if<Gate>(&op);
                   gate && gate->targets().size() == 2 && gate->matrix() == cx) {
            const auto& c = gate->targets()[0];
            const auto& t = gate->targets()[1];
            if (c >= qubits || t >= qubits) throw std::out_of_range("phase slice target outside register");
            rows[t] = row(t) ^ row(c);
            touched.insert(c); touched.insert(t);
            residual_indices.push_back(consumed);
        } else break;
        ++consumed;
        if(scanned) *scanned=consumed;
        // A local trial must not turn into a whole-register materialization.
        if (touched.size() > 16) return reject(PhaseRejection::support_limit);
    }
    if (consumed==0) return reject(PhaseRejection::unsupported_start);
    if (work < 4) return reject(PhaseRejection::too_few_terms);
    Integer support_mask = 0;
    for (const auto& [mask, value] : accumulated.angles) { (void)value; support_mask |= mask; }
    for (const auto& [mask, value] : accumulated.exact_angles) { (void)value; support_mask |= mask; }
    while (support_mask != 0) {
        support.emplace_back(boost::multiprecision::lsb(support_mask));
        support_mask &= support_mask - 1;
    }
    if (!PhaseSliceLifting::profitable(Integer(support.size()), Integer(accumulated.exact_angles.size()), work, policy, &reason)) return {};
    bool identity = true;
    for (const auto& [q, r] : rows) if (r != detail::bit(q)) identity = false;
    std::vector<Integer> targets(touched.begin(), touched.end());
    std::map<Integer, Integer> local;
    SliceBoundary boundary;
    for (std::size_t i = 0; i < targets.size(); ++i) {
        local.emplace(targets[i], Integer(i));
        boundary.inputs.push_back({Integer(i), targets[i]});
        boundary.outputs.push_back({Integer(targets.size()+i), targets[i]});
    }
    auto remap = [&](Integer mask) {
        Integer result = 0;
        while (mask != 0) {
            Integer wire = boost::multiprecision::lsb(mask);
            result |= detail::bit(local.at(wire)); mask &= mask - 1;
        }
        return result;
    };
    PhasePolynomial localized;
    for (const auto& [mask, value] : accumulated.angles) localized.angles.emplace(remap(mask), value);
    for (const auto& [mask, value] : accumulated.exact_angles) localized.exact_angles.emplace(remap(mask), value);
    std::vector<QuantumOperation> residual;
    if (!identity) for (auto index : residual_indices) {
        const auto& gate = std::get<Gate>(operations[index]);
        residual.emplace_back(Gate::cx(local.at(gate.targets()[0]), local.at(gate.targets()[1]), policy));
    }
    SliceOrigin origin;
    for (std::size_t i = 0; i < consumed; ++i) origin.operations.emplace_back(first_operation + i);
    return PhaseLoweringResult{consumed, CarrierSlice::phase(std::move(boundary), std::move(localized),
        SliceContext{policy}, 1, std::move(residual), std::move(origin))};
}
} // namespace
void PhaseSliceLowering::record(PhaseTrialStage stage,PhaseRejection reason) {
    outcomes.at(static_cast<std::size_t>(stage)).at(static_cast<std::size_t>(reason)).fetch_add(1,std::memory_order_relaxed);
}
PhaseTrialStatistics PhaseSliceLowering::statistics(PhaseTrialStage stage) {
    PhaseTrialStatistics result;
    const auto index=static_cast<std::size_t>(stage);
    for(std::size_t i=0;i<result.outcomes.size();++i)result.outcomes[i]=outcomes.at(index)[i].load(std::memory_order_relaxed);
    result.errors=errors.at(index).load(std::memory_order_relaxed);
    return result;
}
std::optional<PhaseLoweringResult> PhaseSliceLowering::apply(std::span<const QuantumOperation> operations,
    const Integer& qubits, optimization::Policy policy, std::size_t* scanned, Integer first_operation, PhaseTrialStage stage) {
    const auto index=static_cast<std::size_t>(stage);
    auto& counters=outcomes.at(index);
    PhaseRejection reason=PhaseRejection::none;
    try {
        auto result=lower_phase(operations,qubits,policy,scanned,std::move(first_operation),reason);
        counters[static_cast<std::size_t>(reason)].fetch_add(1,std::memory_order_relaxed);
        return result;
    } catch(...) {errors.at(index).fetch_add(1,std::memory_order_relaxed);throw;}
}

}
