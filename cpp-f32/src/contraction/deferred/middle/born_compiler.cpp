#include "carrier/contraction/deferred/middle/born_compiler.hpp"

namespace carrier {
namespace {
Integer support(const Predicate& event,const Integer& mask) {
    if (event.is_all() || event.is_empty()) return 0;
    if (const auto* cube=std::get_if<Subcube>(&event.data())) return Integer(cube->mask&mask);
    if (const auto* parity=std::get_if<Parity>(&event.data())) return Integer(parity->mask&mask);
    return mask; // Range/modulo predicates conservatively depend on all wires.
}
}
QuantumCircuit BornCompiler::compile(const QuantumCircuit& source,const std::vector<Predicate>& conditions) {
    const Integer mask=(Integer(1)<<detail::index(source.qubits()))-1;
    Integer active=0,coherent=0;
    for (const auto& condition:conditions) active|=support(condition,mask);
    std::vector<QuantumOperation> retained;
    for (auto it=source.operations().rbegin();it!=source.operations().rend();++it) {
        const auto* control=std::get_if<ControlledGate>(&*it);
        const auto* gate=control?&control->kernel():std::get_if<Gate>(&*it);
        if (gate) {
            Integer targets=0;
            for (const auto& q:control?control->support():gate->targets()) targets|=detail::bit(q);
            if ((active&targets)==0) continue; // U† I U = I.
            const bool diagonal=gate->diagonal(), monomial=gate->monomial();
            if (diagonal && (coherent&targets)==0) continue;
            retained.push_back(*it); active|=targets;
            // Monomial gates preserve Z-diagonal observables; generic rotations
            // can introduce X/Y components on every local wire.
            if (!diagonal && (!monomial || (coherent&targets)!=0)) coherent|=targets;
        } else if (const auto* phase=std::get_if<PhasePolynomial>(&*it)) {
            PhasePolynomial needed;
            for (const auto& [character,angle]:phase->angles) {
                // exp(i theta Z_mask) commutes with an observable that commutes
                // with each Z in mask. The global character always cancels.
                if ((character&coherent)==0) continue;
                needed.angles.emplace(character,angle); active|=character;
            }
            for(const auto& [character,angle]:phase->exact_angles) if((character&coherent)!=0) {
                needed.exact_angles.emplace(character,angle);active|=character;
            }
            if (!needed.angles.empty() || !needed.exact_angles.empty()) retained.emplace_back(std::move(needed));
        } else if (const auto* filter=std::get_if<QuantumFilter>(&*it)) {
            if (filter->event.is_all()) continue;
            retained.push_back(*it); active|=support(filter->event,mask);
        } else {
            const auto& diagonal=std::get<WalshDiagonal>(*it);
            retained.push_back(*it); // General diagonal weights are not unitary.
            for (const auto& [character,value]:diagonal.coefficients)
                if (!value.is_zero()) active|=character;
        }
    }
    auto result=source.with_operations({});
    std::reverse(retained.begin(),retained.end());
    return result.appended_many(std::move(retained));
}
} // namespace carrier
