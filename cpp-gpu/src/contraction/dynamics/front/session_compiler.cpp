#include <algorithm>
#include "representation/deferred/front/parity-phase-batch/command.hpp"
#include "dynamics/dynamics/front/session-batch-append/strategy.hpp"
#include "carrier/contraction/dynamics/front/session_compiler.hpp"
#include "carrier_state.hpp"

namespace carrier {
Carrier SessionCompiler::compile(const Carrier& source, const std::vector<SessionOperation>& pending) {
    const bool lower=source.is_quantum() && (source.optimizations().enabled("0174") ||
        std::any_of(pending.begin(),pending.end(),[](const auto& op){return std::holds_alternative<DeferredCX>(op);}));
    const auto lowered=lower ? optimization::ParityPhaseBatch::execute(pending,source.circuit().qubits(),source.optimizations()) : std::vector<SessionOperation>{};
    const auto& operations=lower?lowered:pending;
    if (operations.empty()) return source;
    (void)source.dynamics().design();
    auto next = std::make_shared<detail::CarrierState>(*source.state_);
    for (std::size_t i = 0; i < operations.size(); ++i) {
        if(next->representation.is_quantum()) {
            const auto consumed=optimization::session_append(next->optimizations).execute({next->representation.circuit(),operations,i});
            if(consumed){i+=consumed-1;continue;}

        }
        (void)next->dynamics.design();
        std::visit([&](const auto& operation) {
            using T = std::decay_t<decltype(operation)>;
            if constexpr (std::is_same_v<T, Operation> || std::is_same_v<T, SetValue> ||
                          std::is_same_v<T, UpdateValues> || std::is_same_v<T, EraseValue> ||
                          std::is_same_v<T, ClearValues> || std::is_same_v<T, SetBase> ||
                          std::is_same_v<T, ClearOperations> || std::is_same_v<T, IndexValues> ||
                          std::is_same_v<T, PhaseModulation>) {
                if (next->representation.is_quantum()) throw std::logic_error("map commands cannot mutate a quantum circuit; use gate/filter");
            }
            if constexpr (std::is_same_v<T, DeferredCX>) {
                throw std::logic_error("gate requires Carrier::quantum");
            } else if constexpr (std::is_same_v<T, LayerBoundary>) {
                if(!next->representation.is_quantum()) throw std::logic_error("layer requires quantum circuit");
                next->representation.circuit()=next->representation.circuit().end_layer();
            } else if constexpr (std::is_same_v<T, Evolve>) {
                if (operation.cycles < 0) throw std::invalid_argument("cycle count must be nonnegative");
                Integer cycles = operation.cycles;
                if (!operation.iterate && next->dynamics.design().closed_form()) {
                    while (i+1 < operations.size()) {
                        const auto* following = std::get_if<Evolve>(&operations[i+1]);
                        if (!following || following->iterate || following->cycles < 0) break;
                        cycles += following->cycles; ++i;
                    }
                }
                next->dynamics = next->dynamics.evolved(cycles, operation.iterate);
            } else if constexpr (std::is_same_v<T, WritePhase>) next->dynamics = next->dynamics.written(operation.phase);
            else if constexpr (std::is_same_v<T, SetRegister>) next->dynamics = next->dynamics.tagged(operation.value);
            else if constexpr (std::is_same_v<T, AddRegister>) next->dynamics = next->dynamics.register_added(operation.value);
            else if constexpr (std::is_same_v<T, Operation>) next->representation.map() = next->representation.map().apply({operation});
            else if constexpr (std::is_same_v<T, SetValue>) next->representation.map().set(operation.key, operation.value);
            else if constexpr (std::is_same_v<T, UpdateValues>) next->representation.map().update(operation.values);
            else if constexpr (std::is_same_v<T, EraseValue>) next->representation.map().erase(operation.key);
            else if constexpr (std::is_same_v<T, ClearValues>) next->representation.map().clear();
            else if constexpr (std::is_same_v<T, SetBase>) next->representation.map().set_base(operation.value);
            else if constexpr (std::is_same_v<T, ClearOperations>) next->representation.map().clear_operations();
            else if constexpr (std::is_same_v<T, IndexValues>) {
                if (operation.enabled) next->representation.map().index(); else next->representation.map().compact();
            } else if constexpr (std::is_same_v<T, PhaseModulation>) {
                Real angle = operation.multiplier*next->dynamics.phase_raw();
                next->representation.map().modulate(operation.where, Number(Complex{Real(cos(angle)), Real(sin(angle))}), Arithmetic::multiply);
            } else if constexpr (std::is_same_v<T, ObservationRequest>) {
                if (next->representation.is_quantum() && operation.semantics != WeightSemantics::squared_magnitude)
                    throw std::invalid_argument("quantum observation requires Born weights");
                auto distribution = next->representation.is_quantum() ? next->contraction.distribution(next->representation.circuit()) :
                    next->contraction.distribution(next->representation.map(), operation.semantics);
                next->sampling = next->sampling.observed(distribution, operation, next->dynamics.cycles(), next->dynamics.phase_raw());
            } else if constexpr (std::is_same_v<T, PhaseGate>) {
                if (!next->representation.is_quantum()) throw std::logic_error("phase gate requires Carrier::quantum");
                Real angle=operation.multiplier*next->dynamics.phase_raw()+operation.offset;
                next->representation.circuit()=next->representation.circuit().appended(
                    PhasePolynomial{{{0,Real(angle/2)},{detail::bit(operation.target),Real(-angle/2)}}});
            } else if constexpr (std::is_same_v<T, Gate> || std::is_same_v<T, ControlledGate> || std::is_same_v<T, QuantumFilter> ||
                                 std::is_same_v<T, PhasePolynomial> || std::is_same_v<T, WalshDiagonal>) {
                if (!next->representation.is_quantum()) throw std::logic_error("gate/filter requires Carrier::quantum");
                next->representation.circuit() = next->representation.circuit().appended(operation);
            } else if constexpr (std::is_same_v<T, CloseDynamics>) {
                next->dynamics = next->dynamics.closed(operation.options);
                if (!next->representation.is_quantum()) next->representation.map().clear().clear_operations().set_base({});
            }
        }, operations[i]);
    }
    next->representation.compile(next->optimizations);
    return Carrier(next);
}
} // namespace carrier
