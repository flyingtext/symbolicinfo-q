#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/representation/deferred/front/operations.hpp"
namespace carrier::optimization {
// Inputs have already passed signed-residue normalization and register bounds.
struct ModuloLoweringRequest { const Integer& modulus; const Integer& residue; };
using ModuloLoweringStrategy = Strategy<Semantic::deferred, Engine::representation,
    ModuloLoweringRequest, std::optional<Subcube>>;
class PowerOfTwoModulo final : public ModuloLoweringStrategy {
public:
    std::optional<Subcube> execute(ModuloLoweringRequest r) const override {
        if (r.modulus <= 0) return {};
        const Integer mask = r.modulus - 1;
        if ((r.modulus & mask) != 0) return {};
        return Subcube{mask, r.residue};
    }
};
class GeneralModulo final : public ModuloLoweringStrategy {
public:
    std::optional<Subcube> execute(ModuloLoweringRequest) const override { return {}; }
};
inline const ModuloLoweringStrategy& modulo_lowering(const Policy& policy) {
    static const PowerOfTwoModulo bits;
    static const GeneralModulo automaton;
    return policy.enabled("0004") ? static_cast<const ModuloLoweringStrategy&>(bits) : automaton;
}
}
