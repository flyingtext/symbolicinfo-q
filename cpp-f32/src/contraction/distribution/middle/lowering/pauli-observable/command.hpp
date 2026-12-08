#pragma once
#include "carrier/contraction/distribution/middle/observable.hpp"
#include <array>
#include <span>
namespace carrier::observable {
struct Plan {
    std::vector<std::array<Number,4>> product; // I, X, Y, Z at the input boundary
    std::vector<Gate> gates;
    std::vector<bool> real_prefix;
};
struct PrefixPlan {std::vector<Real> z,readout;};
std::optional<PrefixPlan> prefix_plan(const Plan&);
std::optional<Plan> lower(const QuantumCircuit&);
}

namespace carrier::observable {
struct Phase {Integer mask; Number cosine,sine;};
struct Reset {Integer mask,basis;};
using Step=std::variant<Gate,Phase,Reset>;
std::optional<std::vector<Step>> lower_steps(std::span<const QuantumOperation>,optimization::Policy);
}
