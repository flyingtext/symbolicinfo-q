#pragma once
#include "carrier/common/circuit/registry.hpp"
namespace carrier { std::optional<circuit::Candidate> recognize_component_algebra(std::span<const QuantumOperation>,const Integer&,optimization::Policy,std::size_t*); }
