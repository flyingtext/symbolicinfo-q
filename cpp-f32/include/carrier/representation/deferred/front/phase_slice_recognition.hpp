#pragma once
#include "carrier/common/circuit/registry.hpp"
namespace carrier {
class PhaseSliceRecognition final {
public:
    static std::optional<circuit::Candidate> apply(std::span<const QuantumOperation>,const Integer&,optimization::Policy,std::size_t*);
};
}
