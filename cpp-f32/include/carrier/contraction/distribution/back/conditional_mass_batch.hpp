#include "carrier/common/optimization/policy.hpp"
#pragma once
#include "carrier/common/numeric/number.hpp"
#include <array>
#include <optional>
#include <span>
#include <vector>
namespace carrier {
// Sparse conditional pair tiles. All arithmetic is float32; the caller keeps
// rational endpoints for the final sampling decision and ambiguous fallback.
class ConditionalMassBatch final {
public:
    static std::optional<std::vector<std::array<Real,4>>> evaluate(std::span<const Real>,std::size_t width,bool lazy,optimization::Policy policy={});
};
}
