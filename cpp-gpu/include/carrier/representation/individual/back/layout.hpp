#pragma once
#include "carrier/common/numeric/number.hpp"
#include <cstddef>

namespace carrier {
// Widths and container counts are platform memory offsets, not simulation integers.
struct Layout {
    std::size_t key_bits = 32;
    std::size_t component_bits = 64;
    std::size_t components = 1;
    Integer key_lower = 0;
    bool adaptive = false;
    bool dense() const noexcept { return key_bits == 0; }
    static Layout automatic() { return {1, 1, 1, 0, true}; }
};
} // namespace carrier
