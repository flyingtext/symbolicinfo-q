#pragma once
#include "carrier/common/numeric/number.hpp"
#include <span>
#include "carrier/common/optimization/policy.hpp"
#include <vector>
namespace carrier {
// Tiling changes traversal between cells, never the k-order within a dot product.
std::vector<Number> local_matrix_product(std::span<const Number> after,std::span<const Number> before,std::size_t dimension,optimization::Policy policy = {});
}
