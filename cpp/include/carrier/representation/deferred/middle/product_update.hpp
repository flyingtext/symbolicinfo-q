#pragma once
#include "carrier/representation/deferred/middle/circuit_structure.hpp"
namespace carrier {
struct ProductUpdatePattern { Number identity,product;std::size_t assignment; };
std::optional<ProductUpdatePattern> product_update_pattern(std::span<const QuantumOperation>);
struct ProductUpdate { Number identity,product;std::vector<structure::Matrix2> factors; };
std::optional<ProductUpdate> product_update(std::span<const QuantumOperation>,std::size_t);
}
