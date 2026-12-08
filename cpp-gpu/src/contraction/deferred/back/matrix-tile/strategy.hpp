#pragma once
#include "carrier/common/optimization/policy_bound_strategy.hpp"
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/contraction/deferred/back/local_matrix_product.hpp"
namespace carrier::optimization {
struct MatrixProductRequest {std::span<const Number> after,before;std::size_t dimension;Policy policy{};};
using MatrixProductStrategy=Strategy<Semantic::deferred,Engine::contraction,MatrixProductRequest,std::vector<Number>>;
class TiledMatrixProduct final : public MatrixProductStrategy {
public: std::vector<Number> execute(MatrixProductRequest) const override;
};
class SerialMatrixProduct final : public MatrixProductStrategy {
public: std::vector<Number> execute(MatrixProductRequest) const override;
};
inline PolicyBoundStrategy<MatrixProductStrategy,MatrixProductRequest,std::vector<Number>> matrix_product(const Policy& policy) {
 static const TiledMatrixProduct tiled;static const SerialMatrixProduct serial;
 return {policy.enabled("0154")?static_cast<const MatrixProductStrategy&>(tiled):serial,policy};
}
}
