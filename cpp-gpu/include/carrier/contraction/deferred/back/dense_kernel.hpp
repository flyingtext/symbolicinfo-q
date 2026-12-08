#pragma once
#include "carrier/contraction/deferred/back/dense-address-projection/strategy.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/numeric/number.hpp"
#include "carrier/common/numeric/tensor_facts.hpp"
#include <memory>
#include <optional>
#include <array>
#include <span>
#include <vector>
namespace carrier {
// Immutable local address program. All native integers below are bounded array
// addresses, never simulation keys or numeric coefficients.
class DenseKernel final {
public:
    using Scopes=std::vector<std::vector<Integer>>;
    static std::shared_ptr<const DenseKernel> compile(const Scopes&,const Integer& eliminated,std::size_t max_axes=10,optimization::Policy policy = {});
    const std::vector<Integer>& output_scope() const {return output_;}
    const std::vector<std::size_t>& input_sizes() const {return sizes_;}
    std::size_t output_size() const {return dimension_/2;}
    std::size_t units() const;
    std::array<std::size_t,2> source_pair(std::size_t output) const;
    TensorFacts execute(std::span<const std::span<const Number>> inputs,std::span<Number> output,
        std::span<const TensorFacts> facts={},optimization::Policy policy = {}) const;
    Number cell(std::span<const std::span<const Number>> inputs,std::size_t output,optimization::Policy policy={}) const;
private:
    template<std::size_t Arity> TensorFacts run(std::span<const std::span<const Number>>,std::span<Number>,std::span<const TensorFacts>,bool,optimization::Policy) const;
    std::optional<TensorFacts> packed(std::span<const std::span<const Number>>,std::span<Number>,bool,optimization::Policy) const;
    std::vector<Integer> output_;
    std::vector<std::size_t> sizes_;
    optimization::AddressPlan projection_;
    std::size_t dimension_=0,axis_=0;
};
}
