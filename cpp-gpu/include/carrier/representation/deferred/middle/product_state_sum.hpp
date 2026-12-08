#pragma once
#include "carrier/representation/deferred/front/quantum_circuit.hpp"
#include <array>
#include "carrier/common/numeric/exact_complex.hpp"
namespace carrier::optimization {class IndependentComponents;struct ProductMergeRequest;class MergeProportionalProducts;class MergeIdenticalProducts;}
namespace carrier {
// Exact sum of separable terms. A representation budget declines the whole
// attempt; no term or nonzero coefficient is truncated.
class ProductStateSum final {
public:
    static std::optional<ProductStateSum> compile(const QuantumCircuit&,std::size_t max_terms=16,optimization::Policy policy={});
    Number amplitude(const Integer&) const;
    Number mass(const Integer& mask,const Integer& pattern) const;
    std::array<Real,2> exact_conditional_split(const Integer& mask,const Integer& pattern,std::size_t bit) const;
    std::size_t terms() const {return terms_.size();}
private:
    friend class optimization::IndependentComponents;
    static std::optional<ProductStateSum> compile_product(const QuantumCircuit&,std::size_t,optimization::Policy);
    friend struct optimization::ProductMergeRequest;
    friend class optimization::MergeProportionalProducts;
    friend class optimization::MergeIdenticalProducts;
    Rational exact_mass(const Integer& mask,const Integer& pattern) const;
    friend class ProductMassSource;
    struct Term { Number scale=1; std::vector<std::array<Number,2>> wires; };
    bool merge_terms(std::vector<Term>,std::size_t max_terms,bool proportional);
    optimization::Policy optimizations_;
    std::size_t qubits_=0;
    std::vector<Term> terms_;
};
}
