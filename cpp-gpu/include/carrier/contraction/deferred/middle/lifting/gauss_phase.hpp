#pragma once
#include "carrier/contraction/deferred/middle/lifting/gauss_sum.hpp"
#include "carrier/representation/deferred/front/quantum_circuit.hpp"
#include <array>

namespace carrier {
class GaussPhasePlan final {
public:
    enum class Use { amplitude, probability };
    static bool has_boundaries(const QuantumCircuit&,optimization::Policy);
    static std::shared_ptr<const GaussPhasePlan> compile(const QuantumCircuit&,
        optimization::Policy,Use,bool compare_cost=true);
    Number amplitude(const Integer& key) const;
    Real marginal(const Integer& mask,const Integer& pattern) const;
    std::array<Real,2> sampling_split(const Integer& mask,const Integer& pattern,std::size_t bit) const;
    std::size_t rank() const {return rank_;}
    std::size_t terms() const {return terms_;}

private:
    struct ScaledMass {Real value=0;int exponent=0;};
    ScaledMass mass(const Integer& mask,const Integer& pattern,std::string_view query) const;
    ScaledMass clifford_mass(const Integer& mask,const Integer& pattern) const;
    std::optional<std::vector<std::pair<Integer,bool>>> support_;
    std::vector<std::size_t> check_pivots_;
    std::vector<Integer> rows_,output_rows_;
    Integer offsets_=0,output_offsets_=0,post_h_=0;
    std::vector<std::array<std::size_t,3>> suffix_;
    GaussQuadratic quadratic_{0};
    std::vector<Complex> coefficients_;
    std::vector<Integer> characters_;
    Complex global_{1,0};
    std::size_t rank_=0,terms_=0;
};
}
