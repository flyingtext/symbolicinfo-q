#pragma once
#include "carrier/contraction/individual/back/diagonal_mixer_kernel.hpp"
namespace carrier {
namespace optimization {class BuildPhaseMass;}
// Immutable Born-mass tree for a workspace-bounded phase contraction.
// Leaves use physical key order; internal nodes are high-bit prefix masses.
class PhaseMassPlan final {
public:
    static std::shared_ptr<const PhaseMassPlan> compile(const QuantumCircuit&,const std::vector<Predicate>&,optimization::Policy policy={});
    Real mass(const Predicate&) const;
    std::array<Real,2> split(const Predicate&,const Integer& bit) const;
    const std::vector<Real>& masses() const {return masses_;}
    std::size_t nodes() const {return masses_.size()-1;}
private:
    friend class optimization::BuildPhaseMass;
    static std::shared_ptr<const PhaseMassPlan> compile_impl(const QuantumCircuit&,const std::vector<Predicate>&,optimization::Policy);
    optimization::Policy optimizations_;
    std::size_t width_=0;
    std::vector<Real> masses_;
    Real subcube(const Integer& mask,const Integer& pattern) const;
};
}
