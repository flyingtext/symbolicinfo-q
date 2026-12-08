#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/representation/deferred/middle/product_state_sum.hpp"
#include "carrier/contraction/distribution/back/factor_contraction.hpp"
namespace carrier::optimization {
class ComponentStrategy:public StageAction<Semantic::deferred,Engine::contraction> {
public:
 virtual std::optional<ProductStateSum> product(const QuantumCircuit&,std::size_t,Policy) const=0;
 virtual std::optional<Number> mass(const FactorContraction&,const std::vector<Integer>&,const Integer&,const Integer&) const=0;
 virtual std::optional<FactorContraction> contract(const FactorContraction&,const std::set<Integer>&,std::size_t,std::size_t,const Integer&) const=0;
};
class IndependentComponents final:public ComponentStrategy {
public:
 std::optional<ProductStateSum> product(const QuantumCircuit&,std::size_t,Policy) const override;
 std::optional<Number> mass(const FactorContraction&,const std::vector<Integer>&,const Integer&,const Integer&) const override;
 std::optional<FactorContraction> contract(const FactorContraction&,const std::set<Integer>&,std::size_t,std::size_t,const Integer&) const override;
};
class JointContraction final:public ComponentStrategy {
public:
 std::optional<ProductStateSum> product(const QuantumCircuit&,std::size_t,Policy) const override {return {};}
 std::optional<Number> mass(const FactorContraction&,const std::vector<Integer>&,const Integer&,const Integer&) const override {return {};}
 std::optional<FactorContraction> contract(const FactorContraction&,const std::set<Integer>&,std::size_t,std::size_t,const Integer&) const override {return {};}
};
inline const ComponentStrategy& component_strategy(const Policy& p){static const IndependentComponents split;static const JointContraction joint;return p.enabled("0015")?static_cast<const ComponentStrategy&>(split):joint;}
}
