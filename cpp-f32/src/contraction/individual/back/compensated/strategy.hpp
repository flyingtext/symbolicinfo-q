#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/numeric/number.hpp"
#include <vector>
#include <array>
namespace carrier::optimization {
class PhaseReduction final {
 bool compensated_;
 static Complex plus(const Complex& a,const Complex& b){return {Real(a.real+b.real),Real(a.imag+b.imag)};}
 template<class Access> void finish(std::size_t count,std::size_t lanes,Access at) const {
  if(compensated_){for(;count>1;count=(count+1)/2)for(std::size_t i=0;i<(count+1)/2;++i)for(std::size_t lane=0;lane<lanes;++lane)at(i,lane)=2*i+1<count?plus(at(2*i,lane),at(2*i+1,lane)):at(2*i,lane);}
  else for(std::size_t i=1;i<count;++i)for(std::size_t lane=0;lane<lanes;++lane)at(0,lane)=plus(at(0,lane),at(i,lane));
 }
public:
 explicit PhaseReduction(bool compensated):compensated_(compensated){}
 void accumulate(Complex& sum,Complex& correction,const Complex& value) const {
  if(!compensated_){sum=plus(sum,value);return;}
  const Complex y{Real(value.real-correction.real),Real(value.imag-correction.imag)};
  const auto next=plus(sum,y);
  correction={Real((next.real-sum.real)-y.real),Real((next.imag-sum.imag)-y.imag)};sum=next;
 }
 void reduce(std::vector<Complex>& values) const {finish(values.size(),1,[&](std::size_t i,std::size_t)->Complex&{return values[i];});}
 template<std::size_t N> void reduce(std::vector<std::array<Complex,N>>& values,std::size_t active) const {finish(values.size(),active,[&](std::size_t i,std::size_t lane)->Complex&{return values[i][lane];});}
};
using PhaseReductionStrategy=Strategy<Semantic::individual,Engine::contraction,bool,PhaseReduction>;
class CompensatedPhaseReduction final:public PhaseReductionStrategy {public:PhaseReduction execute(bool) const override{return PhaseReduction(true);}};
class SequentialPhaseReduction final:public PhaseReductionStrategy {public:PhaseReduction execute(bool) const override{return PhaseReduction(false);}};
inline PhaseReduction phase_reduction(const Policy& p){static const CompensatedPhaseReduction stable;static const SequentialPhaseReduction simple;const PhaseReductionStrategy& strategy=p.enabled("0152")?static_cast<const PhaseReductionStrategy&>(stable):simple;return strategy.execute(false);}
}
