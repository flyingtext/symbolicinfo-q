#pragma once
#include "representation/individual/back/numeric-bit-operations/strategy.hpp"
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/representation/deferred/back/factor_graph.hpp"
#include <numeric>
namespace carrier::optimization {
struct BoundarySupport {std::size_t count;const std::vector<Number>& matrix;};
using BoundarySupportStrategy=Strategy<Semantic::deferred,Engine::representation,BoundarySupport,std::vector<std::size_t>>;
class PreservedGateWires final : public BoundarySupportStrategy {
public: std::vector<std::size_t> execute(BoundarySupport r) const override {
 std::vector<std::size_t> changed;const auto dimension=std::size_t(1)<<r.count;
 bool diagonal=true;for(std::size_t out=0;out<dimension && diagonal;++out)for(std::size_t in=0;in<dimension;++in)if(out!=in && !r.matrix[out*dimension+in].is_zero()){diagonal=false;break;}if(diagonal)return changed;
 for(std::size_t q=0;q<r.count;++q){bool preserved=true;for(std::size_t out=0;out<dimension && preserved;++out)for(std::size_t in=0;in<dimension;++in)if(((out^in)&(std::size_t(1)<<q)) && !r.matrix[out*dimension+in].is_zero()){preserved=false;break;}if(!preserved)changed.push_back(q);}return changed;
}
};
class SeparateGateWires final : public BoundarySupportStrategy {
public: std::vector<std::size_t> execute(BoundarySupport r) const override {std::vector<std::size_t> changed(r.count);std::iota(changed.begin(),changed.end(),0);return changed;}
};
inline const BoundarySupportStrategy& gate_boundary(const Policy& policy){static const PreservedGateWires shared;static const SeparateGateWires separate;return policy.enabled("0012")?static_cast<const BoundarySupportStrategy&>(shared):separate;}
template<class Allocate> Factor lower_gate_boundary(const std::vector<Integer>& targets,const std::vector<Number>& values,std::vector<Integer>& wires,bool conjugated,const Policy& policy,Allocate&& variable){
 const NumericBitOperations bits(policy);
 const auto count=targets.size(),dimension=std::size_t(1)<<count;auto changed=gate_boundary(policy).execute({count,values});Factor f;
 for(const auto& target:targets)f.variables.push_back(wires[detail::index(target)]);
 if(changed.empty()){
  for(std::size_t r=0;r<dimension;++r){const auto& value=values[r*dimension+r];if(!value.is_zero())f.entries.emplace(Integer(r),conjugated?conjugate(value):value);}return f;
 }
 for(auto q:changed){auto& wire=wires[detail::index(targets[q])];wire=variable();f.variables.push_back(wire);}
 for(std::size_t out=0;out<dimension;++out)for(std::size_t in=0;in<dimension;++in){auto value=values[out*dimension+in];if(!value.is_zero()){Integer key=in;for(std::size_t j=0;j<changed.size();++j)if(out&(std::size_t(1)<<changed[j]))bits.set(key,count+j);if(conjugated)value=conjugate(value);f.entries.emplace(std::move(key),std::move(value));}}
 return f;
}
}
