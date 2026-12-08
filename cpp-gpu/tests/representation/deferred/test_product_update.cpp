#include "carrier/contraction/deferred/middle/lowering/product_update.hpp"
#include "carrier/representation/deferred/front/product_update.hpp"
#include "structure_test_support.hpp"
std::vector<QuantumOperation> reflected(unsigned n,unsigned special,unsigned trial){
    std::vector<QuantumOperation> prefix;for(unsigned q=0;q<n;++q){prefix.emplace_back(Gate::h(q));prefix.emplace_back(Gate::phase(q,Real(0.137*(trial+1))));prefix.emplace_back(GateLibrary::make("ry",{Integer(q)},{Real(0.29)}));}
    if(n>1)prefix.emplace_back(Gate::swap(0,n-1));
    std::vector<QuantumOperation> ops=prefix;const auto d=1u<<n;std::vector<Number> matrix(d*d);const auto phase=Gate::phase(0,Real(0.371)).matrix()[3];
    for(unsigned k=0;k<d;++k)matrix[k*(d+1)]=k==special?-phase:phase;
    std::vector<Integer> wires;for(unsigned q=0;q<n;++q)wires.emplace_back(q);ops.emplace_back(Gate(wires,matrix));
    for(auto it=prefix.rbegin();it!=prefix.rend();++it)ops.emplace_back(std::get<Gate>(*it).adjoint());return ops;
}
int main(){try{
    for(unsigned n=1;n<=3;++n)for(unsigned k=0;k<(1u<<n);++k){
        auto ops=reflected(n,k,k+1);auto source=CarrierSlice::operations(boundary(n),ops,{},Number(Complex{Real(0.7),Real(0.2)}),{Gate::y(0)},{7,{3,6,9},2,"product-update"});auto result=lower_product_update(source,4096);check(result.replacement.has_value());equivalent(source,*result.replacement,n);if(k==1)execution(ops,n,"product-update");
    }
    const auto ops=reflected(3,0,1);const auto source=CarrierSlice::operations(boundary(3),ops);
    scheduling(ops,3);
    check(lower_product_update(source,0).outcome==circuit::Outcome::cell_budget);
    check(!lower_product_update(CarrierSlice::operations(boundary(3),ops,{optimization::Policy{}.with("0076",false)}),4096).replacement);
    auto bad=ops;bad.back()=Gate::z(0);check(!lower_product_update(CarrierSlice::operations(boundary(3),bad),4096).replacement);
    bad=ops;bad.insert(bad.begin(),Gate::cx(0,1));bad.emplace_back(Gate::cx(0,1));check(!lower_product_update(CarrierSlice::operations(boundary(3),bad),4096).replacement);
    auto subset=ops;subset[subset.size()/2]=Gate::phase(1,Real(0.7));
    auto subset_source=CarrierSlice::operations(boundary(3),subset);auto subset_result=lower_product_update(subset_source,4096);check(subset_result.replacement.has_value());equivalent(subset_source,*subset_result.replacement,3);
    // Wide primitive I-2|+...+><+...+|, independent of an exponentially sized Gate.
    ProductUpdate wide{1,-2,std::vector<structure::Matrix2>(70,structure::Matrix2{Number(Real(0.5)),Number(Real(0.5)),Number(Real(0.5)),Number(Real(0.5))})};
    const auto next=product_update_slice(CarrierSlice::operations(boundary(70),{}),wide,1000);
    const auto& factors=std::get<FactorizedSlicePayload>(next.payload()).factors;check(factors.size()==71);std::size_t entries=0;for(const auto& f:factors)entries+=f.entries.size();check(entries==422);
    const auto off=SliceReferenceEvaluator::value(next,Integer(1)<<69,Integer(1)<<68);check(std::abs(value(off).real()/(-std::pow(2.,-69))-1)<1e-5);
    near(SliceReferenceEvaluator::value(next,Integer(1)<<69,Integer(1)<<69),Number(1)-Number(2)/Number(Integer(1)<<70));
    std::cout<<"product update: local conjugation, phase, all inputs/bra execution and 70 wires passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
