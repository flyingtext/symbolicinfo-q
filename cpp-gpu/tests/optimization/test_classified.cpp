#include "../../src/contraction/deferred/back/webgpu/hybrid_conditioning.hpp"
#include "carrier/contraction/deferred/back/classified-kernel/strategy.hpp"
#include "carrier/contraction/deferred/back/arity-kernel/strategy.hpp"
#include "carrier/contraction/deferred/back/dense_kernel.hpp"
#include "carrier/contraction/deferred/back/float_contraction_kernel.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include <bit>
#include <iostream>
#include <source_location>
using namespace carrier;using namespace carrier::optimization;
void check(bool v,std::source_location w=std::source_location::current()){if(!v)throw std::runtime_error("arity check at line "+std::to_string(w.line()));}
struct Projection {std::size_t at(std::size_t key) const{return key;}};
int main(){try {
 for(bool identities:{true,false,true})for(bool classified:{false,true}) {
 const auto on=Policy{}.with("0028",identities).with("0156",true).with("0078",classified),off=on.with("0156",false);
 check(classification(on).execute(true)==classified && !classification(on).execute(false));
 for(unsigned arity=1;arity<=6;++arity) {
  check(arity_selection(on).execute(arity)==(arity<=4?arity:0));check(arity_selection(off).execute(arity)==0);
  check(dispatch_arity(arity,on,[]<std::size_t N>(){return N;})==(arity<=4?arity:0));
  for(unsigned axis=0;axis<3;++axis)for(unsigned kind=0;kind<3;++kind) {
   DenseKernel::Scopes scopes(arity,std::vector<Integer>{0,1,2});const auto kernel=DenseKernel::compile(scopes,axis);check(bool(kernel));
   std::vector<std::vector<Number>> data(arity,std::vector<Number>(8));std::vector<std::span<const Number>> inputs;std::vector<TensorFacts> facts(arity);
   for(unsigned i=0;i<arity;++i){for(unsigned k=0;k<8;++k){data[i][k]=kind==0?Number(Integer((Integer(1)<<100)+i+k)):kind==1?Number(Real(k+6)/Real(4)):Number(Complex{Real(int(k)-3)/Real(4),Real(int(i)-2)/Real(8)});facts[i].observe(data[i][k]);}inputs.emplace_back(data[i]);}
   std::vector<Number> previous;
   for(const auto& policy:{on,off}) {
    std::vector<Number> output(4);kernel->execute(inputs,output,facts,policy);
    for(unsigned k=0;k<4;++k){const auto mask=(1u<<axis)-1,low=(k&mask)|((k&~mask)<<1),high=low|(1u<<axis);Number a=1,b=1;for(const auto& row:data){a=a*row[low];b=b*row[high];}check(output[k]==a+b);}
    if(!previous.empty())check(previous==output);previous=output;
   }
  }
  std::vector<std::vector<Complex>> data(arity,std::vector<Complex>(8));std::vector<const Complex*> inputs;std::vector<FloatTensorClass> classes(arity);std::vector<Projection> projections(arity);
  for(unsigned i=0;i<arity;++i){for(unsigned k=0;k<8;++k){data[i][k]=i%4==1?Complex{Real(k%2?1:-1),0}:i%4==2?Complex{0,Real(k%2?1:-1)}:i%4==3?Complex{Real(k+6)/4,0}:Complex{Real(int(k)-3)/4,Real(int(k)-4)/8};classes[i].observe(data[i][k]);}inputs.push_back(data[i].data());}
  for(unsigned axis=0;axis<3;++axis) {
   std::vector<Complex> a(4),b(4);Real ma=0,mb=0;
   const auto ca=FloatContractionKernel::execute(inputs,classes,projections,1u<<axis,a,ma,on),cb=FloatContractionKernel::execute(inputs,classes,projections,1u<<axis,b,mb,off);
   check(ca.real==cb.real && ca.unit==cb.unit && ma==mb);
   for(unsigned k=0;k<4;++k){const auto mask=(1u<<axis)-1,lo=(k&mask)|((k&~mask)<<1),hi=lo|(1u<<axis);Complex x{1,0},y{1,0};
    auto product=[](Complex u,Complex v){return Complex{u.real*v.real-u.imag*v.imag,u.real*v.imag+u.imag*v.real};};
    for(const auto& row:data){x=product(x,row[lo]);y=product(y,row[hi]);}
    check(a[k].real==x.real+y.real && a[k].imag==x.imag+y.imag);
   }
   for(unsigned k=0;k<4;++k){check(std::bit_cast<std::uint32_t>(a[k].real)==std::bit_cast<std::uint32_t>(b[k].real));check(std::bit_cast<std::uint32_t>(a[k].imag)==std::bit_cast<std::uint32_t>(b[k].imag));}
  }
 }
#ifdef CARRIER_ARITY_GPU
 for(const auto& policy:{on,off}) {
  Factor f{{0,1,2,3},{}};for(unsigned k=0;k<16;++k)f.entries.emplace(k,Number(Real(k+1)));
  ContractionPlan::FloatSession session(policy);ConditionedComputeGraph graph;
  const auto captured=ContractionPlan::floating_sum({AdaptiveFactor(f)},16,1<<20,nullptr,&session,&graph,false);check(bool(captured));check(graph.optimizations==policy && graph.cut_count==0 && !graph.outer);
  const auto count=graph.inputs.size()+graph.steps.size();webgpu_detail::ConditioningWorkQueue queue(1);
  const auto result=webgpu_detail::HybridConditioning::run(graph,std::vector<std::uint32_t>(count),{std::vector<unsigned char>(count,1)},[](std::size_t){return webgpu_detail::ConditioningLane{0,0,0};},queue,1);
  check(result.lanes==1 && result.rows.size()==1);const auto value=result.rows[0].value;check(std::ldexp(value.value.real,int(value.exponent))==Real(136));
 }
#endif
 }
 std::cout<<"classified/arity: actual fixed/dynamic dispatch, 1-6 inputs, exact huge integer oracle, float bit equality and policy propagation passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
