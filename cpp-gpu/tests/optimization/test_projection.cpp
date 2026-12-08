#include "carrier/contraction/deferred/back/dense-address-projection/strategy.hpp"
#include "carrier/contraction/deferred/back/dense_contraction.hpp"
#ifdef CARRIER_PROJECTION_FLOAT
#include "carrier/contraction/deferred/back/dense_kernel.hpp"
#endif
#include <iostream>
#include <source_location>
using namespace carrier;using namespace carrier::optimization;
void check(bool v,std::source_location l=std::source_location::current()){if(!v)throw std::runtime_error("projection check at "+std::to_string(l.line()));}
int main(){try {
 for(unsigned axes:{0,3,4,5,10,16}) {
  std::vector<std::vector<std::size_t>> positions(1);for(unsigned i=0;i<axes;i+=2)positions[0].push_back(i);
  for(bool enabled:{false,true}){auto policy=Policy{}.with("0041",enabled);auto plan=projection_strategy(policy).execute({axes,positions});check(plan.indexed==(enabled && axes>=5));check(plan.table.empty()!=plan.indexed);
   for(unsigned key=0;key<(1u<<axes);++key){unsigned expected=0;for(unsigned j=0;j<positions[0].size();++j)if(key&(1u<<positions[0][j]))expected+=1u<<j;check(plan.at(0,key)==expected);}
  }
 }
 for(bool enabled:{false,true}){bool rejected=false;try{projection_strategy(Policy{}.with("0041",enabled)).execute({17,{{0}}});}catch(const std::invalid_argument&){rejected=true;}check(rejected);}
 // Non-monotone local bit order, scalar rows, and overlapping input scopes.
 for(bool enabled:{false,true}) {
  const auto policy=Policy{}.with("0041",enabled);
  const std::vector<std::vector<std::size_t>> rows{{4,0,2},{},{1,4}};
  const auto plan=projection_strategy(policy).execute({5,rows});
  for(std::size_t key=0;key<32;++key) {
   check(plan.at(0,key)==(((key>>4)&1)|((key&1)<<1)|(((key>>2)&1)<<2)));
   check(plan.at(1,key)==0);
   check(plan.at(2,key)==(((key>>1)&1)|(((key>>4)&1)<<1)));
  }
  for(const auto& invalid:std::vector<std::vector<std::size_t>>{{0,0},{5},{0,1,2,3,4,5}}) {
   bool rejected=false;
   try {projection_strategy(policy).execute({5,{invalid}});}
   catch(const std::invalid_argument&){rejected=true;}
   check(rejected);
  }
  bool rejected=false;
  try {projection_strategy(policy).execute({16,{{0},{1}}});}
  catch(const std::invalid_argument&){rejected=true;}
  check(rejected);
 }
 for(unsigned axes:{3,4,5,8})for(bool integer:{false,true}) {
  std::vector<Integer> scope;for(unsigned i=0;i<axes;++i)scope.emplace_back((Integer(1)<<110)+i);
  std::vector<AdaptiveFactor> inputs;
  for(unsigned i=0;i<2;++i){Factor f{scope,{}};for(unsigned k=0;k<(1u<<axes);++k)f.entries.emplace(k,integer?Number(Integer((Integer(1)<<100)+i+k)):Number(Complex{Real(k+2)/8,Real(i+1)/16}));inputs.emplace_back(f);}
  for(bool direct:{true,false,true})for(bool reuse:{true,false,true})for(bool collect:{false,true})for(bool enabled:{false,true})for(bool cached:{false,true}) {
   auto policy=Policy{}.with("0024",direct).with("0010",reuse).with("0041",enabled).with("0161",collect);
#ifdef CARRIER_PROJECTION_FLOAT
   policy=policy.with("0155",cached);
   const auto kernel=DenseKernel::compile({scope,scope},scope[1],10,policy);check(bool(kernel));
   const auto expected_units=enabled?2*(1u<<axes)+2+axes-1:2*axes+2+axes-1;check(kernel->units()==expected_units);
   std::vector<std::vector<Number>> tables(2);
   std::vector<std::span<const Number>> views;
   for(unsigned i=0;i<2;++i){for(unsigned k=0;k<(1u<<axes);++k)tables[i].push_back(inputs[i].at(k));views.emplace_back(tables[i]);}
   std::vector<Number> output(kernel->output_size());
   auto facts=kernel->execute(views,output,{},policy);TensorFacts reference;
   for(const auto& value:output)reference.observe(value);
   check(facts.exponent==reference.exponent && facts.real_storage==reference.real_storage && facts.nonzero==reference.nonzero && facts.nonone==reference.nonone);

#else
   policy=policy.with("0056",cached);
#endif
   const auto result=DenseContraction::apply(inputs,scope[1],RepresentationPolicy{false,false,0,4,policy});check(bool(result));
   for(unsigned out=0;out<(1u<<(axes-1));++out){unsigned low=(out&1)|((out&~1u)<<1);const auto expected=inputs[0].at(low)*inputs[1].at(low)+inputs[0].at(low|2)*inputs[1].at(low|2);check(result->at(out)==expected);}
  }
 }
 std::cout<<"projection: table/gather selection and storage, threshold, bounded addresses, 110-bit labels, exact/packed numerical oracle and cache/unboxing combinations passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
