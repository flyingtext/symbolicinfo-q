#include "../../src/contraction/deferred/back/high-precision-unboxing/strategy.hpp"
#include <future>
#include <iostream>
#include <source_location>
using namespace carrier;using namespace carrier::optimization;
void check(bool v,std::source_location l=std::source_location::current()){if(!v)throw std::runtime_error("unboxing check at "+std::to_string(l.line()));}
int main(){try {
 for(bool reuse:{true,false,true})for(bool identities:{true,false,true})for(unsigned axes:{3,4,5})for(unsigned arity:{2,3,4,5})for(unsigned kind=0;kind<4;++kind) {
  std::vector<Integer> scope;for(unsigned i=0;i<axes;++i)scope.emplace_back((Integer(1)<<200)+i);
  std::vector<AdaptiveFactor> inputs;const auto cells=1u<<axes;
  for(unsigned i=0;i<arity;++i){Factor f{scope,{}};for(unsigned k=0;k<cells;++k){Number v=kind==0?Number(Integer((Integer(1)<<300)+k+i)):kind==1?Number(Real(k+i+2)/8):kind==2?Number(Complex{Real(k+i+2)/8,Real(i+1)/16}):(k%2?Number(Integer(k+i+1)):Number(Real(k+i+2)/8));f.entries.emplace(k,v);}inputs.emplace_back(f);}
  for(bool enabled:{false,true}) {
   auto policy=Policy{}.with("0010",reuse).with("0028",identities).with("0056",enabled);RepresentationPolicy representation{false,false,0,4,policy};
   check((dynamic_cast<const CachedUnboxing*>(&dense_arithmetic(policy))!=nullptr)==enabled);
   DenseContraction::Stats cold;auto result=DenseContraction::apply(inputs,scope[1],representation,10,&cold);check(bool(result));
   check(cold.typed==(enabled && axes>=4 && kind<3));check(cold.unboxed_values==(cold.typed?arity*cells:0));if(!enabled)check(cold.input_reads==arity*cells && cold.unboxed_values==0);
   for(unsigned out=0;out<cells/2;++out){unsigned low=(out&1)|((out&~1u)<<1);Number expected;for(unsigned bit=0;bit<2;++bit){Number v=1;for(const auto& f:inputs)v=v*f.at(low|(bit<<1));expected=expected+v;}check(result->at(out)==expected);}
   DenseContraction::Stats warm;auto again=DenseContraction::apply(inputs,scope[1],representation,10,&warm);check(bool(again));check(warm.input_reads==((enabled && reuse)?0:arity*cells));check(warm.unboxed_values==((warm.typed && !reuse)?arity*cells:0));
   for(unsigned out=0;out<cells/2;++out)check(again->at(out)==result->at(out));
   auto changed_inputs=inputs;Factor changed{scope,{}};
   for(unsigned key=0;key<cells;++key)changed.entries.emplace(key,inputs[0].at(key)*Number(2));
   changed_inputs[0]=AdaptiveFactor(changed);
   DenseContraction::Stats changed_stats;
   const auto updated=DenseContraction::apply(changed_inputs,scope[1],representation,10,&changed_stats);
   check(bool(updated));check(changed_stats.input_reads==((enabled && reuse)?cells:arity*cells));
   for(unsigned out=0;out<cells/2;++out)check(updated->at(out)==result->at(out)*Number(2));
   auto worker=std::async(std::launch::async,[&]{return DenseContraction::apply(inputs,scope[1],representation);});auto concurrent=worker.get();check(bool(concurrent));for(unsigned out=0;out<cells/2;++out)check(concurrent->at(out)==result->at(out));
   check(!DenseContraction::apply(inputs,scope[1],representation,axes-1));
  }
 }
 std::cout<<"high-precision unboxing: actual typed/generic selection, warm extraction counts, 300-bit coefficients, Real/Complex/mixed values, arity/width boundaries, direct oracle and thread-local isolation passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
