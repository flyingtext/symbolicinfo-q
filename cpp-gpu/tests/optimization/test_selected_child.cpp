#include "carrier/sampling/distribution/back/conditional_sampler.hpp"
#include "carrier/sampling/distribution/back/lazy_product_branch.hpp"
#include "carrier/contraction/distribution/back/contraction_engine.hpp"
#include <iostream>
using namespace carrier;using namespace carrier::optimization;
void check(bool v){if(!v)throw std::runtime_error("selected child check failed");}
int main(){try {
 auto circuit=QuantumCircuit(12);for(unsigned q=0;q<12;++q)circuit=circuit.appended(Gate::h(q));
 circuit=circuit.appended(WalshDiagonal{{{0,1},{1,0.125f},{2,0.0625f},{4,0.03125f},{8,0.015625f}}});
 const auto product=ProductStateSum::compile(circuit,64);check(bool(product));
 std::vector<std::vector<Integer>> sequences;
 for(bool prefix:{false,true})for(bool certified:{false,true})for(bool enabled:{false,true}) {
  const auto policy=Policy{}.with("0084",prefix).with("0085",certified).with("0090",enabled);
  const auto source=ProductMassSource::compile(*product,policy);check(bool(source));
  const auto terms=product->terms();check(source->prefix_units()==(prefix?(terms+terms*(terms-1)/2)*13:0));
  const bool reuse=prefix && enabled;
  auto parent=std::make_shared<LazyProductBranch>(source,0,0,11,policy);
  Integer mask=0,pattern=0;
  for(unsigned bit=11;bit>0;--bit){
   bool created=true;const bool high=bit%2;
   auto child=parent->child(high,&created);check(bool(child)==reuse);check(created==reuse);
   if(reuse){check(parent->child(high,&created)==child);check(!created);}
   mask|=Integer(1)<<bit;if(high)pattern|=Integer(1)<<bit;
   auto rebuilt=std::make_shared<LazyProductBranch>(source,mask,pattern,bit-1,policy);
   if(child)for(Real u:{0.1f,0.45f,0.9f})check(child->choose([&]{return u;}).high==rebuilt->choose([&]{return u;}).high);
   parent=child?child:rebuilt;
  }
  bool created=true;check(!parent->child(false,&created));check(!created);
  auto distribution=ContractionEngine(policy).distribution(circuit);
  auto root=distribution.lazy_split(0,Integer(1)<<12);check(bool(root));
  check(bool(root->child(false))==reuse);
  std::vector<Integer> sequence;ConditionalSampler sampler(distribution,Integer(41));
  auto sampled=sampler.sample(37,[&](const Integer&,const Integer& key){sequence.push_back(key);});
  check(sampled.shots==37);sequences.push_back(sequence);

 }
 for(std::size_t i=1;i<sequences.size();++i)check(sequences[0]==sequences[i]);
 std::cout<<"selected child: actual OFF fallback, cache reuse, propagated policy and rebuilt-prefix choices passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
