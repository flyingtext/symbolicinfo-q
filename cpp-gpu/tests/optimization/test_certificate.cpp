#include "carrier/common/execution/compute_backend.hpp"
#include "carrier/contraction/distribution/back/conditional_mass_batch.hpp"
#include "carrier/sampling/distribution/back/lazy_product_branch.hpp"
#include "carrier/contraction/distribution/back/contraction_engine.hpp"
#include <iostream>
using namespace carrier;using namespace carrier::optimization;
void check(bool v){if(!v)throw std::runtime_error("certificate check failed");}
int main(int argc,char**){try {
 const bool device=argc>1;ComputeExecutor::select(device?ComputeBackend::webgpu:ComputeBackend::cpu);
 for(unsigned n:{0,1,2,7,64}) {
  std::vector<std::array<Rational,2>> diagonal(n);
  std::size_t active=0;
  for(unsigned i=0;i<n;++i)if(i%3==0){diagonal[i]={Rational((i+1)*(i+1)),Rational(4)};++active;}
  std::size_t on_count=999,off_count=999;
  const auto on=interference_pairs(Policy{}.with("0039",true)).execute({diagonal,&on_count});
  const auto off=interference_pairs(Policy{}.with("0039",false)).execute({diagonal,&off_count});
  check(on_count==(active?active*(active-1)/2:0));check(off_count==(n?n*(n-1)/2:0));
  check(on.remaining==off.remaining && on.pairs.size()==off.pairs.size());
  std::array<Rational,2> expected{};
  for(unsigned i=0;i<n;++i)for(unsigned j=i+1;j<n;++j)if(i%3==0 && j%3==0){expected[0]+=2*(i+1)*(j+1);expected[1]+=8;}
  check(on.remaining==expected);
  for(std::size_t i=0;i<on.pairs.size();++i){const auto& a=on.pairs[i];const auto& z=off.pairs[i];check(a.left==z.left && a.right==z.right && a.bounds==z.bounds);}
 }
 for(bool enabled:{false,true}) {
  const auto policy=Policy{}.with("0086",enabled);
  const std::vector<Real> ordinary{1,2,3,4},lazy{1,0,1,0,1,0,2,0,3,0,4,0,2};
  for(bool product:{false,true}) {
   const auto before=ComputeExecutor::statistics();
   auto bounds=ConditionalMassBatch::evaluate(product?lazy:ordinary,product?13:4,product,policy);
   check(bool(bounds)==enabled);
   const auto after=ComputeExecutor::statistics();
   check(after.conditional_batches-before.conditional_batches==(device && enabled?1:0));
   if(bounds){const auto& row=bounds->at(0);const Real lo=product?6:52,hi=product?16:8;check(row[0]<=lo && lo<=row[1] && row[2]<=hi && hi<=row[3]);}
  }
 }
 auto circuit=QuantumCircuit(3);for(unsigned i=0;i<3;++i)circuit=circuit.appended(Gate::h(i));
 circuit=circuit.appended(WalshDiagonal{{{0,1},{1,Number::decimal("0.0001")},{2,Number::decimal("0.0002")},{4,Number::decimal("0.0003")}}});
 const auto product=ProductStateSum::compile(circuit,16);check(bool(product));
 const auto probability=product->mass(4,0).real()/product->mass(0,0).real();
 for(bool intervals:{false,true})for(bool numeric_bits:{true,false,true})for(bool active_pairs:{false,true})for(bool enabled:{false,true}) {
  const auto source=ProductMassSource::compile(*product);check(bool(source));
  LazyProductBranch branch(source,0,0,2,Policy{}.with("0086",intervals).with("0039",active_pairs).with("0085",enabled));
  unsigned draws=0;auto choice=branch.choose([&]{++draws;return Real(0);});
  check(!choice.high && !choice.deterministic && draws==1);
  const auto stats=source->stats();
  if(enabled)check(stats.skipped_terms>0);else check(stats.skipped_terms==0 && stats.cross_terms>0);
  for(Real u:{Real(0),Real(0.25),Real(0.9)})check(branch.choose([&]{return u;}).high==(u>=probability));
  LazyProductBranch conditioned(source,1,1,2,Policy{}.with("0024",numeric_bits).with("0039",active_pairs).with("0085",enabled));
  const auto conditional_probability=product->mass(5,1).real()/product->mass(1,1).real();
  for(Real u:{Real(0),Real(0.25),Real(0.9)})check(conditioned.choose([&]{return u;}).high==(u>=conditional_probability));
  bool rejected=false;try{branch.choose([]{return Real(1);});}catch(const std::invalid_argument&){rejected=true;}check(rejected);
  auto cancel=ProductStateSum::compile(QuantumCircuit(1).appended(Gate::h(0)).appended(WalshDiagonal{{{0,1},{1,1}}}));check(bool(cancel));
  auto exact=ProductMassSource::compile(*cancel);check(bool(exact));
  LazyProductBranch deterministic(exact,0,0,0,Policy{}.with("0086",intervals).with("0039",active_pairs).with("0085",enabled));
  auto fixed=deterministic.choose([]()->Real{throw std::runtime_error("unexpected RNG draw");});check(!fixed.high && fixed.deterministic);
 }
 std::cout<<"certificate: actual skipped/full cross terms, branch oracle, warm queries, invalid RNG and cancellation no-draw passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
