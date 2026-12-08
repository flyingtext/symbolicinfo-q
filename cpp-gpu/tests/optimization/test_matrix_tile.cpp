#include "carrier/carrier.hpp"
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include "carrier/representation/deferred/middle/circuit_compile_checkpoint.hpp"
#include "carrier/contraction/deferred/middle/circuit_compiler.hpp"
#include "carrier/contraction/individual/back/amplitude_evaluator.hpp"
#include "carrier/contraction/deferred/middle/compiled_iteration.hpp"
#include "carrier/contraction/deferred/back/local_matrix_product.hpp"
#include <iostream>
using namespace carrier;
int main(){try{
 for(std::size_t n:{1,2,3,4,5,16,17}) {
  std::vector<Number> a(n*n),b(n*n),expected(n*n);
  for(std::size_t i=0;i<n*n;++i){a[i]=Number(int(i%7)-3);b[i]=Number(int(i%5)-2);}
  for(std::size_t r=0;r<n;++r)for(std::size_t c=0;c<n;++c){Integer sum=0;for(std::size_t k=0;k<n;++k)sum+=Integer(int((r*n+k)%7)-3)*Integer(int((k*n+c)%5)-2);expected[r*n+c]=Number(sum);}
  for(bool notifications:{false,true}) for(bool enabled:{false,true}) {
   auto policy=optimization::Policy{}.with("0053",notifications).with("0154",enabled);
   if(local_matrix_product(a,b,n,policy)!=expected)throw std::runtime_error("matrix oracle mismatch");
   bool rejected=false;try{local_matrix_product(a,b,0,policy);}catch(const std::invalid_argument&){rejected=true;}
   if(!rejected)throw std::runtime_error("invalid dimensions accepted");
  }
 }
 for(bool enabled:{false,true}) {
  const auto policy=optimization::Policy{}.with("0154",enabled);
  const Gate x({0},{0,1,1,0}); // Raw numeric matrix avoids symbolic composition.
  auto kernel=CompiledIteration::compile({x},4,policy);
  if(!kernel || kernel->power(5).gates().at(0).matrix()!=x.matrix())throw std::runtime_error("iteration power mismatch");
  auto squared=kernel->power(2);
  if(squared.gates().at(0).matrix()!=std::vector<Number>{1,0,0,1})throw std::runtime_error("iteration square mismatch");
 }

 // Independent sequential matrix-vector oracle, before compiler transformations.
 for(unsigned count:{3u,35u})for(bool enabled:{false,true}) {
  const auto policy=optimization::Policy{}.with("0154",enabled);
  const Gate rotation({0},{Number::decimal("0.6"),Number::decimal("-0.8"),Number::decimal("0.8"),Number::decimal("0.6")});
  const Gate x({0},{0,1,1,0});
  QuantumCircuit raw(1);std::array<Number,2> expected{1,0};
  auto session=Carrier::quantum(1).with_optimizations(policy).session();
  for(unsigned i=0;i<count;++i){
   const auto& gate=i%3?rotation:x;raw=raw.appended(gate);session.gate(gate);
   const auto& m=gate.matrix();expected={m[0]*expected[0]+m[1]*expected[1],m[2]*expected[0]+m[3]*expected[1]};
  }
  auto near=[](Number a,Number b){using std::abs;const auto delta=(a-b).complex();if(abs(delta.real)+abs(delta.imag)>Real(0.0001))throw std::runtime_error("compiled amplitude oracle mismatch");};
  CircuitCompileCheckpoint slice(raw,policy);while(!slice.complete())slice=slice.advance(1);
  const auto searched=CircuitCompiler::search(raw,2,32,10,2048,nullptr,policy);
  auto snapshot=session.compile();
  if(snapshot.optimizations()!=policy)throw std::runtime_error("session lost matrix policy");
  for(unsigned key=0;key<2;++key){
   near(AmplitudePlan(slice.snapshot(),policy).evaluate(key),expected[key]);
   near(AmplitudePlan(searched,policy).evaluate(key),expected[key]);
   near(snapshot.amplitude(key),expected[key]);
   near(AmplitudeEvaluator::contraction(raw,key,RepresentationPolicy{.optimizations=policy}).contracted().result(),expected[key]);
  }
 }

 for(bool fusion:{false,true})for(bool tile:{false,true}) {
  const auto policy=optimization::Policy{}.with("0076",fusion).with("0154",tile);
  const Gate x({0},{0,1,1,0});
  CircuitCompileCheckpoint slice(QuantumCircuit(1).appended(x).appended(x),policy);
  while(!slice.complete())slice=slice.advance(1);
  if(slice.snapshot().operations().size()!=(fusion?0u:2u))throw std::runtime_error("fusion OFF did not preserve gates");
  for(unsigned key=0;key<2;++key){
   const auto z=AmplitudePlan(slice.snapshot(),policy).evaluate(key).complex();
   using std::abs;if(abs(z.real-Real(key==0))+abs(z.imag)>Real(0.0001))throw std::runtime_error("fusion policy changed amplitude");
  }
 }
 std::cout<<"matrix tiles and serial OFF: independent integer oracle passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
