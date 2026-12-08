#include "../../src/representation/deferred/middle/mixed-basis-dd/strategy.hpp"
#include "carrier/carrier.hpp"
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include "carrier/contraction/individual/back/amplitude_evaluator.hpp"
#include <iostream>
using namespace carrier;
void check(bool b){if(!b)throw std::runtime_error("mixed basis check failed");}
void near(Number a,Number b){using std::abs;auto d=(a-b).complex();check(abs(d.real)+abs(d.imag)<=std::max(Real(4096)*std::numeric_limits<Real>::epsilon(),Number::decimal("1e-60").real()));}
std::array<Number,4> oracle(const std::vector<QuantumOperation>& ops,unsigned basis){
 std::array<Number,4> state{};state[basis]=1;
 for(const auto& op:ops){
  if(const auto* filter=std::get_if<QuantumFilter>(&op)){for(unsigned k=0;k<4;++k)if(!filter->event.matches(k))state[k]=0;continue;}
  const auto& gate=std::get<Gate>(op);const auto& targets=gate.targets();const auto& matrix=gate.matrix();unsigned dim=1u<<targets.size();std::array<Number,4> next{};
  for(unsigned input=0;input<4;++input){unsigned base=input,column=0;for(unsigned p=0;p<targets.size();++p){unsigned q=targets[p].convert_to<unsigned>();base&=~(1u<<q);column|=((input>>q)&1)<<p;}
   for(unsigned row=0;row<dim;++row){unsigned output=base;for(unsigned p=0;p<targets.size();++p)output|=((row>>p)&1)<<targets[p].convert_to<unsigned>();next[output]=next[output]+matrix[row*dim+column]*state[input];}
  }state=std::move(next);
 }return state;
}
int main(){try{
 const std::vector<std::vector<QuantumOperation>> circuits{
  {Gate::h(0),Gate::z(0),Gate::h(0)},
  {Gate::h(1),Gate::cx(0,1),Gate::h(1)},
  {Gate::h(0),QuantumFilter{Predicate::subcube(1,0)},Gate::h(0)},
  {Gate::h(0),Gate::h(1),Gate::cx(0,1),QuantumFilter{Predicate::parity(3)},Gate::h(1),Gate::z(0),Gate::h(0)}
 };
 for(bool share:{true,false,true})for(bool identities:{true,false,true})for(bool enabled:{false,true})for(std::size_t depth:{0u,1u,4u,16u})for(unsigned which=0;which<circuits.size();++which)for(unsigned basis=0;basis<4;++basis){
  const auto policy=optimization::Policy{}.with("0028",identities).with("0162",share).with("0014",enabled).with("0076",false).with("0013",false).with("0022",false);
  const auto source=QuantumCircuit(2,basis).appended_many(circuits[which]);
  const auto converted=optimization::mixed_basis(policy).execute({source,depth,policy});
  check(converted.matrix_sharing()==share);
  for(const auto& op:converted.operations())if(const auto* gate=std::get_if<Gate>(&op)){check(gate->matrix_sharing()==share);auto copy=*gate;check((&copy.matrix()==&gate->matrix())==share);}
  if(!enabled)check(converted.operations()==source.operations());
  if(enabled && depth!=1 && which<2)check(converted.operations().size()==1);
  const auto expected=oracle(circuits[which],basis);
  auto session=Carrier::quantum(2,basis).with_optimizations(policy).session();
  for(const auto& op:circuits[which])if(const auto* gate=std::get_if<Gate>(&op))session.gate(*gate);else session.filter(std::get<QuantumFilter>(op).event);
  auto state=session.compile();check(state.optimizations()==policy);
  for(unsigned key=0;key<4;++key){near(AmplitudePlan(converted,policy).evaluate(key),expected[key]);near(state.amplitude(key),expected[key]);}
 }
 std::cout<<"mixed basis: actual support reduction, OFF original circuit, depth choices, filter boundaries and session oracle passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
